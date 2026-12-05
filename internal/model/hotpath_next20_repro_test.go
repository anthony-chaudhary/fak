package model

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type trackingFreeBackend struct {
	compute.Backend
	mu    sync.Mutex
	frees map[compute.Buffer]int
}

func (b *trackingFreeBackend) Free(t compute.Tensor) {
	b.mu.Lock()
	if b.frees == nil {
		b.frees = make(map[compute.Buffer]int)
	}
	b.frees[t.Buf()]++
	b.mu.Unlock()
	b.Backend.Free(t)
}

func TestSpeculativeBranchCacheProbeStatsRace(t *testing.T) {
	cache := NewSpeculativeBranchCache(DefaultSpeculativeBranchCacheConfig())
	tree := &CandidateTree{Nodes: []CandidateNode{{Token: 10, Parent: -1, Depth: 0}}}
	cache.PreserveUnacceptedBranches(nil, []int{1, 2}, tree, nil, 0, nil)

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				if (id+i)%2 == 0 {
					cache.Probe([]int{1, 2}, []int{10})
				} else {
					cache.Probe([]int{1, 2}, []int{99})
				}
			}
		}(g)
	}
	wg.Wait()
	if _, ok := cache.Probe([]int{1, 2}, []int{10}); !ok {
		t.Fatal("expected cached branch hit")
	}
}

func TestMoEDoubleBufferedD2DAliasFree(t *testing.T) {
	t.Run("cross_buffer_d2d_alias_no_double_free", func(t *testing.T) {
		be := &trackingFreeBackend{Backend: compute.Default(), frees: make(map[compute.Buffer]int)}
		p, err := NewMoEDoubleBufferedPipeline(MoEPipelineConfig{
			NumLayers:   2,
			NumExperts:  1,
			ExpertBytes: 16,
			HiddenSize:  4,
			Backend:     be,
			WeightKeyFn: func(layer, expertID int) string {
				return "shared_E0"
			},
		})
		if err != nil {
			t.Fatalf("NewMoEDoubleBufferedPipeline: %v", err)
		}
		if _, err := p.ExecutePrefill(context.Background(), []float32{1, 2, 3, 4}); err != nil {
			t.Fatalf("ExecutePrefill: %v", err)
		}
		for buf, count := range be.frees {
			if count != 1 {
				t.Fatalf("buffer %v freed %d times, want 1", buf, count)
			}
		}
	})

	t.Run("external_device_resident_not_freed", func(t *testing.T) {
		be := &trackingFreeBackend{Backend: compute.Default(), frees: make(map[compute.Buffer]int)}
		p, err := NewMoEDoubleBufferedPipeline(MoEPipelineConfig{
			NumLayers:   1,
			NumExperts:  1,
			ExpertBytes: 16,
			HiddenSize:  4,
			Backend:     be,
		})
		if err != nil {
			t.Fatalf("NewMoEDoubleBufferedPipeline: %v", err)
		}
		extData := []float32{1, 2, 3, 4}
		extTensor := be.Upload(compute.NewF32(be, []int{4}, extData), compute.F32)
		p.RegisterDeviceResident("L0_E0", extData, extTensor)
		if _, err := p.ExecutePrefill(context.Background(), []float32{1, 2, 3, 4}); err != nil {
			t.Fatalf("ExecutePrefill: %v", err)
		}
		if got := be.frees[extTensor.Buf()]; got != 0 {
			t.Fatalf("external resident tensor freed %d times, want 0", got)
		}
		be.Backend.Free(extTensor)
	})
}

func TestMoEDoubleBufferedExecutePrefillErrorDrainsPrefetch(t *testing.T) {
	var layer1Done atomic.Bool
	fetchStarted := make(chan struct{})
	p, err := NewMoEDoubleBufferedPipeline(MoEPipelineConfig{
		NumLayers:   2,
		NumExperts:  1,
		ExpertBytes: 16,
		HiddenSize:  4,
		HostFetchFn: func(ctx context.Context, layer, expertID int) ([]float32, error) {
			if layer == 1 {
				close(fetchStarted)
				defer layer1Done.Store(true)
				time.Sleep(40 * time.Millisecond)
			}
			return []float32{1, 2, 3, 4}, nil
		},
		ComputeFn: func(ctx context.Context, layer int, buf *MoEStagingBuffer, in []float32) ([]float32, error) {
			if layer == 0 {
				<-fetchStarted
				return nil, errors.New("layer 0 failed")
			}
			return in, nil
		},
	})
	if err != nil {
		t.Fatalf("NewMoEDoubleBufferedPipeline: %v", err)
	}
	_, err = p.ExecutePrefill(context.Background(), []float32{1, 2, 3, 4})
	if err == nil {
		t.Fatal("expected ExecutePrefill error, got nil")
	}
	if !layer1Done.Load() {
		t.Fatal("ExecutePrefill returned before pending layer 1 prefetch completed")
	}
	if !p.IsReleased() {
		t.Fatal("pipeline not cleanly released after ExecutePrefill error")
	}
}

func TestSpeculativeBranchCacheReclaimToSessionQ8(t *testing.T) {
	cfg := Config{
		NumLayers:  1,
		NumHeads:   1,
		NumKVHeads: 1,
		HeadDim:    4,
	}
	src := &Session{
		M:     &Model{Cfg: cfg},
		Cache: NewKVCacheWithPrecision(cfg, KVPrecisionFP32),
	}
	src.Cache.K[0] = []float32{1, 2, 3, 4}
	src.Cache.Kraw[0] = []float32{1, 2, 3, 4}
	src.Cache.V[0] = []float32{5, 6, 7, 8}
	src.Cache.appendPosition(0, 42)

	cache := NewSpeculativeBranchCache(DefaultSpeculativeBranchCacheConfig())
	tree := &CandidateTree{Nodes: []CandidateNode{{Token: 42, Parent: -1, Depth: 0}}}
	if preserved := cache.PreserveUnacceptedBranches(src, []int{1}, tree, nil, 0, nil); preserved == 0 {
		t.Fatal("expected preserved > 0")
	}

	target := &Session{
		M:     &Model{Cfg: cfg},
		Cache: NewKVCacheWithPrecision(cfg, KVPrecisionQ8_0),
	}
	n, ok := cache.ReclaimToSession(target, []int{1}, []int{42})
	if !ok || n != 1 {
		t.Fatalf("ReclaimToSession = (%d, %v), want (1, true)", n, ok)
	}
	if got := target.Cache.Len(); got != 1 {
		t.Fatalf("target.Cache.Len() = %d, want 1", got)
	}
	if got := target.Cache.kvLen(0); got != 1 {
		t.Fatalf("target.Cache.kvLen(0) = %d, want 1", got)
	}
	if got := len(target.Cache.Kraw[0]); got != 4 {
		t.Fatalf("len(target.Cache.Kraw[0]) = %d, want 4", got)
	}
}

func TestHotpathNext20_Backfill23_StepBufferLayerRace(t *testing.T) {
	t.Run("step_unlocked_buffer_layer_read_races_with_execute_plan", func(t *testing.T) {
		for i := 0; i < 20; i++ {
			p, err := NewMoEDoubleBufferedPipeline(MoEPipelineConfig{
				NumLayers:              3,
				NumExperts:             1,
				ExpertBytes:            16,
				HiddenSize:             4,
				SimulatedTransferDelay: 2 * time.Millisecond,
			})
			if err != nil {
				t.Fatalf("NewMoEDoubleBufferedPipeline: %v", err)
			}

			ctx := context.Background()
			start := make(chan struct{})
			var wg sync.WaitGroup
			wg.Add(2)

			go func() {
				defer wg.Done()
				<-start
				ch, err := p.PrefetchLayerAsync(ctx, 2)
				if err == nil {
					<-ch
				}
			}()

			go func() {
				defer wg.Done()
				<-start
				_, _ = p.Step(ctx, 0, []float32{1, 2, 3, 4})
			}()

			close(start)
			wg.Wait()
			p.Release()
		}
	})
}
