package compute

import (
	"runtime"
	"sync"
	"testing"
	"time"
)

func TestHotPathNext100Bug63_DispatchPredictivePrefetchBufferClobber(t *testing.T) {
	t.Run("single_buffer_topk2_does_not_clobber_inflight", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{DefaultPageSize: 4096})
		streamer, err := NewMoEExpertP2PStreamer(hal, MoEExpertP2PStreamerConfig{
			NumLayers:          2,
			NumExpertsPerLayer: 4,
			ExpertSizeBytes:    4096,
			PrefetchBuffers:    1,
			SimulatedIOLatency: 0,
		})
		if err != nil {
			t.Fatalf("NewMoEExpertP2PStreamer: %v", err)
		}

		logits := [][]float32{
			{10.0, 5.0, 1.0, 0.5},
		}
		dispatched, err := streamer.DispatchPredictivePrefetch(0, logits, 2)
		if err != nil {
			t.Fatalf("DispatchPredictivePrefetch: %v", err)
		}
		if len(dispatched) > 1 {
			t.Fatalf("dispatched %d experts into 1 prefetch buffer, want <= 1", len(dispatched))
		}

		streamer.mu.RLock()
		indexLen := len(streamer.prefetchIndex)
		for k, slab := range streamer.prefetchIndex {
			if slab.CurrentKey != k {
				streamer.mu.RUnlock()
				t.Fatalf("prefetchIndex key %s points to slab with CurrentKey %s", k, slab.CurrentKey)
			}
		}
		streamer.mu.RUnlock()
		if indexLen > 1 {
			t.Fatalf("prefetchIndex has %d entries for 1 buffer, want <= 1", indexLen)
		}

		for len(streamer.CompletedCommands()) < len(dispatched) {
			if err := t.Context().Err(); err != nil {
				t.Fatalf("context cancelled waiting for prefetch completion: %v", err)
			}
			runtime.Gosched()
		}

		k0 := MoEExpertKey{LayerIndex: 1, ExpertID: 0}
		k1 := MoEExpertKey{LayerIndex: 1, ExpertID: 1}
		if !streamer.IsPrefetched(k0) {
			t.Fatalf("expected %s to be prefetched", k0)
		}
		if streamer.IsPrefetched(k1) {
			t.Fatalf("expected %s not to be marked prefetched when single buffer was in use", k1)
		}
	})

	t.Run("superseded_unready_key_deleted_from_index", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{DefaultPageSize: 4096})
		streamer, err := NewMoEExpertP2PStreamer(hal, MoEExpertP2PStreamerConfig{
			NumLayers:          2,
			NumExpertsPerLayer: 4,
			ExpertSizeBytes:    4096,
			PrefetchBuffers:    1,
			SimulatedIOLatency: 0,
		})
		if err != nil {
			t.Fatalf("NewMoEExpertP2PStreamer: %v", err)
		}

		kOld := MoEExpertKey{LayerIndex: 1, ExpertID: 0}
		kNew := MoEExpertKey{LayerIndex: 1, ExpertID: 1}

		streamer.mu.Lock()
		buf := streamer.prefetchBuffers[0]
		buf.CurrentKey = kOld
		buf.IsReady = false
		buf.InUse = false
		streamer.prefetchIndex[kOld] = buf
		streamer.mu.Unlock()

		logits := [][]float32{
			{0.1, 10.0, 0.0, 0.0},
		}
		dispatched, err := streamer.DispatchPredictivePrefetch(0, logits, 1)
		if err != nil {
			t.Fatalf("DispatchPredictivePrefetch: %v", err)
		}
		if len(dispatched) != 1 || dispatched[0] != 1 {
			t.Fatalf("dispatched = %v, want [1]", dispatched)
		}

		for len(streamer.CompletedCommands()) < 1 {
			if err := t.Context().Err(); err != nil {
				t.Fatalf("context cancelled waiting for prefetch completion: %v", err)
			}
			runtime.Gosched()
		}

		if streamer.IsPrefetched(kOld) {
			t.Fatalf("superseded unready key %s still reported as prefetched", kOld)
		}
		if !streamer.IsPrefetched(kNew) {
			t.Fatalf("expected %s to be prefetched", kNew)
		}
	})

	t.Run("concurrent_prefetch_and_consume_no_race", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{DefaultPageSize: 4096})
		streamer, err := NewMoEExpertP2PStreamer(hal, MoEExpertP2PStreamerConfig{
			NumLayers:          2,
			NumExpertsPerLayer: 8,
			ExpertSizeBytes:    4096,
			HotTableCapacity:   1,
			PrefetchBuffers:    2,
			SimulatedIOLatency: 0,
		})
		if err != nil {
			t.Fatalf("NewMoEExpertP2PStreamer: %v", err)
		}

		logits := [][]float32{
			{9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0},
		}
		start := make(chan struct{})
		var wg sync.WaitGroup
		for g := 0; g < 4; g++ {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				<-start
				for i := 0; i < 20; i++ {
					_, _ = streamer.DispatchPredictivePrefetch(0, logits, 4)
					key := MoEExpertKey{LayerIndex: 1, ExpertID: (id + i) % 8}
					_ = streamer.IsPrefetched(key)
					_, _ = streamer.LoadExpert(key)
				}
			}(g)
		}
		close(start)
		wg.Wait()
	})

	t.Run("inuse_buffer_skipped_for_free_buffer", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{DefaultPageSize: 4096})
		streamer, err := NewMoEExpertP2PStreamer(hal, MoEExpertP2PStreamerConfig{
			NumLayers:          2,
			NumExpertsPerLayer: 4,
			ExpertSizeBytes:    4096,
			PrefetchBuffers:    2,
			SimulatedIOLatency: 0,
		})
		if err != nil {
			t.Fatalf("NewMoEExpertP2PStreamer: %v", err)
		}

		k0 := MoEExpertKey{LayerIndex: 1, ExpertID: 0}
		k1 := MoEExpertKey{LayerIndex: 1, ExpertID: 1}

		streamer.mu.Lock()
		streamer.prefetchBuffers[0].CurrentKey = k0
		streamer.prefetchBuffers[0].IsReady = false
		streamer.prefetchBuffers[0].InUse = true
		streamer.prefetchIndex[k0] = streamer.prefetchBuffers[0]
		streamer.mu.Unlock()

		logits := [][]float32{
			{0.1, 10.0, 0.0, 0.0},
		}
		dispatched, err := streamer.DispatchPredictivePrefetch(0, logits, 1)
		if err != nil {
			t.Fatalf("DispatchPredictivePrefetch: %v", err)
		}
		if len(dispatched) != 1 || dispatched[0] != 1 {
			t.Fatalf("dispatched = %v, want [1]", dispatched)
		}

		for len(streamer.CompletedCommands()) < 1 {
			if err := t.Context().Err(); err != nil {
				t.Fatalf("context cancelled waiting for prefetch completion: %v", err)
			}
			runtime.Gosched()
		}

		streamer.mu.RLock()
		buf0Key := streamer.prefetchBuffers[0].CurrentKey
		buf0InUse := streamer.prefetchBuffers[0].InUse
		buf1Key := streamer.prefetchBuffers[1].CurrentKey
		streamer.mu.RUnlock()

		if buf0Key != k0 || !buf0InUse {
			t.Fatalf("in-use buffer 0 was clobbered: CurrentKey=%s InUse=%v", buf0Key, buf0InUse)
		}
		if buf1Key != k1 || !streamer.IsPrefetched(k1) {
			t.Fatalf("expected buffer 1 to prefetch %s, got CurrentKey=%s IsPrefetched=%v", k1, buf1Key, streamer.IsPrefetched(k1))
		}
	})
}

func TestHotPathNext100Bug64_LoadExpertAndLBAMapRace(t *testing.T) {
	t.Run("concurrent_load_expert_and_register_lba_map", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{DefaultPageSize: 4096})
		streamer, err := NewMoEExpertP2PStreamer(hal, MoEExpertP2PStreamerConfig{
			NumLayers:          1,
			NumExpertsPerLayer: 16,
			ExpertSizeBytes:    4096,
			HotTableCapacity:   1,
			PrefetchBuffers:    2,
			SimulatedIOLatency: 0,
		})
		if err != nil {
			t.Fatalf("NewMoEExpertP2PStreamer: %v", err)
		}

		start := make(chan struct{})
		var wg sync.WaitGroup
		for g := 0; g < 4; g++ {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				<-start
				for i := 0; i < 40; i++ {
					key := MoEExpertKey{LayerIndex: 0, ExpertID: (id + i) % 8}
					if _, loadErr := streamer.LoadExpert(key); loadErr != nil {
						t.Errorf("LoadExpert(%s): %v", key, loadErr)
						return
					}
				}
			}(g)
		}
		for g := 0; g < 2; g++ {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				<-start
				for i := 0; i < 40; i++ {
					key := MoEExpertKey{LayerIndex: 0, ExpertID: (id + i) % 8}
					lba := uint64(0x20000 + ((i+id)%16)*8)
					if regErr := streamer.RegisterExpertLBAMap(key, lba, 4096); regErr != nil {
						t.Errorf("RegisterExpertLBAMap(%s): %v", key, regErr)
						return
					}
				}
			}(g)
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for i := 0; i < 40; i++ {
				streamer.RotateBuffers()
			}
		}()
		close(start)
		wg.Wait()
	})

	t.Run("rotate_buffers_during_load_expert_updates_captured_slab", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{DefaultPageSize: 4096})
		streamer, err := NewMoEExpertP2PStreamer(hal, MoEExpertP2PStreamerConfig{
			NumLayers:          1,
			NumExpertsPerLayer: 8,
			ExpertSizeBytes:    4096,
			HotTableCapacity:   1,
			PrefetchBuffers:    2,
			SimulatedIOLatency: 20 * time.Millisecond,
		})
		if err != nil {
			t.Fatalf("NewMoEExpertP2PStreamer: %v", err)
		}

		key1 := MoEExpertKey{LayerIndex: 0, ExpertID: 1}
		key5 := MoEExpertKey{LayerIndex: 0, ExpertID: 5}

		streamer.mu.Lock()
		streamer.bufferB.CurrentKey = key5
		streamer.bufferB.IsReady = false
		streamer.mu.Unlock()

		type loadResult struct {
			addr uintptr
			err  error
		}
		resCh := make(chan loadResult, 1)
		go func() {
			addr, loadErr := streamer.LoadExpert(key1)
			resCh <- loadResult{addr: addr, err: loadErr}
		}()

		rotated := false
		for {
			if err := t.Context().Err(); err != nil {
				t.Fatalf("context cancelled waiting for LoadExpert: %v", err)
			}
			streamer.mu.RLock()
			inUse := streamer.bufferA.InUse
			doneAlready := streamer.bufferA.IsReady && streamer.bufferA.CurrentKey == key1
			streamer.mu.RUnlock()
			if inUse {
				streamer.RotateBuffers()
				rotated = true
				break
			}
			if doneAlready {
				break
			}
			runtime.Gosched()
		}

		res := <-resCh
		if res.err != nil {
			t.Fatalf("LoadExpert: %v", res.err)
		}
		if res.addr != streamer.bufferA.VRAMAddress {
			t.Fatalf("LoadExpert returned addr %x, want bufferA addr %x", res.addr, streamer.bufferA.VRAMAddress)
		}
		if !rotated {
			t.Fatal("expected RotateBuffers to run while LoadExpert was in flight")
		}

		streamer.mu.RLock()
		bufAReady := streamer.bufferA.IsReady
		bufAInUse := streamer.bufferA.InUse
		bufBReady := streamer.bufferB.IsReady
		streamer.mu.RUnlock()

		if !bufAReady || bufAInUse {
			t.Fatalf("bufferA state after LoadExpert+RotateBuffers: IsReady=%v InUse=%v, want true/false", bufAReady, bufAInUse)
		}
		if bufBReady {
			t.Fatalf("bufferB was falsely marked IsReady=true for un-loaded key %s", key5)
		}
	})

	t.Run("concurrent_execute_pipelined_layer_and_register_lba_map", func(t *testing.T) {
		hal := NewAMDGPUDirectHAL(AMDGPUDirectConfig{DefaultPageSize: 4096})
		streamer, err := NewMoEExpertP2PStreamer(hal, MoEExpertP2PStreamerConfig{
			NumLayers:          1,
			NumExpertsPerLayer: 8,
			ExpertSizeBytes:    4096,
			HotTableCapacity:   1,
			PrefetchBuffers:    2,
			SimulatedIOLatency: 0,
		})
		if err != nil {
			t.Fatalf("NewMoEExpertP2PStreamer: %v", err)
		}

		start := make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for i := 0; i < 15; i++ {
				if _, execErr := streamer.ExecutePipelinedLayer(0, []int{0, 1, 2, 3}, func(key MoEExpertKey, slab *VRAMWeightSlab) error {
					if slab.VRAMAddress == 0 {
						t.Errorf("zero VRAMAddress for %s", key)
					}
					return nil
				}); execErr != nil {
					t.Errorf("ExecutePipelinedLayer: %v", execErr)
					return
				}
			}
		}()
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for i := 0; i < 30; i++ {
				key := MoEExpertKey{LayerIndex: 0, ExpertID: i % 8}
				lba := uint64(0x20000 + (i%16)*8)
				if regErr := streamer.RegisterExpertLBAMap(key, lba, 4096); regErr != nil {
					t.Errorf("RegisterExpertLBAMap(%s): %v", key, regErr)
					return
				}
			}
		}()
		close(start)
		wg.Wait()
	})
}
