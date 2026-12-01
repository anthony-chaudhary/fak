package model

import (
	"fmt"
	"hash/fnv"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41ResidentCountBackend counts the host<->device crossings a session makes:
// activation (non-weight) uploads and readbacks. Weight staging is excluded;
// it is a one-time residency cost, not a per-token sync. Uploads are keyed by
// shape and content so a step that re-uploads identical bytes is visible.
type v41ResidentCountBackend struct {
	*v41ExactRoutedTestBackend
	uploads, reads, frees int
	dupes                 int
	seen                  map[string]int
	live                  map[compute.Buffer]bool
}

func newV41ResidentCountBackend() *v41ResidentCountBackend {
	return &v41ResidentCountBackend{
		v41ExactRoutedTestBackend: newV41ExactRoutedTestBackend(),
		seen:                      map[string]int{},
		live:                      map[compute.Buffer]bool{},
	}
}

func (b *v41ResidentCountBackend) beginStep() { b.seen = map[string]int{} }

func (b *v41ResidentCountBackend) syncs() int { return b.uploads + b.reads }

func (b *v41ResidentCountBackend) UploadClass(t compute.Tensor, as compute.Dtype, class compute.MemoryClass, site string) compute.Tensor {
	inner := b.v41ExactRoutedTestBackend.v41HalSeamBackend.Backend
	var out compute.Tensor
	if c, ok := inner.(classedUploadBackend); ok {
		out = c.UploadClass(t, as, class, site)
	} else {
		out = inner.Upload(t, as)
	}
	if class != compute.MemoryWeights && t.Dtype == compute.F32 {
		b.uploads++
		h := fnv.New64a()
		for _, v := range inner.Read(t) {
			bits := math.Float32bits(v)
			_, _ = h.Write([]byte{byte(bits), byte(bits >> 8), byte(bits >> 16), byte(bits >> 24)})
		}
		key := fmt.Sprint(t.Shape, h.Sum64())
		if b.seen[key] > 0 {
			b.dupes++
		}
		b.seen[key]++
		b.live[out.Buf()] = true
	}
	return out
}

func (b *v41ResidentCountBackend) Read(t compute.Tensor) []float32 {
	b.reads++
	return b.v41ExactRoutedTestBackend.v41HalSeamBackend.Backend.Read(t)
}

func (b *v41ResidentCountBackend) Free(t compute.Tensor) {
	if b.live[t.Buf()] {
		delete(b.live, t.Buf())
		b.frees++
	}
	b.v41ExactRoutedTestBackend.v41HalSeamBackend.Backend.Free(t)
}

// TestV41ResidentInputsShareOnlyBitIdenticalCopies pins the step-resident
// contract: off is a plain upload per call; on shares a copy only for the same
// shape and IEEE bits, never evicts a borrowed copy, and frees all at end.
// fak-test:runtime fast est=100ms lane=default
func TestV41ResidentInputsShareOnlyBitIdenticalCopies(t *testing.T) {
	b := newV41ResidentCountBackend()
	s := &Session{Backend: b}
	x := []float32{1, 2, 3, 4}

	t.Run("off uploads every call", func(t *testing.T) {
		t.Setenv(v41ResidentLayerLoopEnv, "")
		end := s.v41BeginResidentInputs()
		if s.v41Inputs != nil {
			t.Fatal("resident inputs installed with the flag off")
		}
		before := b.uploads
		_, r1 := s.v41UploadActivation([]int{4}, x, "t")
		_, r2 := s.v41UploadActivation([]int{4}, x, "t")
		r1()
		r2()
		end()
		if b.uploads-before != 2 {
			t.Fatalf("flag off uploaded %d times, want 2", b.uploads-before)
		}
	})

	t.Run("on shares bit-identical bytes only", func(t *testing.T) {
		t.Setenv(v41ResidentLayerLoopEnv, "1")
		before, freesBefore := b.uploads, b.frees
		end := s.v41BeginResidentInputs()
		r := s.v41Inputs
		if r == nil {
			t.Fatal("resident inputs not installed on a device-memory session")
		}
		a, ra := s.v41UploadActivation([]int{4}, x, "t")
		same, rs := s.v41UploadActivation([]int{4}, append([]float32(nil), x...), "t")
		if a.Buf() != same.Buf() || b.uploads-before != 1 {
			t.Fatalf("identical bytes: shared=%t uploads=%d, want one shared upload", a.Buf() == same.Buf(), b.uploads-before)
		}
		negZero := []float32{float32(math.Copysign(0, -1)), 2, 3, 4}
		posZero := []float32{0, 2, 3, 4}
		n, rn := s.v41UploadActivation([]int{4}, negZero, "t")
		p, rp := s.v41UploadActivation([]int{4}, posZero, "t")
		if n.Buf() == p.Buf() {
			t.Fatal("-0 and +0 shared one resident copy")
		}
		reshaped, rr := s.v41UploadActivation([]int{2, 2}, x, "t")
		if reshaped.Buf() == a.Buf() {
			t.Fatal("a different shape shared a resident copy")
		}
		// Every slot is borrowed: a fifth distinct input must not evict one.
		extra, re := s.v41UploadActivation([]int{4}, []float32{9, 9, 9, 9}, "t")
		if got := b.Read(a); got[0] != 1 || extra.Buf() == a.Buf() {
			t.Fatalf("borrowed copy was evicted or overwritten: %v", got)
		}
		re() // the overflow upload is a plain upload freed by its release
		for _, rel := range []func(){ra, rs, rn, rp, rr} {
			rel()
			rel() // release is idempotent
		}
		// Unreferenced slots may now be evicted to admit new inputs.
		// The least recently used slot (x) is the victim; +0 stays resident.
		_, rq := s.v41UploadActivation([]int{4}, []float32{7, 7, 7, 7}, "t")
		rq()
		p2, rp2 := s.v41UploadActivation([]int{4}, posZero, "t")
		rp2()
		if p2.Buf() != p.Buf() {
			t.Fatal("a recently used slot was evicted before the least recently used one")
		}
		if uploads, _ := r.stats(); uploads != 5 {
			t.Fatalf("uploads=%d before re-acquiring the evicted input, want 5", uploads)
		}
		_, rx := s.v41UploadActivation([]int{4}, x, "t")
		rx()
		// NaNs with different payloads are different bytes.
		nanA := []float32{math.Float32frombits(0x7fc00001), 0, 0, 0}
		nanB := []float32{math.Float32frombits(0x7fc00002), 0, 0, 0}
		qa, rqa := s.v41UploadActivation([]int{4}, nanA, "t")
		qb, rqb := s.v41UploadActivation([]int{4}, nanB, "t")
		if qa.Buf() == qb.Buf() {
			t.Fatal("NaNs with different payloads shared one resident copy")
		}
		rqa()
		rqb()
		uploads, hits := r.stats()
		if hits != 2 || uploads != 8 {
			t.Fatalf("stats uploads=%d hits=%d, want 8 and 2", uploads, hits)
		}
		end()
		if s.v41Inputs != nil {
			t.Fatal("end left resident inputs installed")
		}
		if got := b.frees - freesBefore; got != b.uploads-before {
			t.Fatalf("freed %d of %d activation uploads", got, b.uploads-before)
		}
		// After end the session falls back to plain uploads.
		_, rl := s.v41UploadActivation([]int{4}, x, "t")
		rl()
	})
}

// TestV41ResidentLayerLoopDecodeBitExactAndBoundsSyncs is the CPU-oracle and
// sync-count witness for FAK_V41_RESIDENT_LAYER_LOOP. Two sessions decode the
// same tokens with the flag off and on, per-pick and exact-batch routed. Their
// logits must be bit-identical to each other and within the oracle tolerance
// of the cold host forward; with the flag
// on no step may re-upload identical activation bytes, and every layer must
// make strictly fewer host syncs than with it off.
// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime medium est=10s lane=default
func TestV41ResidentLayerLoopDecodeBitExactAndBoundsSyncs(t *testing.T) {
	for _, role := range []bool{false, true} {
		for _, exact := range []bool{false, true} {
			name := fmt.Sprintf("role=%t/exact_batch=%t", role, exact)
			t.Run(name, func(t *testing.T) {
				if exact {
					t.Setenv(v41ExactRoutedBatchEnv, "1")
				} else {
					t.Setenv(v41ExactRoutedBatchEnv, "")
				}
				type arm struct {
					s *Session
					b *v41ResidentCountBackend
				}
				open := func() arm {
					m := v41IncrementalExpertFixture(t, role, false)
					b := newV41ResidentCountBackend()
					s, err := m.NewBackendSessionChecked(b)
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(s.Close)
					if len(s.Prefill([]int{1, 2, 3})) == 0 || !s.v41IncrementalEligible() {
						t.Fatal("prefill did not seed an eligible incremental session")
					}
					return arm{s, b}
				}
				off, on := open(), open()
				layers := off.s.M.Cfg.NumLayers
				history := []int{1, 2, 3}
				for step, id := range []int{4, 6, 5} {
					history = append(history, id)
					run := func(a arm, flag string) ([]float32, int, int) {
						t.Setenv(v41ResidentLayerLoopEnv, flag)
						a.b.beginStep()
						syncs, dupes := a.b.syncs(), a.b.dupes
						logits := append([]float32(nil), a.s.Step(id)...)
						if a.s.v41Inputs != nil {
							t.Fatal("step left resident inputs installed")
						}
						return logits, a.b.syncs() - syncs, a.b.dupes - dupes
					}
					want, offSyncs, offDupes := run(off, "")
					got, onSyncs, onDupes := run(on, "1")
					v41ExactRoutedBitsEqual(t, fmt.Sprintf("step %d logits flag on vs off", step), got, want)
					oracle := v41IncrementalExpertFixture(t, role, false).Forward(history)
					assertV41LogitsClose(t, got, lastLogits(oracle), "resident layer loop vs cold host oracle")
					t.Logf("step %d: syncs/layer off=%.1f on=%.1f; duplicate uploads off=%d on=%d",
						step, float64(offSyncs)/float64(layers), float64(onSyncs)/float64(layers), offDupes, onDupes)
					if offDupes == 0 {
						t.Fatal("flag-off step re-uploaded nothing; the witness exercises no shared input")
					}
					if onDupes != 0 {
						t.Fatalf("step %d: flag on re-uploaded identical activation bytes %d times", step, onDupes)
					}
					if onSyncs != offSyncs-offDupes {
						t.Fatalf("step %d: flag on made %d syncs, want off %d minus %d duplicate uploads", step, onSyncs, offSyncs, offDupes)
					}
				}
				if leaked := len(on.b.live) - len(off.b.live); leaked > 0 {
					t.Fatalf("flag on left %d more activation tensors live than flag off", leaked)
				}
			})
		}
	}
}
