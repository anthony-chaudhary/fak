package model

import (
	"errors"
	"math/rand"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// TestHostiqExpertQ8KernelConcurrentCallsPickTheRightExpert: one kernel instance serves two
// experts from several goroutines at once. Each concurrent result must equal the serial result
// for the same expert. Without the kernel mutex, one call can overwrite the one-matrix list
// between another call's assignment and its MulMatIDQ8 read, so the wrong expert runs.
func TestHostiqExpertQ8KernelConcurrentCallsPickTheRightExpert(t *testing.T) {
	const dim, ffn = 512, 256
	const limit = float32(4)
	rng := rand.New(rand.NewSource(137))
	type expertMats struct{ gate, up, down hostiq.Matrix }
	experts := map[int]expertMats{
		7: {
			gate: hostiqRandMatrix(rng, hostiq.IQ2XXS, ffn, dim),
			up:   hostiqRandMatrix(rng, hostiq.IQ2XXS, ffn, dim),
			down: hostiqRandMatrix(rng, hostiq.IQ2XXS, dim, ffn),
		},
		9: {
			gate: hostiqRandMatrix(rng, hostiq.IQ2XXS, ffn, dim),
			up:   hostiqRandMatrix(rng, hostiq.IQ2XXS, ffn, dim),
			down: hostiqRandMatrix(rng, hostiq.IQ2XXS, dim, ffn),
		},
	}
	x := pagingRandVec(rng, dim)
	blocks, err := hostiq.QuantizeTokens(x, 1, dim)
	if err != nil {
		t.Fatal(err)
	}
	row := v41Q8Row{Scales: make([]float32, len(blocks)), Quants: make([]int8, dim)}
	for b, blk := range blocks {
		row.Scales[b] = blk.D
		copy(row.Quants[b*v41Q8BlockSize:], blk.Qs[:])
	}
	mats := func(layer, expert int) (hostiq.Matrix, hostiq.Matrix, hostiq.Matrix, error) {
		e, ok := experts[expert]
		if !ok {
			return hostiq.Matrix{}, hostiq.Matrix{}, hostiq.Matrix{}, errors.New("unexpected expert")
		}
		return e.gate, e.up, e.down, nil
	}

	// Serial references, one fresh kernel per expert so no scratch is shared.
	want := map[int][]float32{}
	for expert := range experts {
		ref := &hostiqExpertQ8Kernel{mats: mats, swigluLimit: limit}
		out, err := ref.ExpertForwardQ8(0, expert, row)
		if err != nil {
			t.Fatalf("serial expert %d: %v", expert, err)
		}
		want[expert] = out
	}
	if equalF32Slices(want[7], want[9]) {
		t.Fatal("fixture: experts 7 and 9 produce identical output, test cannot detect a wrong-expert race")
	}

	shared := &hostiqExpertQ8Kernel{mats: mats, swigluLimit: limit}
	var wg sync.WaitGroup
	errs := make(chan string, 64)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 40; i++ {
				expert := 7
				if (g+i)%2 == 1 {
					expert = 9
				}
				got, err := shared.ExpertForwardQ8(0, expert, row)
				if err != nil {
					errs <- err.Error()
					return
				}
				if !equalF32Slices(got, want[expert]) {
					errs <- "concurrent output differs from serial output for the same expert"
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for msg := range errs {
		t.Error(msg)
	}
}

func equalF32Slices(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
