package model

import (
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41FP4ProjectionBackend composes the existing dense-projection recorder with
// the candidate's FP4 fake. It keeps the test on the production projection
// callback while giving a successful FP4 launch an observable device result.
type v41FP4ProjectionBackend struct {
	*v41DenseTestBackend
	fp4  *fakeFP4Backend
	out  int
	fill float32
}

func (b *v41FP4ProjectionBackend) V41FP4Available() bool {
	return b.fp4.V41FP4Available()
}

func (b *v41FP4ProjectionBackend) V41FP4UploadWeight(packed, scales []byte, tensorScale float32, n, k int) (compute.V41FP4Handle, error) {
	return b.fp4.V41FP4UploadWeight(packed, scales, tensorScale, n, k)
}

func (b *v41FP4ProjectionBackend) V41FP4GEMM(h compute.V41FP4Handle, x compute.Tensor, rows int) (compute.Tensor, error) {
	if _, err := b.fp4.V41FP4GEMM(h, x, rows); err != nil {
		return compute.Tensor{}, err
	}
	values := make([]float32, rows*b.out)
	for i := range values {
		values[i] = b.fill
	}
	return compute.NewF32(b, []int{rows, b.out}, values), nil
}

func (b *v41FP4ProjectionBackend) V41FP4LaunchCount() (uint64, error) {
	return b.fp4.V41FP4LaunchCount()
}

func newV41FP4ProjectionFixture(t *testing.T, native bool) (*Model, *v41FP4ProjectionBackend, *Session, int, int) {
	t.Helper()
	t.Setenv(v41FP4Env, "1")
	m := v41DenseTestFixture(t, false, true)
	shape := v41ProjectionShape(t, m, "attn.wkv.weight")
	be := &v41FP4ProjectionBackend{
		v41DenseTestBackend: newV41DenseTestBackend(),
		fp4:                 &fakeFP4Backend{native: native},
		out:                 shape[0],
		fill:                41.25,
	}
	return m, be, v41DenseTestSession(t, m, be), shape[0], shape[1]
}

// TestV41FP4ProjectionBinding exercises the ordinary callback captured by a
// real Session. It therefore covers weight staging, multi-row admission,
// selected FP4 output publication, and the ordinary dense fallback boundary.
// fak-test:runtime fast est=300ms lane=default
func TestV41FP4ProjectionBinding(t *testing.T) {
	const rows = 3

	t.Run("selected FP4 publishes its output", func(t *testing.T) {
		_, be, s, out, in := newV41FP4ProjectionFixture(t, true)
		project := s.v41BindDenseProjection().ordinary
		got, outcome, err := project(0, "attn.wkv.weight", make([]float32, rows*in), out, in, rows)
		if err != nil || outcome != v41ProjectionHandled {
			t.Fatalf("projection outcome=%v err=%v", outcome, err)
		}
		if be.fp4.launches != 1 || len(be.fp4.gemms) != 1 || be.fp4.gemms[0] != rows {
			t.Fatalf("FP4 launches=%d rows=%v, want one %d-row launch", be.fp4.launches, be.fp4.gemms, rows)
		}
		if len(be.ops) != 0 {
			t.Fatalf("selected FP4 also reached ordinary dense matmul: %+v", be.ops)
		}
		if len(got) != rows*out {
			t.Fatalf("output len=%d, want %d", len(got), rows*out)
		}
		for i, value := range got {
			if value != be.fill {
				t.Fatalf("output[%d]=%g, want %g", i, value, be.fill)
			}
		}
	})

	t.Run("unavailable before selection falls back", func(t *testing.T) {
		_, be, s, out, in := newV41FP4ProjectionFixture(t, false)
		_, outcome, err := s.v41BindDenseProjection().ordinary(0, "attn.wkv.weight", make([]float32, rows*in), out, in, rows)
		if err != nil || outcome != v41ProjectionHandled {
			t.Fatalf("projection outcome=%v err=%v", outcome, err)
		}
		if be.fp4.launches != 0 || len(be.fp4.gemms) != 0 {
			t.Fatalf("unavailable FP4 was selected: launches=%d rows=%v", be.fp4.launches, be.fp4.gemms)
		}
		if len(be.ops) != 1 || !be.ops[0].batch || be.ops[0].rows != rows {
			t.Fatalf("ordinary fallback ops=%+v, want one %d-row batch", be.ops, rows)
		}
	})

	t.Run("selected launch error propagates", func(t *testing.T) {
		_, be, s, out, in := newV41FP4ProjectionFixture(t, true)
		boom := errors.New("selected FP4 launch failed")
		be.fp4.gemmErr = boom
		_, outcome, err := s.v41BindDenseProjection().ordinary(0, "attn.wkv.weight", make([]float32, rows*in), out, in, rows)
		if outcome != v41ProjectionError || !errors.Is(err, boom) {
			t.Fatalf("projection outcome=%v err=%v, want selected error %v", outcome, err, boom)
		}
		if len(be.ops) != 0 {
			t.Fatalf("selected FP4 failure replayed ordinary dense matmul: %+v", be.ops)
		}
	})
}
