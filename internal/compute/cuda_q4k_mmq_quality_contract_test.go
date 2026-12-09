package compute

import (
	"fmt"
	"math"
	"testing"
)

const (
	q4kMMQRefRelMax    = 3e-3
	q4kMMQRefCosineMin = 0.9999
	q4kMMQInt8RelMax   = 2e-5
)

func q4kMMQCompareGuard(want, got []float32) error {
	if len(want) == 0 || len(want) != len(got) {
		return fmt.Errorf("length mismatch or empty: want=%d got=%d", len(want), len(got))
	}
	for i := range want {
		if !q4kMMQFinite(want[i]) {
			return fmt.Errorf("want[%d]=%v is nonfinite", i, want[i])
		}
		if !q4kMMQFinite(got[i]) {
			return fmt.Errorf("got[%d]=%v is nonfinite", i, got[i])
		}
	}
	return nil
}

func q4kMMQFinite(v float32) bool {
	f := float64(v)
	return !math.IsNaN(f) && !math.IsInf(f, 0)
}

func q4kMMQRefVerdict(want, got []float32) (cos, maxAbs, scale float64, err error) {
	if err := q4kMMQCompareGuard(want, got); err != nil {
		return 0, 0, 0, err
	}
	for _, v := range want {
		scale = math.Max(scale, math.Abs(float64(v)))
	}
	cos, maxAbs = cosine(want, got), maxAbsDelta(want, got)
	limit := q4kMMQRefRelMax * scale
	switch {
	case !(cos >= q4kMMQRefCosineMin):
		err = fmt.Errorf("cosine=%.8f below min %.4f", cos, q4kMMQRefCosineMin)
	case !(maxAbs <= limit):
		err = fmt.Errorf("maxAbs=%.3e above limit %.3e (%.0e of max |ref| %.3e)", maxAbs, limit, q4kMMQRefRelMax, scale)
	case argmaxF32(got) != argmaxF32(want):
		err = fmt.Errorf("argmax=%d want=%d", argmaxF32(got), argmaxF32(want))
	}
	return cos, maxAbs, scale, err
}

func q4kMMQInt8Verdict(model, got []float32) (maxAbs, scale float64, err error) {
	if err := q4kMMQCompareGuard(model, got); err != nil {
		return 0, 0, err
	}
	for _, v := range model {
		scale = math.Max(scale, math.Abs(float64(v)))
	}
	maxAbs = maxAbsDelta(model, got)
	if limit := q4kMMQInt8RelMax * scale; !(maxAbs <= limit) {
		err = fmt.Errorf("maxAbs=%.3e above limit %.3e (%.0e of max |y| %.3e)", maxAbs, limit, q4kMMQInt8RelMax, scale)
	}
	return maxAbs, scale, err
}

func TestCUDAQ4KMMQQualityContract(t *testing.T) {
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	ninf := float32(math.Inf(-1))
	cases := []struct {
		name    string
		want    []float32
		got     []float32
		wantErr bool
	}{
		{"finite identical", []float32{1, 2, 4}, []float32{1, 2, 4}, false},
		{"finite noise within bound", []float32{1, 2, 4}, []float32{1.0001, 2, 4}, false},
		{"finite maxAbs at 2.5 of limit 3", []float32{1000, 1, 1}, []float32{1002.5, 1, 1}, false},
		{"finite maxAbs over limit", []float32{1000, 1, 1}, []float32{1004, 1, 1}, true},
		{"argmax changes", []float32{10, 10.0001, 0}, []float32{10.0001, 10, 0}, true},
		{"got NaN at non-argmax index", []float32{1, 2, 4}, []float32{1, nan, 4}, true},
		{"want NaN at non-argmax index", []float32{1, nan, 4}, []float32{1, 2, 4}, true},
		{"got +Inf", []float32{1, 2, 4}, []float32{1, inf, 4}, true},
		{"got -Inf", []float32{1, 2, 4}, []float32{1, ninf, 4}, true},
		{"want Inf", []float32{1, inf, 4}, []float32{1, 2, 4}, true},
		{"length mismatch", []float32{1, 2, 4}, []float32{1, 2}, true},
		{"empty operands", []float32{}, []float32{}, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, _, _, err := q4kMMQRefVerdict(c.want, c.got)
			if (err != nil) != c.wantErr {
				t.Fatalf("q4kMMQRefVerdict(%v, %v) err=%v, want error=%v", c.want, c.got, err, c.wantErr)
			}
		})
	}
	t.Run("int8 model accepts exact", func(t *testing.T) {
		if _, _, err := q4kMMQInt8Verdict([]float32{1, 2, 4}, []float32{1, 2, 4}); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("int8 model rejects NaN", func(t *testing.T) {
		if _, _, err := q4kMMQInt8Verdict([]float32{1, 2, 4}, []float32{1, nan, 4}); err == nil {
			t.Fatal("nonfinite int8-model output accepted")
		}
	})
}
