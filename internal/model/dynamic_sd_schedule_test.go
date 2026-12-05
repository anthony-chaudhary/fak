package model

import (
	"errors"
	"testing"
)

func TestDynamicSDScheduleLookup(t *testing.T) {
	t.Run("sparse points normalize to a dense monotonic table", func(t *testing.T) {
		s, err := NewDynamicSDSchedule([]SDSchedulePoint{
			{BatchSize: 1, K: 4},
			{BatchSize: 8, K: 2},
			{BatchSize: 16, K: 0},
		}, 32, 4)
		if err != nil {
			t.Fatalf("NewDynamicSDSchedule: %v", err)
		}
		want := map[int]int{
			1: 4, 2: 4, 3: 4, 4: 4, 5: 4, 6: 4, 7: 4,
			8: 2, 9: 2, 10: 2, 11: 2, 12: 2, 13: 2, 14: 2, 15: 2,
			16: 0, 17: 0, 31: 0, 32: 0,
		}
		for b, k := range want {
			got, ok := s.K(b)
			if !ok {
				t.Fatalf("K(%d): ok = false, want true", b)
			}
			if got != k {
				t.Errorf("K(%d) = %d, want %d", b, got, k)
			}
		}
		prev, _ := s.K(1)
		for b := 2; b <= 32; b++ {
			k, _ := s.K(b)
			if k > prev {
				t.Fatalf("table not non-increasing at batch %d: %d > %d", b, k, prev)
			}
			prev = k
		}
	})

	t.Run("duplicate batch size rejects with the named error", func(t *testing.T) {
		_, err := NewDynamicSDSchedule([]SDSchedulePoint{
			{BatchSize: 1, K: 4},
			{BatchSize: 1, K: 2},
		}, 32, 4)
		if !errors.Is(err, ErrDuplicateBatchSize) {
			t.Errorf("err = %v, want ErrDuplicateBatchSize", err)
		}
	})

	t.Run("out-of-range K rejects with the named error", func(t *testing.T) {
		if _, err := NewDynamicSDSchedule([]SDSchedulePoint{{BatchSize: 1, K: 5}}, 32, 4); !errors.Is(err, ErrKOutOfRange) {
			t.Errorf("K above max: err = %v, want ErrKOutOfRange", err)
		}
		if _, err := NewDynamicSDSchedule([]SDSchedulePoint{{BatchSize: 1, K: -1}}, 32, 4); !errors.Is(err, ErrNegativeK) {
			t.Errorf("negative K: err = %v, want ErrNegativeK", err)
		}
	})

	t.Run("non-monotonic K rejects with the named error", func(t *testing.T) {
		_, err := NewDynamicSDSchedule([]SDSchedulePoint{
			{BatchSize: 1, K: 2},
			{BatchSize: 8, K: 4}, // K increases with batch size
		}, 32, 4)
		if !errors.Is(err, ErrNonMonotonicK) {
			t.Errorf("err = %v, want ErrNonMonotonicK", err)
		}
	})

	t.Run("batch size above the largest point clamps to the last entry", func(t *testing.T) {
		s, err := NewDynamicSDSchedule([]SDSchedulePoint{
			{BatchSize: 1, K: 4},
			{BatchSize: 8, K: 2},
			{BatchSize: 16, K: 0},
		}, 32, 4)
		if err != nil {
			t.Fatalf("NewDynamicSDSchedule: %v", err)
		}
		for _, b := range []int{17, 32, 33, 100} {
			got, ok := s.K(b)
			if !ok {
				t.Fatalf("K(%d): ok = false, want true", b)
			}
			if got != 0 {
				t.Errorf("K(%d) = %d, want 0 (clamp to last entry)", b, got)
			}
		}
	})

	t.Run("effective K is the min of the three axes", func(t *testing.T) {
		s, err := NewDynamicSDSchedule([]SDSchedulePoint{
			{BatchSize: 1, K: 4},
			{BatchSize: 8, K: 2},
			{BatchSize: 16, K: 0},
		}, 32, 4)
		if err != nil {
			t.Fatalf("NewDynamicSDSchedule: %v", err)
		}
		if got := s.EffectiveK(4, 2, 3); got != 2 {
			t.Errorf("EffectiveK(4,2,3) = %d, want 2", got)
		}
		if got := s.EffectiveK(4, 5, 3); got != 3 {
			t.Errorf("EffectiveK(4,5,3) = %d, want 3", got)
		}
		if got := s.EffectiveK(8, 5, 3); got != 2 {
			t.Errorf("EffectiveK(8,5,3) = %d, want 2", got)
		}
		if got := s.EffectiveK(16, 5, 3); got != 0 {
			t.Errorf("EffectiveK(16,5,3) = %d, want 0", got)
		}
	})

	t.Run("unconfigured schedule imposes no operator bound", func(t *testing.T) {
		var s DynamicSDSchedule // zero value: default-off
		if got := s.EffectiveK(8, 5, 3); got != 3 {
			t.Errorf("EffectiveK(8,5,3) on zero schedule = %d, want 3 (min of the other axes)", got)
		}
		if got := s.EffectiveK(8, 2, 3); got != 2 {
			t.Errorf("EffectiveK(8,2,3) on zero schedule = %d, want 2 (min of the other axes)", got)
		}
		if _, ok := s.K(8); ok {
			t.Errorf("K(8) on zero schedule: ok = true, want false (no operator bound)")
		}
	})
}
