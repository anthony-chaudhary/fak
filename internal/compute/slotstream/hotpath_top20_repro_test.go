package slotstream

import (
	"sync"
	"testing"
)

func TestConcurrentStreamPicksRace(t *testing.T) {
	pool, err := NewMultiTensorSlotPool(1, 4)
	if err != nil {
		t.Fatal(err)
	}
	engine := NewStreamEngine(pool)

	start := make(chan struct{})
	var wg sync.WaitGroup
	errs := make(chan error, 2)

	for expID := 0; expID < 2; expID++ {
		id := expID
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			_, _, _, err := engine.StreamPicks(0, []int{id}, 1)
			errs <- err
		}()
	}

	close(start)
	wg.Wait()
	close(errs)

	for err := range errs {
		if err != nil {
			t.Fatalf("StreamPicks failed: %v", err)
		}
	}

	resident := 0
	for _, s := range pool.Slots[0] {
		if s.Resident {
			resident++
		}
	}
	if resident != 2 {
		t.Fatalf("expected 2 resident slots, got %d", resident)
	}
}

func TestConcurrentStreamPicksSameExpertAndContention(t *testing.T) {
	t.Run("same_expert", func(t *testing.T) {
		pool, err := NewMultiTensorSlotPool(1, 2)
		if err != nil {
			t.Fatal(err)
		}
		engine := NewStreamEngine(pool)

		start := make(chan struct{})
		var wg sync.WaitGroup
		for i := 0; i < 4; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				if _, _, _, err := engine.StreamPicks(0, []int{7}, 1); err != nil {
					t.Errorf("StreamPicks failed: %v", err)
				}
			}()
		}
		close(start)
		wg.Wait()

		resident := 0
		for _, s := range pool.Slots[0] {
			if s.Resident && s.ExpertID == 7 {
				resident++
			}
		}
		if resident != 1 {
			t.Fatalf("expected 1 resident slot for expert 7, got %d", resident)
		}
	})

	t.Run("saturated_single_slot", func(t *testing.T) {
		pool, err := NewMultiTensorSlotPool(1, 1)
		if err != nil {
			t.Fatal(err)
		}
		engine := NewStreamEngine(pool)

		start := make(chan struct{})
		var wg sync.WaitGroup
		for i := 0; i < 4; i++ {
			id := i
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				if _, _, _, err := engine.StreamPicks(0, []int{id}, int64(id+1)); err != nil {
					t.Errorf("StreamPicks failed: %v", err)
				}
			}()
		}
		close(start)
		wg.Wait()

		if !pool.Slots[0][0].Resident {
			t.Fatalf("expected slot 0 to be resident")
		}
	})
}
