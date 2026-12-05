package engine

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestHotPathNext100Bug76_OverlapRunnerDuplicateID(t *testing.T) {
	t.Run("concurrent_duplicate_id_drain_waits_and_yields_all", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		r := NewOverlapRunner[int](2)
		defer r.Close()

		task1Started := make(chan struct{})
		releaseTask1 := make(chan struct{})
		var task1Done atomic.Bool

		y1, err := r.Submit(ctx, InFlightTask[int]{
			ID: "dup",
			Execute: func(context.Context) (int, error) {
				close(task1Started)
				<-releaseTask1
				task1Done.Store(true)
				return 1, nil
			},
		})
		if err != nil {
			t.Fatalf("submit task 1 failed: %v", err)
		}

		select {
		case <-task1Started:
		case <-ctx.Done():
			t.Fatal("timed out waiting for task 1 to start")
		}

		y2, err := r.Submit(ctx, InFlightTask[int]{
			ID: "dup",
			Execute: func(context.Context) (int, error) {
				return 2, nil
			},
		})
		if err != nil {
			t.Fatalf("submit task 2 failed: %v", err)
		}

		type drainOutcome struct {
			res []*OverlapResult[int]
			err error
		}
		drainCh := make(chan drainOutcome, 1)
		go func() {
			res, err := r.Drain(ctx)
			drainCh <- drainOutcome{res: res, err: err}
		}()

		for i := 0; i < 10000; i++ {
			select {
			case out := <-drainCh:
				t.Fatalf("Drain returned before first duplicate-ID task finished (task1Done=%v, err=%v, count=%d)", task1Done.Load(), out.err, len(out.res))
			default:
				runtime.Gosched()
			}
		}

		close(releaseTask1)

		var out drainOutcome
		select {
		case out = <-drainCh:
		case <-ctx.Done():
			t.Fatal("Drain timed out after releasing task 1")
		}
		if out.err != nil {
			t.Fatalf("Drain failed: %v", out.err)
		}
		if !task1Done.Load() {
			t.Fatal("Drain returned while task 1 was not done")
		}
		if got := r.InFlightCount(); got != 0 {
			t.Fatalf("InFlightCount = %d, want 0", got)
		}

		var all []*OverlapResult[int]
		if y1 != nil {
			all = append(all, y1)
		}
		if y2 != nil {
			all = append(all, y2)
		}
		all = append(all, out.res...)

		if len(all) != 2 {
			t.Fatalf("got %d yielded+drained results, want 2", len(all))
		}
		seen := make(map[int]bool, 2)
		for _, res := range all {
			if res.ID != "dup" || !res.Committed || res.Err != nil {
				t.Fatalf("unexpected result: %+v", res)
			}
			seen[res.Value] = true
		}
		if !seen[1] || !seen[2] {
			t.Fatalf("expected values 1 and 2, got %v", seen)
		}
	})

	t.Run("sequential_duplicate_id_yields_all", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		r := NewOverlapRunner[int](2)
		defer r.Close()

		y1, err := r.Submit(ctx, InFlightTask[int]{
			ID: "dup",
			Execute: func(context.Context) (int, error) {
				return 10, nil
			},
		})
		if err != nil {
			t.Fatalf("submit 1 failed: %v", err)
		}
		d1, err := r.Drain(ctx)
		if err != nil {
			t.Fatalf("drain 1 failed: %v", err)
		}
		var firstCount int
		if y1 != nil {
			firstCount++
		}
		firstCount += len(d1)
		if firstCount != 1 {
			t.Fatalf("first wave count = %d, want 1", firstCount)
		}

		y2, err := r.Submit(ctx, InFlightTask[int]{
			ID: "dup",
			Execute: func(context.Context) (int, error) {
				return 20, nil
			},
		})
		if err != nil {
			t.Fatalf("submit 2 failed: %v", err)
		}
		d2, err := r.Drain(ctx)
		if err != nil {
			t.Fatalf("drain 2 failed: %v", err)
		}
		var second []*OverlapResult[int]
		if y2 != nil {
			second = append(second, y2)
		}
		second = append(second, d2...)
		if len(second) != 1 || second[0].Value != 20 {
			t.Fatalf("second wave results = %+v, want 1 result with value 20", second)
		}
	})

	t.Run("depth_zero_concurrent_duplicate_id_drain_waits", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		r := NewOverlapRunner[int](0)
		defer r.Close()

		task1Started := make(chan struct{})
		releaseTask1 := make(chan struct{})
		var task1Done atomic.Bool

		var wg sync.WaitGroup
		wg.Add(2)

		go func() {
			defer wg.Done()
			_, err := r.Submit(ctx, InFlightTask[int]{
				ID: "dup",
				Execute: func(context.Context) (int, error) {
					close(task1Started)
					<-releaseTask1
					task1Done.Store(true)
					return 1, nil
				},
			})
			if err != nil {
				t.Errorf("submit 1 failed: %v", err)
			}
		}()

		select {
		case <-task1Started:
		case <-ctx.Done():
			t.Fatal("timed out waiting for task 1 to start")
		}

		task2Submitted := make(chan struct{})
		go func() {
			defer wg.Done()
			_, err := r.Submit(ctx, InFlightTask[int]{
				ID: "dup",
				Execute: func(context.Context) (int, error) {
					return 2, nil
				},
			})
			if err != nil {
				t.Errorf("submit 2 failed: %v", err)
			}
			close(task2Submitted)
		}()

		select {
		case <-task2Submitted:
		case <-ctx.Done():
			t.Fatal("timed out waiting for task 2 to finish")
		}

		drainErrCh := make(chan error, 1)
		go func() {
			_, err := r.Drain(ctx)
			drainErrCh <- err
		}()

		for i := 0; i < 10000; i++ {
			select {
			case err := <-drainErrCh:
				t.Fatalf("Drain returned before depth-0 task 1 finished (task1Done=%v, err=%v)", task1Done.Load(), err)
			default:
				runtime.Gosched()
			}
		}

		close(releaseTask1)

		select {
		case err := <-drainErrCh:
			if err != nil {
				t.Fatalf("Drain failed: %v", err)
			}
		case <-ctx.Done():
			t.Fatal("Drain timed out after releasing task 1")
		}
		wg.Wait()

		if !task1Done.Load() {
			t.Fatal("task 1 not done after Drain")
		}
		if got := len(r.Results()); got != 2 {
			t.Fatalf("len(Results) = %d, want 2", got)
		}
	})

	t.Run("aborted_duplicate_does_not_orphan_inflight_sibling", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		r := NewOverlapRunner[int](1)
		defer r.Close()

		task1Started := make(chan struct{})
		releaseTask1 := make(chan struct{})
		var task1Done atomic.Bool

		y1, err := r.Submit(ctx, InFlightTask[int]{
			ID: "dup",
			Execute: func(context.Context) (int, error) {
				close(task1Started)
				<-releaseTask1
				task1Done.Store(true)
				return 1, nil
			},
		})
		if err != nil {
			t.Fatalf("submit 1 failed: %v", err)
		}

		select {
		case <-task1Started:
		case <-ctx.Done():
			t.Fatal("timed out waiting for task 1")
		}

		canceledCtx, cancelTask2 := context.WithCancel(ctx)
		cancelTask2()
		_, err = r.Submit(canceledCtx, InFlightTask[int]{
			ID: "dup",
			Execute: func(context.Context) (int, error) {
				return 2, nil
			},
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("submit 2 err = %v, want context.Canceled", err)
		}

		subCtx, cancelWait := context.WithCancel(ctx)
		waitReady := make(chan struct{})
		submit2Err := make(chan error, 1)
		go func() {
			close(waitReady)
			_, err := r.Submit(subCtx, InFlightTask[int]{
				ID: "dup",
				Execute: func(context.Context) (int, error) {
					return 3, nil
				},
			})
			submit2Err <- err
		}()
		<-waitReady
		cancelWait()

		select {
		case err := <-submit2Err:
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("blocked submit 2 err = %v, want context.Canceled", err)
			}
		case <-ctx.Done():
			t.Fatal("timed out waiting for canceled submit 2")
		}

		drainCh := make(chan []*OverlapResult[int], 1)
		go func() {
			res, err := r.Drain(ctx)
			if err != nil {
				t.Errorf("Drain failed: %v", err)
			}
			drainCh <- res
		}()

		for i := 0; i < 10000; i++ {
			select {
			case <-drainCh:
				t.Fatalf("Drain returned before task 1 finished after sibling abort (task1Done=%v)", task1Done.Load())
			default:
				runtime.Gosched()
			}
		}

		close(releaseTask1)

		var drained []*OverlapResult[int]
		select {
		case drained = <-drainCh:
		case <-ctx.Done():
			t.Fatal("Drain timed out")
		}
		if !task1Done.Load() {
			t.Fatal("task 1 did not finish before Drain returned")
		}
		var total []*OverlapResult[int]
		if y1 != nil {
			total = append(total, y1)
		}
		total = append(total, drained...)
		if len(total) != 1 || total[0].Value != 1 {
			t.Fatalf("total = %+v, want single result with value 1", total)
		}
	})

	t.Run("depends_on_duplicate_id_waits_for_all_matching", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()

		r := NewOverlapRunner[int](3)
		defer r.Close()

		task1Started := make(chan struct{})
		releaseTask1 := make(chan struct{})
		var task1Committed atomic.Bool

		y1, err := r.Submit(ctx, InFlightTask[int]{
			ID: "dup",
			Execute: func(context.Context) (int, error) {
				close(task1Started)
				<-releaseTask1
				task1Committed.Store(true)
				return 1, nil
			},
		})
		if err != nil {
			t.Fatalf("submit 1 failed: %v", err)
		}
		select {
		case <-task1Started:
		case <-ctx.Done():
			t.Fatal("timed out waiting for task 1")
		}

		task2Ran := make(chan struct{})
		y2, err := r.Submit(ctx, InFlightTask[int]{
			ID: "dup",
			Execute: func(context.Context) (int, error) {
				close(task2Ran)
				return 2, nil
			},
		})
		if err != nil {
			t.Fatalf("submit 2 failed: %v", err)
		}
		select {
		case <-task2Ran:
		case <-ctx.Done():
			t.Fatal("timed out waiting for task 2")
		}

		childCh := make(chan bool, 1)
		type submitOutcome struct {
			res *OverlapResult[int]
			err error
		}
		submit3Done := make(chan submitOutcome, 1)
		go func() {
			res, err := r.Submit(ctx, InFlightTask[int]{
				ID:        "child",
				DependsOn: []string{"dup"},
				Execute: func(context.Context) (int, error) {
					childCh <- task1Committed.Load()
					return 3, nil
				},
			})
			submit3Done <- submitOutcome{res: res, err: err}
		}()

		for i := 0; i < 10000; i++ {
			select {
			case saw := <-childCh:
				t.Fatalf("child executed before first duplicate dependency committed (sawTask1Committed=%v)", saw)
			default:
				runtime.Gosched()
			}
		}

		close(releaseTask1)

		var sub3 submitOutcome
		select {
		case sub3 = <-submit3Done:
			if sub3.err != nil {
				t.Fatalf("submit 3 failed: %v", sub3.err)
			}
		case <-ctx.Done():
			t.Fatal("submit 3 timed out")
		}
		y3 := sub3.res

		select {
		case saw := <-childCh:
			if !saw {
				t.Fatal("child executed before task 1 committed")
			}
		case <-ctx.Done():
			t.Fatal("child execution timed out")
		}

		drained, err := r.Drain(ctx)
		if err != nil {
			t.Fatalf("Drain failed: %v", err)
		}
		var total int
		for _, y := range []*OverlapResult[int]{y1, y2, y3} {
			if y != nil {
				total++
			}
		}
		total += len(drained)
		if total != 3 {
			t.Fatalf("total yielded+drained = %d, want 3", total)
		}
	})
}
