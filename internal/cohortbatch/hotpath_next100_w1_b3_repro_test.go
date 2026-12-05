package cohortbatch

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"testing"
	"time"
)

type blockingClock struct {
	inNow   chan struct{}
	release chan struct{}
	once    sync.Once
}

func (c *blockingClock) Now() time.Time {
	c.once.Do(func() {
		close(c.inNow)
		<-c.release
	})
	return time.Unix(0, 0)
}

func (c *blockingClock) After(d time.Duration) (<-chan time.Time, func()) {
	ch := make(chan time.Time, 1)
	return ch, func() {}
}

func TestHotPathNext100Bug9_SubmitAfterCloseDrain(t *testing.T) {
	for i := 0; i < 16; i++ {
		clk := &blockingClock{
			inNow:   make(chan struct{}),
			release: make(chan struct{}),
		}
		e := NewEngine(Config[int, int, int]{
			Admission: AdmissionConfig{Gap: time.Millisecond, MaxWait: time.Millisecond, MaxWidth: 4, Clock: clk},
			RunScalar: func(ctx context.Context, req int, emit func(int) bool) (int, error) {
				return req, nil
			},
			RunBatch: func(rows []BatchRow[int, int, int]) ([]RowOutcome[int], error) {
				out := make([]RowOutcome[int], len(rows))
				for j, r := range rows {
					out[j] = RowOutcome[int]{Result: r.Request}
				}
				return out, nil
			},
		})
		e.Start()

		submitDone := make(chan error, 1)
		go func() {
			_, err := e.Submit(context.Background(), 1, func(int) bool { return true })
			submitDone <- err
		}()

		<-clk.inNow

		closeDone := make(chan error, 1)
		go func() {
			closeDone <- e.Close()
		}()

		<-e.quit
		runtime.Gosched()
		close(clk.release)

		if err := <-submitDone; !errors.Is(err, ErrClosed) {
			t.Fatalf("iteration %d: got err=%v, want ErrClosed", i, err)
		}

		if err := <-closeDone; err != nil {
			t.Fatalf("iteration %d: Close err=%v", i, err)
		}
	}
}

func TestHotPathNext100Bug10_DoubleDoneNoDeadlock(t *testing.T) {
	e := NewEngine(Config[int, string, string]{
		LoneCohort: true,
		RunBatch: func(rows []BatchRow[int, string, string]) ([]RowOutcome[string], error) {
			rows[0].Done("first", nil)
			rows[0].Done("second", nil)
			return nil, errors.New("post-done error")
		},
	})
	r := &QueuedRequest[int, string, string]{
		Ctx:  context.Background(),
		Req:  1,
		Sink: NewRowSink(func(string) bool { return true }),
		Done: make(chan RowOutcome[string], 1),
	}
	done := make(chan struct{})
	go func() {
		e.Execute([]*QueuedRequest[int, string, string]{r})
		close(done)
	}()

	<-done

	got := <-r.Done
	if got.Err != nil || got.Result != "first" {
		t.Fatalf("got (%q, %v), want (%q, nil)", got.Result, got.Err, "first")
	}
}
