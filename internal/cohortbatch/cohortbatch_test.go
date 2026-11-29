package cohortbatch

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type fakeClock struct {
	mu     sync.Mutex
	now    time.Time
	timers map[*fakeTimer]struct{}
	armed  chan time.Duration
}

type fakeTimer struct {
	at time.Time
	ch chan time.Time
}

func newFakeClock() *fakeClock {
	return &fakeClock{
		now:    time.Unix(1000, 0),
		timers: map[*fakeTimer]struct{}{},
		armed:  make(chan time.Duration, 64),
	}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) After(d time.Duration) (<-chan time.Time, func()) {
	c.mu.Lock()
	t := &fakeTimer{at: c.now.Add(d), ch: make(chan time.Time, 1)}
	c.timers[t] = struct{}{}
	c.mu.Unlock()
	c.armed <- d
	return t.ch, func() {
		c.mu.Lock()
		delete(c.timers, t)
		c.mu.Unlock()
	}
}

func (c *fakeClock) advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
	for t := range c.timers {
		if !t.at.After(c.now) {
			t.ch <- c.now
			delete(c.timers, t)
		}
	}
}

func (c *fakeClock) waitArmed(t *testing.T) time.Duration {
	t.Helper()
	select {
	case d := <-c.armed:
		return d
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for timer arm")
		return 0
	}
}

// fak-test:runtime fast est=5ms
func TestCollectAdaptiveGapMaxWaitAndDeadEviction(t *testing.T) {
	clk := newFakeClock()
	cfg := AdmissionConfig{Gap: DefaultGap, MaxWait: DefaultMaxWait, MaxWidth: 16, Clock: clk}
	q := make(chan int, 16)
	out := make(chan []int, 1)
	go func() {
		out <- Collect(cfg, 1, q, func(v int) bool { return v >= 0 })
	}()
	for _, v := range []int{2, -1, 3, 4} {
		clk.waitArmed(t)
		clk.advance(time.Millisecond)
		q <- v
	}
	clk.waitArmed(t)
	clk.advance(DefaultGap)
	got := <-out
	if want := []int{1, 2, 3, 4}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Collect = %v, want %v", got, want)
	}

	clk2 := newFakeClock()
	cfg2 := AdmissionConfig{Gap: DefaultGap, MaxWait: DefaultMaxWait, MaxWidth: 4, Clock: clk2}
	q2 := make(chan int, 4)
	q2 <- 2
	q2 <- 3
	q2 <- 4
	if got := Collect(cfg2, 1, q2, nil); !reflect.DeepEqual(got, []int{1, 2, 3, 4}) {
		t.Fatalf("full queue Collect = %v, want [1 2 3 4]", got)
	}
	if len(clk2.armed) != 0 {
		t.Fatalf("full queue armed %d timers, want 0", len(clk2.armed))
	}

	clk3 := newFakeClock()
	cfg3 := AdmissionConfig{Gap: 4 * time.Millisecond, MaxWait: 10 * time.Millisecond, MaxWidth: 16, Clock: clk3}
	q3 := make(chan int, 16)
	start := clk3.Now()
	done := make(chan []int, 1)
	go func() { done <- Collect(cfg3, 1, q3, nil) }()
	for i := 2; ; i++ {
		select {
		case d := <-clk3.armed:
			if d >= 3*time.Millisecond {
				clk3.advance(3 * time.Millisecond)
				q3 <- i
			} else {
				clk3.advance(d)
			}
		case got := <-done:
			if elapsed := clk3.Now().Sub(start); elapsed != 10*time.Millisecond {
				t.Fatalf("MaxWait closed after %s, want 10ms (got %v)", elapsed, got)
			}
			return
		case <-time.After(5 * time.Second):
			t.Fatal("Collect hung")
		}
	}
}

// fak-test:runtime fast est=5ms
func TestWaitBurstCoalescesSpreadArrivals(t *testing.T) {
	clk0 := newFakeClock()
	WaitBurst(AdmissionConfig{Gap: 0, MaxWait: DefaultMaxWait, MaxWidth: 4, Clock: clk0}, make(chan struct{}), func() int { return 1 })
	if len(clk0.armed) != 0 {
		t.Fatal("zero gap armed a timer")
	}

	clk := newFakeClock()
	notify := make(chan struct{}, 4)
	var ready atomic.Int32
	ready.Store(1)
	done := make(chan struct{})
	go func() {
		WaitBurst(AdmissionConfig{Gap: 4 * time.Millisecond, MaxWait: 20 * time.Millisecond, MaxWidth: 4, Clock: clk}, notify, func() int {
			return int(ready.Load())
		})
		close(done)
	}()
	clk.waitArmed(t)
	clk.advance(2 * time.Millisecond)
	ready.Store(2)
	notify <- struct{}{}
	clk.waitArmed(t)
	clk.advance(4 * time.Millisecond)
	<-done
	if ready.Load() != 2 {
		t.Fatalf("ready = %d, want 2", ready.Load())
	}
}

// fak-test:runtime fast est=5ms
func TestRowSinkClosePreventsPostCloseEmit(t *testing.T) {
	entered := make(chan struct{})
	release := make(chan struct{})
	var calls atomic.Int32
	s := NewRowSink(func(tok int) bool {
		if calls.Add(1) == 1 {
			close(entered)
			<-release
		}
		return true
	})
	sendDone := make(chan bool, 1)
	go func() { sendDone <- s.Send(1) }()
	<-entered
	closeDone := make(chan struct{})
	go func() {
		s.Close()
		close(closeDone)
	}()
	close(release)
	<-closeDone
	if !<-sendDone {
		t.Fatal("in-flight send should have returned true")
	}
	if s.Send(2) {
		t.Fatal("Send after Close must return false")
	}
	if calls.Load() != 1 {
		t.Fatalf("emit called %d times, want 1", calls.Load())
	}
}

// fak-test:runtime fast est=5ms
func TestByteLedgerAndAdmitCohortMemory(t *testing.T) {
	l := NewByteLedger(300)
	l.Set("slot:1", KindSlot, 150)
	l.Set("slot:2", KindLazyPrefill, 50)
	l.Set("cohort_arena", KindCohortArena, 100)
	snap := l.Snapshot()
	if snap.Total != 300 || snap.SlotBytes != 150 || snap.LazyPrefillBytes != 50 || snap.CohortArenaBytes != 100 {
		t.Fatalf("unexpected snapshot: %+v", snap)
	}
	var order []string
	arenasCached := true
	AdmitCohortMemory(
		l,
		250,
		&arenasCached,
		func(need int64) int64 {
			order = append(order, "shed")
			l.Delete("slot:1")
			l.Delete("slot:2")
			return 200
		},
		nil,
		func() {
			order = append(order, "release")
		},
	)
	if want := []string{"shed", "release"}; !reflect.DeepEqual(order, want) {
		t.Fatalf("admission order = %v, want %v", order, want)
	}
	if arenasCached || l.Total() != 0 {
		t.Fatalf("after admission arenasCached=%v total=%d, want false/0", arenasCached, l.Total())
	}
}

// fak-test:runtime fast est=5ms
func TestPrefixHitWatchRateLimitAndReset(t *testing.T) {
	var w PrefixHitWatch
	if msg := w.Observe(1000, 0, true); msg != "" {
		t.Fatalf("small prompt alerted: %q", msg)
	}
	if msg := w.Observe(5000, 0, true); msg != "" {
		t.Fatalf("miss 1 alerted: %q", msg)
	}
	if msg := w.Observe(5000, 0, true); !strings.Contains(msg, "RED FLAG: kv_prefix_zero_hit_streak") {
		t.Fatalf("miss 2 did not alert: %q", msg)
	}
	if msg := w.Observe(5000, 0, true); msg != "" {
		t.Fatalf("miss 3 was not rate-limited: %q", msg)
	}
	if msg := w.Observe(5000, 64, true); msg != "" {
		t.Fatalf("hit alerted: %q", msg)
	}
	if msg := w.Observe(5000, 0, true); msg != "" {
		t.Fatalf("miss 1 after reset alerted: %q", msg)
	}
}

type testReq struct {
	id       int
	prompt   int
	maxNew   int
	sampled  bool
	panicNow bool
}

type testRes struct {
	tokens int
	cached int
	width  int
}

// fak-test:runtime fast est=10ms
func TestEngineMixedBatchScalarHoLBackfillAndRefusalHalving(t *testing.T) {
	errMem := errors.New("device OOM")
	var batchWidths []int
	var scalarIDs []int
	clk := newFakeClock()

	eng := NewEngine(Config[testReq, testRes, int]{
		Admission: AdmissionConfig{Gap: DefaultGap, MaxWait: DefaultMaxWait, MaxWidth: 8, Clock: clk},
		CanBatch:  func(r testReq) bool { return !r.sampled },
		Positions: func(r testReq, headroom int) int {
			return InitialReservePositions(r.prompt, r.maxNew, headroom)
		},
		StampWidth:      func(res testRes, w int) testRes { res.width = w; return res },
		IsMemoryRefusal: func(err error) bool { return errors.Is(err, errMem) },
		RunScalar: func(_ context.Context, r testReq, emit func(int) bool) (testRes, error) {
			scalarIDs = append(scalarIDs, r.id)
			emit(r.id * 10)
			return testRes{tokens: 1}, nil
		},
		RunBatch: func(rows []BatchRow[testReq, testRes, int]) ([]RowOutcome[testRes], error) {
			batchWidths = append(batchWidths, len(rows))
			if len(rows) > 2 {
				return nil, errMem
			}
			out := make([]RowOutcome[testRes], len(rows))
			for i, row := range rows {
				row.Emit(row.Request.id * 10)
				out[i] = RowOutcome[testRes]{Result: testRes{tokens: 1}}
			}
			return out, nil
		},
	})

	reqs := []testReq{
		{id: 1, prompt: 4, maxNew: 2},
		{id: 2, prompt: 4, maxNew: 2, sampled: true},
		{id: 3, prompt: 4, maxNew: 2},
		{id: 4, prompt: 4, maxNew: 2},
		{id: 5, prompt: 4, maxNew: 2},
	}
	emitted := make([][]int, len(reqs))
	group := make([]*QueuedRequest[testReq, testRes, int], len(reqs))
	for i, r := range reqs {
		idx := i
		group[i] = &QueuedRequest[testReq, testRes, int]{
			Ctx:  context.Background(),
			Req:  r,
			Sink: NewRowSink(func(tok int) bool { emitted[idx] = append(emitted[idx], tok); return true }),
			Done: make(chan RowOutcome[testRes], 1),
		}
	}
	eng.Execute(group)

	for i, r := range reqs {
		res := <-group[i].Done
		if res.Err != nil || res.Result.tokens != 1 {
			t.Fatalf("row %d: res=%+v err=%v", i, res.Result, res.Err)
		}
		if want := []int{r.id * 10}; !reflect.DeepEqual(emitted[i], want) {
			t.Fatalf("row %d emitted=%v, want %v", i, emitted[i], want)
		}
	}
	if !reflect.DeepEqual(scalarIDs, []int{2}) {
		t.Fatalf("scalarIDs=%v, want [2]", scalarIDs)
	}
	if !reflect.DeepEqual(batchWidths, []int{4, 2, 2}) {
		t.Fatalf("batchWidths=%v, want [4 2 2] (refusal halved)", batchWidths)
	}
	st := eng.Stats()
	if st.SplitGroups != 1 || st.ScalarGroups != 1 || st.BatchGroups != 3 {
		t.Fatalf("unexpected stats: %+v", st)
	}
}

// fak-test:runtime fast est=10ms
func TestEngineDynamicAdmissionHoLBackfillAndPanicRecovery(t *testing.T) {
	clk := newFakeClock()
	eng := NewEngine(Config[testReq, testRes, int]{
		Admission:           AdmissionConfig{Gap: time.Millisecond, MaxWait: time.Millisecond, MaxWidth: 4, Clock: clk},
		HoLBackfillMax:      2,
		HoLBackfillExplicit: true,
		Positions:           func(r testReq, headroom int) int { return r.prompt + r.maxNew },
		CanBatch:            func(r testReq) bool { return !r.sampled },
		RunScalar: func(_ context.Context, r testReq, emit func(int) bool) (testRes, error) {
			emit(r.id)
			return testRes{tokens: 1}, nil
		},
		RunBatchAdmitting: func(rows []BatchRow[testReq, testRes, int], admit func(int) (BatchRow[testReq, testRes, int], bool)) ([]RowOutcome[testRes], error) {
			for _, row := range rows {
				if row.Request.panicNow {
					panic("boom")
				}
				row.Emit(row.Request.id)
				row.Done(testRes{tokens: 1}, nil)
			}
			for {
				next, ok := admit(100)
				if !ok {
					break
				}
				next.Emit(next.Request.id)
				next.Done(testRes{tokens: 1}, nil)
			}
			return nil, nil
		},
	})

	mk := func(r testReq) *QueuedRequest[testReq, testRes, int] {
		return &QueuedRequest[testReq, testRes, int]{
			Ctx:  context.Background(),
			Req:  r,
			Sink: NewRowSink(func(int) bool { return true }),
			Done: make(chan RowOutcome[testRes], 1),
		}
	}
	initRow := mk(testReq{id: 1, prompt: 10, maxNew: 4})
	big := mk(testReq{id: 2, prompt: 500, maxNew: 10})
	s1 := mk(testReq{id: 3, prompt: 10, maxNew: 4})
	s2 := mk(testReq{id: 4, prompt: 10, maxNew: 4})
	s3 := mk(testReq{id: 5, prompt: 10, maxNew: 4})
	eng.queue <- big
	eng.queue <- s1
	eng.queue <- s2
	eng.queue <- s3

	eng.cfg.LoneCohort = true
	eng.Execute([]*QueuedRequest[testReq, testRes, int]{initRow})
	if eng.pending != big {
		t.Fatal("oversized row must become pending")
	}
	if st := eng.Stats(); st.AdmittedRows != 2 || st.HoLBackfills != 2 {
		t.Fatalf("admitted=%d backfills=%d, want 2/2", st.AdmittedRows, st.HoLBackfills)
	}
	if r := <-s1.Done; r.Err != nil {
		t.Fatalf("s1 err: %v", r.Err)
	}
	if r := <-s2.Done; r.Err != nil {
		t.Fatalf("s2 err: %v", r.Err)
	}
	select {
	case <-s3.Done:
		t.Fatal("s3 must not be backfilled past HoLBackfillMax=2")
	default:
	}

	panicRow := mk(testReq{id: 99, prompt: 4, maxNew: 2, panicNow: true})
	eng.Execute([]*QueuedRequest[testReq, testRes, int]{panicRow})
	if res := <-panicRow.Done; res.Err == nil || !strings.Contains(res.Err.Error(), "panic: boom") {
		t.Fatalf("panic recovery err = %v, want panic: boom", res.Err)
	}

	if err := eng.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if res := <-big.Done; !errors.Is(res.Err, ErrClosed) {
		t.Fatalf("big drain err = %v, want ErrClosed", res.Err)
	}
	if res := <-s3.Done; !errors.Is(res.Err, ErrClosed) {
		t.Fatalf("s3 drain err = %v, want ErrClosed", res.Err)
	}
}

// fak-test:runtime fast est=5ms
func TestSplitByTokenBudget(t *testing.T) {
	got := SplitByTokenBudget([]int{60, 50, 40, 120}, 100)
	want := [][]int{{0, 2}, {1}, {3}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("SplitByTokenBudget = %v, want %v", got, want)
	}
}
