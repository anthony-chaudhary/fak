package hostiq

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// Pool is a fixed set of persistent workers. Idle workers block on a channel
// receive, so they cost nothing between calls and never spin. Concurrent callers
// are safe; each run hands out tasks dynamically, so which worker computes a task
// never changes its result.
type Pool struct {
	n    int
	jobs chan *poolJob
}

// poolJob is one parallel-for. Tasks are claimed with an atomic counter. A panic in
// a task is recorded and re-raised in the calling goroutine.
type poolJob struct {
	n     int64
	fn    func(task int)
	next  atomic.Int64
	wg    sync.WaitGroup
	once  sync.Once
	pval  any
	fault bool
}

// NewPool starts workers goroutines. workers < 1 means 1.
func NewPool(workers int) *Pool {
	if workers < 1 {
		workers = 1
	}
	p := &Pool{n: workers, jobs: make(chan *poolJob)}
	for i := 0; i < workers; i++ {
		go p.worker()
	}
	return p
}

// Workers reports the worker count.
func (p *Pool) Workers() int { return p.n }

// Close stops the workers. The pool must not be used afterwards.
func (p *Pool) Close() { close(p.jobs) }

func (p *Pool) worker() {
	for j := range p.jobs {
		j.work()
		j.wg.Done()
	}
}

var sharedCrew struct {
	once sync.Once
	p    *Pool
}

// SharedCrew returns the process pool, sized to runtime.NumCPU().
func SharedCrew() *Pool {
	sharedCrew.once.Do(func() { sharedCrew.p = NewPool(runtime.NumCPU()) })
	return sharedCrew.p
}

// run executes fn(0..tasks-1) and waits. The calling goroutine works too.
func (p *Pool) run(tasks int, fn func(task int)) {
	if tasks <= 0 {
		return
	}
	if p.n == 1 || tasks == 1 {
		for t := 0; t < tasks; t++ {
			fn(t)
		}
		return
	}
	j := &poolJob{n: int64(tasks), fn: fn}
	helpers := min(p.n-1, tasks-1)
	j.wg.Add(helpers)
	for i := 0; i < helpers; i++ {
		p.jobs <- j
	}
	j.work()
	j.wg.Wait()
	if j.fault {
		panic(j.pval)
	}
}

func (j *poolJob) work() {
	defer func() {
		if r := recover(); r != nil {
			j.once.Do(func() {
				j.pval = r
				j.fault = true
			})
		}
	}()
	for {
		t := j.next.Add(1) - 1
		if t >= j.n {
			return
		}
		j.fn(int(t))
	}
}
