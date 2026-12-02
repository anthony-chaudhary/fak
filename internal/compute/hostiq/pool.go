package hostiq

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// Pool is a fixed set of persistent workers. Idle workers block on a channel
// receive, so they cost nothing between calls and never spin. Concurrent callers
// are safe; each run hands out tasks dynamically, so which worker computes a task
// never changes its result. Workers are pinned to one CPU each where the OS allows
// it (see pinThread); jobs are recycled, so a run allocates nothing once warm.
type Pool struct {
	n    int
	jobs chan *crewJob
}

// taskRunner is one parallel-for body. Making the body an interface lets callers
// pass a pooled struct instead of allocating a closure per run.
type taskRunner interface {
	runTask(task int)
}

// funcRunner adapts a plain function to taskRunner.
type funcRunner func(task int)

func (f funcRunner) runTask(task int) { f(task) }

// crewJob is one parallel-for. Tasks are claimed with an atomic counter. A panic in
// a task is recorded and re-raised in the calling goroutine.
type crewJob struct {
	n     int64
	r     taskRunner
	next  atomic.Int64
	wg    sync.WaitGroup
	once  sync.Once
	pval  any
	fault bool
}

var jobFree = sync.Pool{New: func() any { return new(crewJob) }}

// NewPool starts workers goroutines. workers < 1 means 1.
func NewPool(workers int) *Pool {
	if workers < 1 {
		workers = 1
	}
	p := &Pool{n: workers, jobs: make(chan *crewJob)}
	for i := 0; i < workers; i++ {
		go p.worker(i)
	}
	return p
}

// Workers reports the worker count.
func (p *Pool) Workers() int { return p.n }

// Close stops the workers. The pool must not be used afterwards.
func (p *Pool) Close() { close(p.jobs) }

func (p *Pool) worker(id int) {
	if pinEnabled {
		pinThread(id % runtime.NumCPU())
	}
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
	p.runTasks(tasks, funcRunner(fn))
}

// runTasks executes r.runTask(0..tasks-1) and waits. The calling goroutine works too.
// It does not allocate once the job pool is warm.
func (p *Pool) runTasks(tasks int, r taskRunner) {
	if tasks <= 0 {
		return
	}
	if p.n == 1 || tasks == 1 {
		for t := 0; t < tasks; t++ {
			r.runTask(t)
		}
		return
	}
	j := jobFree.Get().(*crewJob)
	j.n = int64(tasks)
	j.r = r
	j.next.Store(0)
	j.once = sync.Once{}
	j.pval = nil
	j.fault = false
	helpers := min(p.n-1, tasks-1)
	j.wg.Add(helpers)
	for i := 0; i < helpers; i++ {
		p.jobs <- j
	}
	j.work()
	j.wg.Wait()
	fault, pval := j.fault, j.pval
	j.r = nil
	j.pval = nil
	jobFree.Put(j)
	if fault {
		panic(pval)
	}
}

func (j *crewJob) work() {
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
		j.r.runTask(int(t))
	}
}
