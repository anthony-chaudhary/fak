package model

import (
	"go/ast"
	"go/parser"
	"go/token"
	"runtime"
	"sync/atomic"
	"testing"
	"time"
)

// TestParSpinProbeCountBoundedByParkWake pins the spin-loop probe cost. Workers must consult
// the GOMAXPROCS probe once at loop start and once per wake from a park, never once per spin:
// runtime.GOMAXPROCS takes the global scheduler lock, and per-spin probing made every idle
// worker contend on it (a G4 DeepSeek V4.1 decode profile had 93.6% of CPU in runtime.lock2).
//
// Counting starts after a warm-up dispatch, so start probes are excluded. Each counted round
// dispatches once and waits until every worker has parked, so each worker wakes exactly once per
// round: expected probes are (width-1)*rounds. The bound allows one extra wake per worker. A
// per-spin probe would record at least parSpinBudget calls per worker per round, far above it.
func TestParSpinProbeCountBoundedByParkWake(t *testing.T) {
	const (
		width  = 4
		rounds = 6
		budget = 1 << 12
	)
	bound := int64((width - 1) * (rounds + 1))

	prevBudget := parSpinBudget
	prevProbe := parProbeProcs
	t.Cleanup(func() {
		// Join the generation this test created before restoring the shared seams, so no
		// worker goroutine reads parSpinBudget or parProbeProcs concurrently with the write.
		parDispatchMu.Lock()
		ensureParPool(1)
		parSpinBudget = prevBudget
		parProbeProcs = prevProbe
		parDispatchMu.Unlock()
	})

	var probes atomic.Int64
	parDispatchMu.Lock()
	ensureParPool(1) // join any pool left by earlier tests; its workers hold the old seams
	parSpinBudget = budget
	parProbeProcs = func() int {
		probes.Add(1)
		return runtime.GOMAXPROCS(0)
	}
	parDispatchMu.Unlock()

	// Warm-up dispatch creates the pool. Once every worker has parked, its start probe is done and
	// no park is mid-transition, so the counted rounds below have no stale wake tokens to race on.
	parFor(64, width, func(lo, hi int) {})
	waitParkedWorkers(t, width-1)
	probes.Store(0)

	for r := 0; r < rounds; r++ {
		parFor(64, width, func(lo, hi int) {})
		waitParkedWorkers(t, width-1)
	}

	got := probes.Load()
	if got > bound {
		t.Fatalf("GOMAXPROCS probes = %d over %d rounds with %d workers; want <= %d (O(park/wake + workers)), per-spin probing would record >= %d",
			got, rounds, width-1, bound, budget*(width-1)*rounds)
	}
}

// waitParkedWorkers blocks until the first n live pool workers have set their sleeping flag,
// meaning each has spun past parSpinBudget and is parked. The deadline is a hang guard only.
func waitParkedWorkers(t *testing.T, n int) {
	t.Helper()
	parDispatchMu.Lock()
	g := parPool
	parDispatchMu.Unlock()
	if g == nil || len(g.slots) < n {
		t.Fatalf("pool missing %d worker slots", n)
	}
	deadline := time.Now().Add(30 * time.Second)
	for {
		parked := 0
		for i := 0; i < n; i++ {
			if g.slots[i].sleeping.Load() {
				parked++
			}
		}
		if parked == n {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("only %d of %d pool workers parked", parked, n)
		}
		runtime.Gosched()
	}
}

// TestParWorkerLoopHasNoDirectGOMAXPROCS guards the shipped regression directly: the
// counting seam above cannot see a direct runtime.GOMAXPROCS call inside parWorkerLoop.
func TestParWorkerLoopHasNoDirectGOMAXPROCS(t *testing.T) {
	f, err := parser.ParseFile(token.NewFileSet(), "parallel.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, d := range f.Decls {
		fn, ok := d.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "parWorkerLoop" {
			continue
		}
		found = true
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			sel, ok := n.(*ast.SelectorExpr)
			if ok && sel.Sel.Name == "GOMAXPROCS" {
				if id, ok := sel.X.(*ast.Ident); ok && id.Name == "runtime" {
					t.Errorf("parWorkerLoop calls runtime.GOMAXPROCS directly; use parProbeProcs outside the spin path")
				}
			}
			return true
		})
	}
	if !found {
		t.Fatal("parWorkerLoop not found in parallel.go")
	}
}
