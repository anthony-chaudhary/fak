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
