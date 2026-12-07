package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/inferencetopology"
)

// fak-test:runtime fast est=1s
func TestServeTopologyShadowReconcile(t *testing.T) {
	s, err := gateway.New(gateway.Config{})
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	m := gateway.NewFleetMembership(gateway.MembershipConfig{
		UnhealthyAfter: 1,
		Probe:          func(context.Context, gateway.WorkerSpec) bool { return true },
	})
	if err := m.Add(gateway.WorkerSpec{ID: "r0"}); err != nil {
		t.Fatalf("m.Add: %v", err)
	}
	s.SetFleetMembership(m)

	if err := configureServeTopologyShadow(s, nil); err != nil {
		t.Fatalf("nil path: got %v, want nil", err)
	}
	empty := ""
	if err := configureServeTopologyShadow(s, &empty); err != nil {
		t.Fatalf("empty path: got %v, want nil", err)
	}

	missing := filepath.Join(t.TempDir(), "missing.json")
	if err := configureServeTopologyShadow(s, &missing); err == nil {
		t.Fatal("missing path: got nil, want error")
	}

	dir := t.TempDir()
	if err := configureServeTopologyShadow(s, &dir); err == nil {
		t.Fatal("directory path: got nil, want error")
	}

	searchFile, err := os.Open(filepath.Join("..", "..", "internal", "inferencetopology", "testdata", "runtime_search.json"))
	if err != nil {
		t.Fatalf("open runtime_search.json: %v", err)
	}
	defer searchFile.Close()
	search, err := inferencetopology.DecodeRuntimeSearch(searchFile)
	if err != nil {
		t.Fatalf("DecodeRuntimeSearch: %v", err)
	}

	in := gateway.TopologyShadowInput{
		Schema:          gateway.TopologyShadowSchema,
		Search:          search,
		Incumbent:       1,
		HysteresisTicks: 1,
		Objective: gateway.PoolObjective{
			MinReplicas: 1,
			MaxReplicas: 3,
			ScaleStep:   1,
			QueueHigh:   4,
			QueueLow:    1,
			KVUtilHigh:  0.9,
			KVUtilLow:   0.5,
		},
	}
	payload, err := json.Marshal(in)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	shadowPath := filepath.Join(t.TempDir(), "topology_shadow.json")
	if err := os.WriteFile(shadowPath, payload, 0o600); err != nil {
		t.Fatalf("os.WriteFile: %v", err)
	}

	if err := configureServeTopologyShadow(s, &shadowPath); err != nil {
		t.Fatalf("valid shadow file: got %v, want nil", err)
	}
	if _, ok := s.ReconcileTopologyShadow(t.Context(), time.Now()); !ok {
		t.Fatal("expected shadow reconciler to be installed on server")
	}
}

// fak-test:runtime fast est=1s
func TestServeTopologyControllerEmitsTransitionReceipt(t *testing.T) {
	now := time.Date(2026, 11, 2, 5, 0, 30, 0, time.UTC)
	searchFile, err := os.Open(filepath.Join("..", "..", "internal", "inferencetopology", "testdata", "runtime_search.json"))
	if err != nil {
		t.Fatalf("open runtime_search.json: %v", err)
	}
	defer searchFile.Close()
	search, err := inferencetopology.DecodeRuntimeSearch(searchFile)
	if err != nil {
		t.Fatalf("DecodeRuntimeSearch: %v", err)
	}
	search.Workload.Concurrency = 4
	searchReport, err := inferencetopology.SearchRuntimeTopology(t.Context(), search, now)
	if err != nil || searchReport.Chosen == nil {
		t.Fatalf("SearchRuntimeTopology: err=%v chosen=%v", err, searchReport.Chosen)
	}

	in := gateway.TopologyShadowInput{
		Schema:          gateway.TopologyShadowSchema,
		Search:          search,
		Incumbent:       1,
		HysteresisTicks: 2,
		CooldownSeconds: 30,
		Objective: gateway.PoolObjective{
			MinReplicas: 1,
			MaxReplicas: 3,
			ScaleStep:   1,
			QueueHigh:   4,
			QueueLow:    1,
			KVUtilHigh:  0.9,
			KVUtilLow:   0.5,
		},
	}

	var emitted []gateway.TopologyTransitionReceipt
	ctrl := newServeTopologyController(in, func(rec gateway.TopologyTransitionReceipt) {
		emitted = append(emitted, rec)
	})
	if !ctrl.ShadowOnly() {
		t.Fatal("serve topology controller must default to shadow mode")
	}

	shadowReport := gateway.TopologyShadowReport{
		Schema: "fak-topology-shadow-report/1",
		Search: searchReport,
	}
	_ = evaluateServeTopologyReport(t.Context(), ctrl, in, shadowReport, now)
	rec := evaluateServeTopologyReport(t.Context(), ctrl, in, shadowReport, now.Add(time.Second))

	if len(emitted) != 2 {
		t.Fatalf("expected 2 emitted receipts, got %d", len(emitted))
	}
	if rec.Schema != gateway.TopologyTransitionReceiptSchema {
		t.Fatalf("schema mismatch: got %q, want %q", rec.Schema, gateway.TopologyTransitionReceiptSchema)
	}
	if !rec.ShadowOnly || rec.Switched {
		t.Fatalf("expected shadow-only non-mutating receipt, got %+v", rec)
	}
	if rec.Action != "shadow_recommend_switch" || rec.KVTransfer == nil {
		t.Fatalf("expected shadow_recommend_switch with KV transfer receipt, got %+v", rec)
	}
	raw1, err := json.Marshal(rec)
	if err != nil {
		t.Fatalf("json.Marshal(rec): %v", err)
	}
	raw2, err := json.Marshal(emitted[1])
	if err != nil {
		t.Fatalf("json.Marshal(emitted[1]): %v", err)
	}
	if string(raw1) != string(raw2) {
		t.Fatalf("non-deterministic receipt encoding: %s vs %s", raw1, raw2)
	}
}
