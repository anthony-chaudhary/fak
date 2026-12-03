package toolprocgate

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/hostgrant"
)

func hgBroker(t *testing.T, processes uint64, path string) *SpawnBroker {
	t.Helper()
	if path == "" {
		path = filepath.Join(t.TempDir(), "grants.json")
	}
	return NewSpawnBrokerWithHostGrant(HostGrantConfig{
		Store: hostgrant.Store{Path: path, Capacity: hostgrant.Vector{Processes: processes, Compilers: processes}},
		Owner: hostgrant.Owner{ID: "broker-a", PID: os.Getpid(), StartedAt: time.Unix(1700000000, 0)},
	})
}

func hgAttempt(call string, argv ...string) SpawnAttempt {
	return SpawnAttempt{
		AgentRunID: "run-1", ToolCallID: call, PolicyDigest: "pd", Argv: argv,
		Env:      []EnvVar{{Name: "API_TOKEN", Value: "raw-secret"}},
		CWD:      os.TempDir(),
		Backend:  "guard",
		Envelope: CapabilityEnvelope{Capabilities: []abi.Capability{CapAgentRunSpawn}},
	}
}

func TestSpawnBrokerSharedHostGrantChargesHeavyAndRedacts(t *testing.T) {
	b := hgBroker(t, 2, "")
	g, err := b.Admit(hgAttempt("t1", "go", "build", "--token=raw-secret"))
	if err != nil {
		t.Fatal(err)
	}
	if g.HostGrant == nil || g.HostGrant.Generation == 0 || g.HostGrant.Processes != 1 || !g.HostGrant.Transferable {
		t.Fatalf("host grant = %+v", g.HostGrant)
	}
	found := false
	for _, kv := range g.Env {
		if kv.Name == EnvSpawnHostGrantID && kv.Value == g.HostGrant.ID {
			found = true
		}
	}
	if !found {
		t.Fatalf("env lacks host grant id: %v", g.Env)
	}
	body, _ := json.Marshal(g.HostGrant)
	if strings.Contains(string(body), "pid") || strings.Contains(string(body), "raw-secret") || strings.Contains(string(body), os.TempDir()) {
		t.Fatalf("metadata not redacted: %s", body)
	}
	light, err := b.Admit(hgAttempt("t2", "echo", "hi"))
	if err != nil || light.HostGrant != nil {
		t.Fatalf("light child charged: %+v %v", light.HostGrant, err)
	}
}

func TestSpawnBrokerHeavyChildAdmissionRefusesFullAndReplayIsIdempotent(t *testing.T) {
	b := hgBroker(t, 1, "")
	first, err := b.Admit(hgAttempt("t1", "cargo", "build"))
	if err != nil {
		t.Fatal(err)
	}
	replay, err := b.Admit(hgAttempt("t1", "cargo", "build"))
	if err != nil || replay.HostGrant.ID != first.HostGrant.ID || replay.HostGrant.Generation != first.HostGrant.Generation {
		t.Fatalf("replay double-charged: %+v %v", replay.HostGrant, err)
	}
	_, err = b.Admit(hgAttempt("t2", "cargo", "build"))
	var denied SpawnDeniedError
	if !errors.As(err, &denied) || !errors.Is(err, hostgrant.ErrFull) || denied.Audit.Reason != ReasonHostCapacityFull {
		t.Fatalf("want typed capacity refusal, got %v", err)
	}
	if last := b.Audits()[len(b.Audits())-1]; last.Verdict != SpawnVerdictDeny {
		t.Fatalf("refusal not audited: %+v", last)
	}
	if err := b.ReleaseHostGrant(context.Background(), first.HostGrant); err != nil {
		t.Fatal(err)
	}
	if _, err := b.Admit(hgAttempt("t2", "cargo", "build")); err != nil {
		t.Fatalf("capacity not freed after release: %v", err)
	}
}

func TestSpawnBrokerSharedHostGrantConcurrentAcrossBrokers(t *testing.T) {
	path := filepath.Join(t.TempDir(), "grants.json")
	const n, capacity = 8, 3
	var wg sync.WaitGroup
	var mu sync.Mutex
	ok, full := 0, 0
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			b := hgBroker(t, capacity, path) // independent broker per entrypoint
			_, err := b.Admit(hgAttempt("c"+string(rune('a'+i)), "go", "test"))
			mu.Lock()
			defer mu.Unlock()
			switch {
			case err == nil:
				ok++
			case errors.Is(err, hostgrant.ErrFull):
				full++
			default:
				t.Errorf("unexpected: %v", err)
			}
		}(i)
	}
	wg.Wait()
	if ok != capacity || full != n-capacity {
		t.Fatalf("admitted=%d full=%d, want %d/%d", ok, full, capacity, n-capacity)
	}
}

func TestSpawnBrokerSharedHostGrantFencesStaleOwnership(t *testing.T) {
	b := hgBroker(t, 2, "")
	g, err := b.Admit(hgAttempt("t1", "make"))
	if err != nil {
		t.Fatal(err)
	}
	child := hostgrant.Owner{ID: "child", PID: os.Getpid() + 1, StartedAt: time.Unix(1700000001, 0)}
	moved, err := b.TransferHostGrant(context.Background(), g.HostGrant, child)
	if err != nil || moved.Generation <= g.HostGrant.Generation {
		t.Fatalf("transfer: %+v %v", moved, err)
	}
	if err := b.ReleaseHostGrant(context.Background(), g.HostGrant); !errors.Is(err, hostgrant.ErrFenced) {
		t.Fatalf("stale release not fenced: %v", err)
	}
	if _, err := b.TransferHostGrant(context.Background(), g.HostGrant, child); !errors.Is(err, hostgrant.ErrFenced) {
		t.Fatalf("stale transfer not fenced: %v", err)
	}
	if err := b.ReleaseHostGrant(context.Background(), moved); err != nil {
		t.Fatal(err)
	}
}

func TestSpawnBrokerHeavyChildAdmissionCancelledBeforeLaunchLeavesNoCharge(t *testing.T) {
	b := hgBroker(t, 1, "")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := b.AdmitContext(ctx, hgAttempt("t1", "go", "vet"))
	var denied SpawnDeniedError
	if !errors.As(err, &denied) || denied.Audit.Reason != ReasonHostGrantCancel {
		t.Fatalf("want cancelled refusal, got %v", err)
	}
	if _, err := b.Admit(hgAttempt("t2", "go", "vet")); err != nil {
		t.Fatalf("cancelled attempt leaked capacity: %v", err)
	}
}
