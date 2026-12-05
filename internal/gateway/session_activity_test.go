package gateway

import (
	"strconv"
	"testing"
	"time"
)

func TestSessionActivitySnapshotSequence(t *testing.T) {
	a := newSessionActivity()
	base := time.Unix(1_000_000, 0)

	if _, ok := a.snapshot("t1", base); ok {
		t.Fatal("empty registry must report no record for an unseen trace")
	}

	a.beginTurn("t1", base)
	v, ok := a.snapshot("t1", base.Add(3*time.Second))
	if !ok {
		t.Fatal("an open turn must produce a record")
	}
	if v.InflightSeconds != 3 || v.IdleSeconds != 0 {
		t.Fatalf("in-flight age want inflight=3 idle=0, got inflight=%d idle=%d", v.InflightSeconds, v.IdleSeconds)
	}

	a.endTurn("t1")
	a.stampProposed("t1", "Read", base.Add(10*time.Second))
	a.stampProposed("t1", "Task", base.Add(10*time.Second))
	v, ok = a.snapshot("t1", base.Add(25*time.Second))
	if !ok {
		t.Fatal("record must persist after adjudication")
	}
	if v.LastTool != "Task" {
		t.Errorf("last_tool want the last admitted tool Task, got %q", v.LastTool)
	}
	if v.SpawnCount != 1 {
		t.Errorf("spawn_count want 1 (only Task is a spawn shape), got %d", v.SpawnCount)
	}
	if v.InflightSeconds != 0 {
		t.Errorf("no request open after endTurn, want inflight=0, got %d", v.InflightSeconds)
	}
	if v.IdleSeconds != 15 {
		t.Errorf("idle age = now - last adjudication, want 15, got %d", v.IdleSeconds)
	}

	a.beginTurn("t1", base.Add(30*time.Second))
	v, _ = a.snapshot("t1", base.Add(34*time.Second))
	if v.InflightSeconds != 4 || v.IdleSeconds != 0 {
		t.Errorf("re-opened turn want inflight=4 idle=0, got inflight=%d idle=%d", v.InflightSeconds, v.IdleSeconds)
	}
	if v.LastTool != "Task" || v.SpawnCount != 1 {
		t.Errorf("activity must persist across a new turn, got tool=%q spawn=%d", v.LastTool, v.SpawnCount)
	}
}

func TestSessionActivityClampsNegative(t *testing.T) {
	a := newSessionActivity()
	base := time.Unix(2_000_000, 0)
	a.stampProposed("t", "Edit", base)
	v, ok := a.snapshot("t", base.Add(-5*time.Second))
	if !ok {
		t.Fatal("record must exist")
	}
	if v.IdleSeconds != 0 || v.InflightSeconds != 0 {
		t.Errorf("a skewed clock must clamp to 0, got inflight=%d idle=%d", v.InflightSeconds, v.IdleSeconds)
	}
}

func TestSessionActivityNilSafe(t *testing.T) {
	var a *sessionActivity
	base := time.Unix(3_000_000, 0)
	a.beginTurn("t", base)
	a.endTurn("t")
	a.stampProposed("t", "Read", base)
	a.retain(map[string]struct{}{"t": {}})
	if _, ok := a.snapshot("t", base); ok {
		t.Error("nil registry must report no record")
	}
}

func TestSessionActivityRetainFoldsStopped(t *testing.T) {
	a := newSessionActivity()
	base := time.Unix(4_000_000, 0)
	a.stampProposed("live", "Read", base)
	a.stampProposed("gone", "Read", base)
	a.retain(map[string]struct{}{"live": {}})
	if _, ok := a.snapshot("live", base); !ok {
		t.Error("a live trace must be retained")
	}
	if _, ok := a.snapshot("gone", base); ok {
		t.Error("a trace absent from the live set must be folded")
	}
}

func TestSessionActivityCapEvictsColdest(t *testing.T) {
	a := newSessionActivity()
	base := time.Unix(5_000_000, 0)

	a.beginTurn("hot", base)
	a.stampProposed("cold", "Read", base.Add(1*time.Second))
	for i := 0; i < sessionActivityCap-2; i++ {
		a.stampProposed(traceName(i), "Read", base.Add(time.Duration(100+i)*time.Second))
	}
	if len(a.rec) != sessionActivityCap {
		t.Fatalf("registry must be full at the cap, got %d want %d", len(a.rec), sessionActivityCap)
	}
	a.stampProposed("newest", "Read", base.Add(10_000*time.Second))
	if len(a.rec) != sessionActivityCap {
		t.Fatalf("registry must stay bounded at the cap, got %d", len(a.rec))
	}
	if _, ok := a.snapshot("cold", base); ok {
		t.Error("the coldest record must be the eviction victim")
	}
	if _, ok := a.snapshot("hot", base); !ok {
		t.Error("an in-flight trace must survive eviction (it is seen 'now')")
	}
	if _, ok := a.snapshot("newest", base); !ok {
		t.Error("the newest write must be present")
	}
}

func TestSubagentSpawnToolShapes(t *testing.T) {
	for _, tool := range []string{"Task", "spawn_agent", "dispatch", "SubAgent"} {
		if !subagentSpawnTool(tool) {
			t.Errorf("%q should read as a subagent-spawn shape", tool)
		}
	}
	for _, tool := range []string{"Read", "Edit", "Bash", "Grep"} {
		if subagentSpawnTool(tool) {
			t.Errorf("%q must NOT read as a subagent-spawn shape", tool)
		}
	}
}

func traceName(i int) string {
	return "t-" + strconv.Itoa(i)
}
