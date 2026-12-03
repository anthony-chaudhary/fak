package agentqueue

import (
	"errors"
	"path/filepath"
	"testing"
)

func lin(goal, root, parent, task, sess string) *Lineage {
	return &Lineage{GoalID: goal, RootTaskID: root, ParentTaskID: parent, TaskID: task, ParentSessionID: sess}
}

func TestGoalLineageValidate(t *testing.T) {
	if err := (*Lineage)(nil).Validate(); err != nil {
		t.Fatalf("nil lineage must be valid: %v", err)
	}
	good := []*Lineage{lin("g1", "t1", "", "t1", "s1"), lin("g1", "t1", "t1", "t2", "s1")}
	for _, l := range good {
		if err := l.Validate(); err != nil {
			t.Fatalf("%+v: %v", l, err)
		}
	}
	bad := []*Lineage{
		lin("", "t1", "", "t1", ""),
		lin("g1", "t1", "", "t2", ""),   // parentless non-root
		lin("g1", "t1", "t2", "t2", ""), // own parent
		lin("g1", "t1", "t1", "t1", ""), // child is root
		lin("t1", "t1", "", "t1", ""),   // goal conflated with task
		lin("s1", "t1", "", "t1", "s1"), // goal conflated with session
	}
	for _, l := range bad {
		if err := l.Validate(); !errors.Is(err, ErrLineageMismatch) {
			t.Fatalf("%+v: want mismatch, got %v", l, err)
		}
	}
}

func TestPromptTaskGoalLineage(t *testing.T) {
	m := NewPromptTaskManager(0)
	a, err := m.Submit(PromptTaskSpec{Prompt: "p", IdempotencyKey: "k", Lineage: lin("g1", "t1", "", "t1", "s1")})
	if err != nil {
		t.Fatal(err)
	}
	if a.TaskID != "t1" || a.ParentSessionID != "s1" || a.Lineage.GoalID != "g1" {
		t.Fatalf("handle did not bind lineage: %+v", a)
	}
	// Same goal, second session; same session, second goal.
	if _, err := m.Submit(PromptTaskSpec{Prompt: "p", Lineage: lin("g1", "t1", "t1", "t2", "s2")}); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Submit(PromptTaskSpec{Prompt: "p", Lineage: lin("g2", "t3", "", "t3", "s1")}); err != nil {
		t.Fatal(err)
	}
	if n := len(m.ListByGoal("g1")); n != 2 {
		t.Fatalf("g1 tasks = %d", n)
	}
	if n := len(m.ListByParentSession("s1")); n != 2 {
		t.Fatalf("s1 tasks = %d", n)
	}
	// Idempotency collision under a different goal is rejected.
	_, err = m.Submit(PromptTaskSpec{Prompt: "p", IdempotencyKey: "k", ParentSessionID: "s1", Lineage: lin("g9", "t9", "", "t9", "s1")})
	if !errors.Is(err, ErrLineageMismatch) {
		t.Fatalf("want collision rejection, got %v", err)
	}
	// Task/session mismatches rejected.
	if _, err := m.Submit(PromptTaskSpec{TaskID: "x", Lineage: lin("g1", "t5", "", "t5", "")}); !errors.Is(err, ErrLineageMismatch) {
		t.Fatalf("task mismatch: %v", err)
	}
	if _, err := m.Submit(PromptTaskSpec{ParentSessionID: "sX", Lineage: lin("g1", "t6", "", "t6", "s1")}); !errors.Is(err, ErrLineageMismatch) {
		t.Fatalf("session mismatch: %v", err)
	}
}

func TestTaskLineageSnapshotRoundTripAndImmutable(t *testing.T) {
	l := lin("g1", "t1", "", "t1", "s1")
	snap := Snapshot{
		Generation: "1",
		Pool:       PoolSpec{ID: "p", Min: 0, Desired: 1, Max: 1},
		Intents:    []Intent{{ID: "i1", State: IntentQueued, Lineage: l}, {ID: "legacy", State: IntentHeld}},
	}
	path := filepath.Join(t.TempDir(), "q.json")
	st := FileStore(path)
	if err := st.Save(snap); err != nil {
		t.Fatal(err)
	}
	got, err := st.Load()
	if err != nil {
		t.Fatal(err)
	}
	if !got.Intents[0].Lineage.Equal(l) || got.Intents[1].Lineage != nil {
		t.Fatalf("lineage lost on restart readback: %+v", got.Intents)
	}
	r, err := Reconcile(got)
	if err != nil || len(r.Start) != 1 || !r.Start[0].Lineage.Equal(l) {
		t.Fatalf("receipt lineage: %+v err=%v", r, err)
	}
	// Attempt must carry the intent's goal; a different goal is rejected.
	got.Attempts = []Attempt{{ID: "a1", IntentID: "i1", State: AttemptRunning, Lineage: lin("g2", "t1", "", "t1", "s1")}}
	if _, err := Reconcile(got); !errors.Is(err, ErrLineageMismatch) {
		t.Fatalf("goal drift must be rejected: %v", err)
	}
	got.Attempts[0].Lineage = l
	if _, err := Reconcile(got); err != nil {
		t.Fatal(err)
	}
}
