package orchestration

import (
	"errors"
	"strings"
	"testing"
	"time"
)

func TestValidateSwarmWorkerName(t *testing.T) {
	cases := []struct {
		name string
		want bool
	}{
		{name: "researcher", want: true},
		{name: "coder-1", want: true},
		{name: "a_b_c_123", want: true},
		{name: "1worker", want: true},
		{name: strings.Repeat("a", 24), want: true},
		{name: "", want: false},
		{name: strings.Repeat("a", 25), want: false},
		{name: "all", want: false},
		{name: "coordinator", want: false},
		{name: "coordinator-1", want: false},
		{name: "-bad", want: false},
		{name: "UpperCase", want: false},
		{name: "bad.name", want: false},
	}
	for _, tc := range cases {
		err := ValidateSwarmWorkerName(tc.name)
		if tc.want && err != nil {
			t.Errorf("ValidateSwarmWorkerName(%q) unexpected error: %v", tc.name, err)
		}
		if !tc.want && !errors.Is(err, ErrSwarmInvalidName) {
			t.Errorf("ValidateSwarmWorkerName(%q) expected ErrSwarmInvalidName, got %v", tc.name, err)
		}
	}
}

func TestSwarmAddShardedHomogeneousAndHelpers(t *testing.T) {
	now := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
	s := NewSwarm("sw1", "fak-pro", now)

	if err := s.SetTitle("coordinator", "Refactor auth", now); err != nil {
		t.Fatalf("SetTitle: %v", err)
	}
	if err := s.SetTitle("worker-1", "Unauthorized", now); !errors.Is(err, ErrSwarmPermissionDenied) {
		t.Fatalf("expected ErrSwarmPermissionDenied, got %v", err)
	}

	sharded, err := s.Add(SwarmAddRequest{
		Name:      "audit",
		Brief:     "Audit module",
		Tasks:     []string{"pkg/a", "pkg/b"},
		Workspace: SwarmWorkspaceShare,
	}, now)
	if err != nil {
		t.Fatalf("sharded Add: %v", err)
	}
	if len(sharded) != 2 || sharded[0].Name != "audit-1" || sharded[1].Name != "audit-2" {
		t.Fatalf("unexpected sharded members: %+v", sharded)
	}
	if sharded[0].Workspace != SwarmWorkspaceShare || sharded[0].WorktreeRef == "" {
		t.Fatalf("expected share worktree ref, got %+v", sharded[0])
	}
	if !strings.Contains(sharded[1].Brief, "pkg/b") {
		t.Fatalf("expected slice in brief, got %q", sharded[1].Brief)
	}

	// Recursive helper owned by audit-1, forked from audit-1.
	helpers, err := s.Add(SwarmAddRequest{
		Actor:    "audit-1",
		Name:     "helper",
		Brief:    "Verify edge case",
		ForkFrom: "audit-1",
		N:        2,
	}, now.Add(time.Second))
	if err != nil {
		t.Fatalf("helper Add: %v", err)
	}
	if len(helpers) != 2 || helpers[0].Owner != "audit-1" || helpers[0].ForkFrom != "audit-1" {
		t.Fatalf("unexpected helper ownership/fork: %+v", helpers)
	}
	if helpers[0].Model != "fak-pro" {
		t.Fatalf("expected inherited model fak-pro, got %q", helpers[0].Model)
	}

	// Duplicate rejected.
	if _, err := s.Add(SwarmAddRequest{Name: "audit-1", Brief: "dup"}, now); !errors.Is(err, ErrSwarmDuplicateMember) {
		t.Fatalf("expected ErrSwarmDuplicateMember, got %v", err)
	}
}

func TestSwarmPostMentionWakeupModelSwitchAndKill(t *testing.T) {
	now := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
	s := NewSwarm("sw2", "fak-pro", now)

	if _, err := s.Add(SwarmAddRequest{
		Name:      "writer",
		Brief:     "Implement feature",
		Workspace: SwarmWorkspaceBranch,
	}, now); err != nil {
		t.Fatalf("Add writer: %v", err)
	}
	if _, err := s.Add(SwarmAddRequest{
		Actor: "writer",
		Name:  "sub",
		Brief: "Helper task",
	}, now); err != nil {
		t.Fatalf("Add helper: %v", err)
	}

	// Transition writer to stopped, then wake via @writer mention.
	if _, err := s.SetState("coordinator", "writer", SwarmStateStopped, now); err != nil {
		t.Fatalf("SetState stopped: %v", err)
	}
	post, woken, err := s.Post("coordinator", "Please check @writer and @sub", now.Add(time.Second))
	if err != nil {
		t.Fatalf("Post: %v", err)
	}
	if post.Seq == 0 || len(woken) != 2 || woken[0] != "sub" || woken[1] != "writer" {
		t.Fatalf("unexpected woken=%v post=%+v", woken, post)
	}

	// Model switch while working fails; succeeds while waiting and preserves HistoryEpoch.
	if _, err := s.SetState("writer", "writer", SwarmStateWorking, now); err != nil {
		t.Fatalf("SetState working: %v", err)
	}
	if _, err := s.SwitchModel("coordinator", "writer", "fak-flash", "quota", now); !errors.Is(err, ErrSwarmInvalidState) {
		t.Fatalf("expected ErrSwarmInvalidState when working, got %v", err)
	}
	if _, err := s.SetState("writer", "writer", SwarmStateWaiting, now); err != nil {
		t.Fatalf("SetState waiting: %v", err)
	}
	switched, err := s.SwitchModel("writer", "writer", "fak-flash", "quota exhausted", now)
	if err != nil {
		t.Fatalf("SwitchModel: %v", err)
	}
	if switched.Model != "fak-flash" || switched.HistoryEpoch != 1 || len(switched.ModelHistory) != 1 {
		t.Fatalf("unexpected switched member: %+v", switched)
	}

	// Kill requires landed=true for branch workspace; does not kill helper.
	if _, err := s.Kill("coordinator", "writer", false, now); !errors.Is(err, ErrSwarmWorkspaceUnlanded) {
		t.Fatalf("expected ErrSwarmWorkspaceUnlanded, got %v", err)
	}
	if _, err := s.Kill("coordinator", "writer", true, now); err != nil {
		t.Fatalf("Kill landed: %v", err)
	}
	snap := s.StatusSnapshot()
	var subState SwarmMemberState
	for _, m := range snap.Members {
		if m.Name == "sub" {
			subState = m.State
		}
	}
	if subState != SwarmStateWaiting {
		t.Fatalf("expected helper sub to stay waiting after owner kill, got %s", subState)
	}
}

func TestSwarmStoreRoundTrip(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
	s := NewSwarm("persisted", "fak-pro", now)
	if _, err := s.Add(SwarmAddRequest{Name: "scout", Brief: "Read code"}, now); err != nil {
		t.Fatalf("Add: %v", err)
	}
	if err := SaveSwarmState(dir, s); err != nil {
		t.Fatalf("SaveSwarmState: %v", err)
	}
	loaded, err := LoadSwarmState(dir)
	if err != nil {
		t.Fatalf("LoadSwarmState: %v", err)
	}
	if loaded.ID != "persisted" || len(loaded.Members) != 2 || len(loaded.Board) != 1 {
		t.Fatalf("unexpected loaded state: %+v", loaded)
	}
}
