package orchestration

import (
	"errors"
	"testing"
	"time"
)

func TestSwarmChannelValidationAndRoles(t *testing.T) {
	t.Run("channel_names", func(t *testing.T) {
		for _, okName := range []string{"backend", "api-v2", "a"} {
			if err := ValidateSwarmChannelName(okName); err != nil {
				t.Errorf("ValidateSwarmChannelName(%q) unexpected err: %v", okName, err)
			}
		}
		for _, badName := range []string{"", "main", "all", "here", "BadCap", "1num", "-lead"} {
			if err := ValidateSwarmChannelName(badName); !errors.Is(err, ErrSwarmInvalidChannel) {
				t.Errorf("ValidateSwarmChannelName(%q) expected ErrSwarmInvalidChannel, got %v", badName, err)
			}
		}
	})

	t.Run("effective_roles_and_channels", func(t *testing.T) {
		if !IsRoleWorker("narrator", "") || !IsRoleWorker("monitor-2", SwarmRoleWorker) {
			t.Fatalf("expected legacy narrator/monitor names to resolve as role workers")
		}
		if IsRoleWorker("coder-1", SwarmRoleWorker) {
			t.Fatalf("coder-1 should not be a role worker")
		}
		if got := EffectiveChannels(SwarmRoleCoordinator, nil, "coordinator"); len(got) != 1 || got[0] != SwarmChannelAll {
			t.Fatalf("expected coordinator default [*], got %v", got)
		}
		if got := EffectiveChannels(SwarmRoleWorker, nil, "coder-1"); len(got) != 0 {
			t.Fatalf("expected worker default empty, got %v", got)
		}
	})
}

func TestSwarmCopyPrefixMentionsAndChannelsVisibility(t *testing.T) {
	now := time.Date(2026, 12, 4, 10, 0, 0, 0, time.UTC)
	s := NewSwarm("ch-sw", "qwen3.8", now)
	if _, err := s.Add(SwarmAddRequest{Name: "worker", Brief: "Work", N: 2}, now); err != nil {
		t.Fatalf("Add workers: %v", err)
	}
	if _, err := s.Add(SwarmAddRequest{Name: "observer", Brief: "Watch"}, now); err != nil {
		t.Fatalf("Add observer: %v", err)
	}
	if _, err := s.Add(SwarmAddRequest{Name: "monitor", Brief: "Monitor", Role: SwarmRoleMonitor}, now); err != nil {
		t.Fatalf("Add monitor: %v", err)
	}

	if !MatchesSwarmMention("Ping @worker", "worker-1") || !MatchesSwarmMention("Ping @WORKER", "worker-2") {
		t.Fatalf("expected copy-prefix @worker to match worker-1 and worker-2")
	}
	if MatchesSwarmMention("email user@worker.com", "worker-1") {
		t.Fatalf("unexpected match inside email-like token")
	}

	if _, _, err := s.CreateChannel("coordinator", "backend", "API", now); err != nil {
		t.Fatalf("CreateChannel: %v", err)
	}
	if _, err := s.SubscribeChannel("coordinator", "backend", []string{"worker-1"}, now); err != nil {
		t.Fatalf("SubscribeChannel: %v", err)
	}

	p1, woken1, err := s.PostInChannel("coordinator", "backend", "Hello @#backend", now)
	if err != nil {
		t.Fatalf("PostInChannel: %v", err)
	}
	if p1.Channel != "backend" || len(woken1) != 2 {
		t.Fatalf("expected monitor + worker-1 woken via @#backend, got woken=%v", woken1)
	}

	if _, err := s.UnsubscribeChannel("coordinator", "backend", []string{"worker-1"}, now); err != nil {
		t.Fatalf("UnsubscribeChannel: %v", err)
	}
	if _, _, err := s.PostInChannel("coordinator", "backend", "After unsub @#backend", now); err != nil {
		t.Fatalf("PostInChannel 2: %v", err)
	}

	w1View := ComputeMemberView("worker-1", SwarmRoleWorker, s.Members[s.memberIndex("worker-1")].Channels, s.Board, s.Channels)
	if !w1View.Visible[p1.Seq-1] {
		t.Fatalf("worker-1 should see p1 while subscribed")
	}
	if w1View.Visible[len(s.Board)-1] {
		t.Fatalf("worker-1 should not see post after unsubscribe")
	}
	obsView := ComputeMemberView("observer", SwarmRoleWorker, nil, s.Board, s.Channels)
	if obsView.Visible[p1.Seq-1] {
		t.Fatalf("observer should not see #backend post")
	}
	if _, _, err := s.ArchiveChannel("coordinator", "backend", now); err != nil {
		t.Fatalf("ArchiveChannel: %v", err)
	}
	if _, _, err := s.PostInChannel("coordinator", "backend", "Archived", now); !errors.Is(err, ErrSwarmInvalidChannel) {
		t.Fatalf("expected ErrSwarmInvalidChannel posting to archived channel, got %v", err)
	}
}

func TestSwarmMarkReadAndParkWaitGuard(t *testing.T) {
	now := time.Date(2026, 12, 4, 10, 0, 0, 0, time.UTC)
	s := NewSwarm("park-sw", "qwen3.8", now)
	if _, err := s.Add(SwarmAddRequest{Name: "coder", Brief: "Code"}, now); err != nil {
		t.Fatalf("Add: %v", err)
	}
	p, _, err := s.Post("coordinator", "Please review @coder", now)
	if err != nil {
		t.Fatalf("Post: %v", err)
	}
	if got := VisibleUnreadCount(s, "coder"); got != 2 {
		t.Fatalf("expected 2 unread posts (brief + post), got %d", got)
	}

	m, parked, err := s.ParkWait("coder", 0, SwarmWakeMentions, now)
	if err != nil {
		t.Fatalf("ParkWait: %v", err)
	}
	if parked || m.LastParkBlockedSeq != p.Seq {
		t.Fatalf("expected park to be blocked at seq %d, got parked=%v blocked=%d", p.Seq, parked, m.LastParkBlockedSeq)
	}

	if _, err := s.MarkRead("coder", p.Seq, now); err != nil {
		t.Fatalf("MarkRead: %v", err)
	}
	if got := VisibleUnreadCount(s, "coder"); got != 0 {
		t.Fatalf("expected 0 unread after MarkRead, got %d", got)
	}
	m2, parked2, err := s.ParkWait("coder", p.Seq, SwarmWakeMentions, now)
	if err != nil || !parked2 || m2.WaitSince != p.Seq || m2.WakeMode != SwarmWakeMentions {
		t.Fatalf("expected clean park after MarkRead, got parked=%v m=%+v err=%v", parked2, m2, err)
	}
}
