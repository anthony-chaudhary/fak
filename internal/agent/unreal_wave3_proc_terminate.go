package agent

import "time"

// UnrealTerminatePolicy defines the SIGTERM -> exponential poll -> SIGKILL
// escalation and post-exit pipe deadline drain parameters.
type UnrealTerminatePolicy struct {
	InitialPoll time.Duration
	MaxPoll     time.Duration
	KillGrace   time.Duration
}

func DefaultUnrealTerminatePolicy() UnrealTerminatePolicy {
	return UnrealTerminatePolicy{
		InitialPoll: 1 * time.Millisecond,
		MaxPoll:     50 * time.Millisecond,
		KillGrace:   5 * time.Second,
	}
}

// NextPollBackoff doubles cur up to MaxPoll.
func (p UnrealTerminatePolicy) NextPollBackoff(cur time.Duration) time.Duration {
	if cur <= 0 {
		return p.InitialPoll
	}
	next := cur * 2
	if next > p.MaxPoll {
		return p.MaxPoll
	}
	return next
}

// ShouldEscalateToKill reports whether elapsed >= KillGrace while the group or
// leader is still alive.
func (p UnrealTerminatePolicy) ShouldEscalateToKill(elapsed time.Duration, groupGone, leaderReaped bool) bool {
	if groupGone && leaderReaped {
		return false
	}
	return elapsed >= p.KillGrace
}

// PostLeaderExitActions returns the cleanup sequence after the leader exits:
// kill residual process group members and set an immediate read deadline on
// inherited stdout/stderr pipes before draining.
func PostLeaderExitActions(hasProcessGroup bool) []string {
	var actions []string
	if hasProcessGroup {
		actions = append(actions, "kill_group")
	} else {
		actions = append(actions, "kill_pid")
	}
	actions = append(actions, "set_pipe_read_deadline_now", "drain_pipes")
	return actions
}
