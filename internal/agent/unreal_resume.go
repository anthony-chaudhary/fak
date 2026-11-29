package agent

// UnrealOpStatus represents the lifecycle state of a persisted async tool op.
type UnrealOpStatus string

const (
	UnrealOpPending   UnrealOpStatus = "pending"
	UnrealOpRunning   UnrealOpStatus = "running"
	UnrealOpSucceeded UnrealOpStatus = "succeeded"
	UnrealOpFailed    UnrealOpStatus = "failed"
)

// UnrealOpRecord captures a persisted tool operation for crash-recovery folding.
type UnrealOpRecord struct {
	CallID       string
	Kind         string // e.g. "shell", "read", "compute"
	Phase        string // e.g. "queued", "process", "done"
	Status       UnrealOpStatus
	CallSettled  bool // true if the tool-call result was already recorded in transcript
	Output       string
	FailureCause string
}

// UnrealResumePlan is the deterministic fold result on session resume.
type UnrealResumePlan struct {
	Redispatch []UnrealOpRecord // safe non-terminal ops to re-run
	Reconcile  []UnrealOpRecord // finished ops whose tool-call result wasn't recorded yet
	Failed     []UnrealOpRecord // ops that cannot be safely re-run (e.g., shell in "process" phase)
	Skipped    []UnrealOpRecord // already-settled calls (never re-run)
}

// FoldUnrealResumeOps partitions persisted operations into redispatch, reconcile,
// fail-unknown, and settled-skip buckets without re-executing settled calls or
// re-running in-flight shell processes whose outcome is unknown.
func FoldUnrealResumeOps(ops []UnrealOpRecord) UnrealResumePlan {
	var plan UnrealResumePlan
	for _, op := range ops {
		if op.CallSettled {
			plan.Skipped = append(plan.Skipped, op)
			continue
		}
		switch op.Status {
		case UnrealOpSucceeded, UnrealOpFailed:
			plan.Reconcile = append(plan.Reconcile, op)
		default:
			if op.Kind == "shell" && op.Phase == "process" {
				failed := op
				failed.Status = UnrealOpFailed
				failed.FailureCause = "outcome unknown after crash during process execution"
				plan.Failed = append(plan.Failed, failed)
			} else {
				plan.Redispatch = append(plan.Redispatch, op)
			}
		}
	}
	return plan
}
