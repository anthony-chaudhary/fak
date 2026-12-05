package gateway

import "github.com/anthony-chaudhary/fak/internal/relay"

func a2aVerifiedProgress(task *a2aTask, lr relay.LedgerReader) relay.VerifiedProgress {
	if task == nil {
		return relay.VerifiedProgress{
			Verdict: relay.ProgressUnknown,
			Reason:  "no task to read verified progress for; failing closed",
		}
	}
	if task.LedgerRef != "" && lr == nil {
		return relay.VerifiedProgress{
			Verdict:   relay.ProgressUnknown,
			LedgerRef: task.LedgerRef,
			Reason:    "task names an intent-ledger anchor but no LedgerReader is wired; failing closed rather than asserting progress",
		}
	}
	return relay.ReadVerifiedProgress(relay.ProgressCursor{LedgerRef: task.LedgerRef}, lr)
}
