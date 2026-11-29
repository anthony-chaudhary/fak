package radixkv

import "errors"

var (
	ErrAntiRegressHostSpinWait        = errors.New("radixkv: host spin-wait regresses vs blocking wait")
	ErrAntiRegressTenOpCommitBatch    = errors.New("radixkv: commit-every-10-ops regresses command-buffer pacing")
	ErrAntiRegressDutyCycledKeepAlive = errors.New("radixkv: duty-cycled keepalive with idle gaps regresses DVFS")
)

// CommandPacingPolicy validates command-buffer pacing options against known
// negative-result regressions.
type CommandPacingPolicy struct {
	HostSpinWait         bool
	CommitEveryNOps      int
	KeepAliveDutyGapUsec int
}

// ValidateCommandPacing rejects known-regressing command-buffer settings.
func ValidateCommandPacing(p CommandPacingPolicy) error {
	if p.HostSpinWait {
		return ErrAntiRegressHostSpinWait
	}
	if p.CommitEveryNOps >= 10 {
		return ErrAntiRegressTenOpCommitBatch
	}
	if p.KeepAliveDutyGapUsec >= 200 {
		return ErrAntiRegressDutyCycledKeepAlive
	}
	return nil
}
