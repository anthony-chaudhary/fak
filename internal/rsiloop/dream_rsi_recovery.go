package rsiloop

// BranchDisposition is the evidence-backed decision for a discovery branch.
type BranchDisposition string

const (
	BranchContinue BranchDisposition = "continue"
	BranchReserve  BranchDisposition = "reserve"
	BranchClose    BranchDisposition = "close"
)

// ClassifyBranch evaluates a branch's sequence of attempt outcomes.
// A single repairable failure does not close the branch; a later success
// reopens it; zero valid attempts are flagged as underexplored rather than
// auto-closed until minEvidence attempts accrue.
func ClassifyBranch(attempts []AttemptNode, minEvidence int, baselineScore float64) (BranchDisposition, AttemptOutcome) {
	if len(attempts) == 0 {
		return BranchContinue, OutcomeUnderexplored
	}
	if minEvidence <= 0 {
		minEvidence = 3
	}

	validCount := 0
	repairableCount := 0
	bestValid := 0.0
	last := attempts[len(attempts)-1]

	if last.Outcome == OutcomeHardUnrecoverable {
		return BranchClose, OutcomeHardUnrecoverable
	}
	for _, a := range attempts {
		if a.Valid {
			validCount++
			if a.Score > bestValid {
				bestValid = a.Score
			}
		} else if a.Outcome == OutcomeRepairableImpl {
			repairableCount++
		}
	}

	if last.Valid && last.Score >= baselineScore {
		return BranchContinue, OutcomeSuccess
	}
	if last.Outcome == OutcomeRepairableImpl && repairableCount == 1 && validCount == 0 {
		return BranchContinue, OutcomeRepairableImpl
	}
	if validCount == 0 && len(attempts) < minEvidence {
		return BranchReserve, OutcomeUnderexplored
	}
	if len(attempts) >= minEvidence && bestValid < baselineScore {
		return BranchClose, OutcomeRepeatedUnpromising
	}
	return BranchContinue, OutcomeUnderexplored
}
