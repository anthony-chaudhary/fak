package safecommit

import "github.com/anthony-chaudhary/fak/internal/checkerpin"

const ReasonCheckerTampered = checkerpin.ReasonCheckerTampered

const checkerAbsent = "absent"

type CheckerBaseline = checkerpin.CheckerBaseline

type CheckerDrift = checkerpin.CheckerDrift

func PinCheckers(root string, paths []string) (CheckerBaseline, error) {
	return checkerpin.PinCheckers(root, paths)
}

func VerifyCheckers(root string, baseline CheckerBaseline) CheckerDrift {
	return checkerpin.VerifyCheckers(root, baseline)
}

func GuardCheckerPin(root string, baseline CheckerBaseline) (reason string, refused bool) {
	return checkerpin.GuardCheckerPin(root, baseline)
}
