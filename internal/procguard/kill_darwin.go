//go:build darwin

package procguard

import "golang.org/x/sys/unix"

func groupSignalEPERMExited(pgid int) bool {
	return shouldTreatGroupEPERMAsSuccess(pgid, listPgrpMembersDarwin)
}

func listPgrpMembersDarwin(pgid int) ([]pgrpMember, error) {
	kps, err := unix.SysctlKinfoProcSlice("kern.proc.pgrp", pgid)
	if err != nil {
		return nil, err
	}
	members := make([]pgrpMember, 0, len(kps))
	for _, kp := range kps {
		members = append(members, pgrpMember{
			PID:  int(kp.Proc.P_pid),
			Stat: uint8(kp.Proc.P_stat),
			Flag: kp.Proc.P_flag,
		})
	}
	return members, nil
}
