package procguard

const (
	// Darwin <sys/proc.h> process state/flag constants for zombie and exiting
	// group members.
	darwinSZOMB  uint8 = 5
	darwinPWEXIT int32 = 0x00002000
)

type pgrpMember struct {
	PID  int
	Stat uint8
	Flag int32
}

func isPgrpMemberExitingOrZombie(m pgrpMember) bool {
	return m.Stat == darwinSZOMB || (m.Flag&darwinPWEXIT) != 0
}

// shouldTreatGroupEPERMAsSuccess checks whether an EPERM from kill(-pgid)
// occurred because every remaining member in pgid is already a zombie (SZOMB)
// or exiting (P_WEXIT).
func shouldTreatGroupEPERMAsSuccess(pgid int, listMembers func(int) ([]pgrpMember, error)) bool {
	if pgid <= 0 || listMembers == nil {
		return false
	}
	members, err := listMembers(pgid)
	if err != nil || len(members) == 0 {
		return false
	}
	for _, m := range members {
		if !isPgrpMemberExitingOrZombie(m) {
			return false
		}
	}
	return true
}
