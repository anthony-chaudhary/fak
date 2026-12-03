package procguard

import (
	"errors"
	"testing"
)

func TestU6GroupSignalEPERMAllZombieOrExitingTreatedAsSuccess(t *testing.T) {
	tests := []struct {
		name    string
		pgid    int
		members []pgrpMember
		err     error
		want    bool
	}{
		{
			name: "all_zombie",
			pgid: 42,
			members: []pgrpMember{
				{PID: 42, Stat: darwinSZOMB},
				{PID: 43, Stat: darwinSZOMB},
			},
			want: true,
		},
		{
			name: "all_exiting",
			pgid: 42,
			members: []pgrpMember{
				{PID: 42, Stat: 2, Flag: darwinPWEXIT},
			},
			want: true,
		},
		{
			name: "mixed_zombie_and_exiting",
			pgid: 42,
			members: []pgrpMember{
				{PID: 42, Stat: darwinSZOMB},
				{PID: 44, Stat: 2, Flag: darwinPWEXIT | 0x4},
			},
			want: true,
		},
		{
			name: "one_live_member_fails",
			pgid: 42,
			members: []pgrpMember{
				{PID: 42, Stat: darwinSZOMB},
				{PID: 45, Stat: 2, Flag: 0},
			},
			want: false,
		},
		{
			name:    "empty_members_fails",
			pgid:    42,
			members: nil,
			want:    false,
		},
		{
			name: "sysctl_error_fails",
			pgid: 42,
			err:  errors.New("eperm"),
			want: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := shouldTreatGroupEPERMAsSuccess(tc.pgid, func(int) ([]pgrpMember, error) {
				return tc.members, tc.err
			})
			if got != tc.want {
				t.Fatalf("shouldTreatGroupEPERMAsSuccess = %v, want %v", got, tc.want)
			}
		})
	}
}
