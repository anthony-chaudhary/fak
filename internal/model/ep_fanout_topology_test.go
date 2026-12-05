package model

import (
	"errors"
	"testing"
)

func TestValidateEPFanoutCoverage(t *testing.T) {
	cases := []struct {
		name       string
		worldSize  int
		followers  []string
		wantReason EPFanoutCoverReason // "" => expect nil (well-formed)
	}{
		{"two-rank world, one follower", 2, []string{"http://a/v1/chat/completions"}, ""},
		{"four-rank world, three followers", 4, []string{"a", "b", "c"}, ""},
		{"eight-rank world, seven followers", 8, []string{"1", "2", "3", "4", "5", "6", "7"}, ""},

		{"short by one", 4, []string{"a", "b"}, EPCoverMiscount},
		{"over-count includes front rank", 3, []string{"a", "b", "c"}, EPCoverMiscount},
		{"far short", 5, []string{"a"}, EPCoverMiscount},

		{"duplicate at correct count", 3, []string{"a", "a"}, EPCoverDuplicateRank},
		{"duplicate and miscount", 4, []string{"a", "a"}, EPCoverDuplicateRank},

		{"blank endpoint", 3, []string{"a", "   "}, EPCoverEmptyAddress},
		{"empty string endpoint", 2, []string{""}, EPCoverEmptyAddress},

		{"world of one", 1, nil, EPCoverDegenerateWorld},
		{"world of zero", 0, nil, EPCoverDegenerateWorld},
		{"world of one with a stray follower", 1, []string{"a"}, EPCoverDegenerateWorld},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidateEPFanoutCoverage(tc.worldSize, tc.followers)
			if tc.wantReason == "" {
				if err != nil {
					t.Fatalf("ValidateEPFanoutCoverage(%d, %v) = %v, want nil (well-formed)", tc.worldSize, tc.followers, err)
				}
				return
			}
			if err == nil {
				t.Fatalf("ValidateEPFanoutCoverage(%d, %v) = nil, want refusal %q", tc.worldSize, tc.followers, tc.wantReason)
			}
			var topoErr *EPFanoutTopologyError
			if !errors.As(err, &topoErr) {
				t.Fatalf("ValidateEPFanoutCoverage(%d, %v) = %T, want *EPFanoutTopologyError", tc.worldSize, tc.followers, err)
			}
			if topoErr.Reason != tc.wantReason {
				t.Fatalf("ValidateEPFanoutCoverage(%d, %v) reason = %q, want %q", tc.worldSize, tc.followers, topoErr.Reason, tc.wantReason)
			}
			if topoErr.WorldSize != tc.worldSize {
				t.Errorf("WorldSize = %d, want %d", topoErr.WorldSize, tc.worldSize)
			}
			if topoErr.Error() == "" {
				t.Errorf("typed error has an empty message")
			}
		})
	}
}

func TestValidateEPFanoutCoverageWantGot(t *testing.T) {
	err := ValidateEPFanoutCoverage(4, []string{"a", "b"})
	var topoErr *EPFanoutTopologyError
	if !errors.As(err, &topoErr) {
		t.Fatalf("got %v, want *EPFanoutTopologyError", err)
	}
	if topoErr.Want != 3 {
		t.Errorf("Want = %d, want 3 (world-1)", topoErr.Want)
	}
	if topoErr.Got != 2 {
		t.Errorf("Got = %d, want 2 (len followers)", topoErr.Got)
	}
}
