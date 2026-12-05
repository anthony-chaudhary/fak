package model

import (
	"fmt"
	"strings"
)

type EPFanoutCoverReason string

const (
	EPCoverDegenerateWorld EPFanoutCoverReason = "degenerate-world"
	EPCoverEmptyAddress    EPFanoutCoverReason = "empty-address"
	EPCoverDuplicateRank   EPFanoutCoverReason = "duplicate-rank"
	EPCoverMiscount        EPFanoutCoverReason = "miscount"
)

type EPFanoutTopologyError struct {
	Reason    EPFanoutCoverReason
	WorldSize int    // the EP world size N (--expert-parallel N)
	Want      int    // follower ranks that must be covered (N-1)
	Got       int    // follower addresses supplied
	Detail    string // human context (the offending address / positions)
}

func (e *EPFanoutTopologyError) Error() string {
	msg := fmt.Sprintf("model: EP fanout set does not cover the follower ranks (%s): world=%d want %d follower(s), got %d",
		e.Reason, e.WorldSize, e.Want, e.Got)
	if e.Detail != "" {
		msg += " — " + e.Detail
	}
	return msg
}

func ValidateEPFanoutCoverage(worldSize int, followerAddrs []string) error {
	want := worldSize - 1
	got := len(followerAddrs)
	if worldSize < 2 {
		return &EPFanoutTopologyError{
			Reason: EPCoverDegenerateWorld, WorldSize: worldSize, Want: want, Got: got,
			Detail: fmt.Sprintf("world size %d has no follower ranks to fan out to", worldSize),
		}
	}
	seen := make(map[string]int, got)
	for i, addr := range followerAddrs {
		trimmed := strings.TrimSpace(addr)
		if trimmed == "" {
			return &EPFanoutTopologyError{
				Reason: EPCoverEmptyAddress, WorldSize: worldSize, Want: want, Got: got,
				Detail: fmt.Sprintf("follower %d has a blank endpoint (rank with no binding)", i),
			}
		}
		if j, dup := seen[trimmed]; dup {
			return &EPFanoutTopologyError{
				Reason: EPCoverDuplicateRank, WorldSize: worldSize, Want: want, Got: got,
				Detail: fmt.Sprintf("endpoint %q addressed twice (followers %d and %d)", trimmed, j, i),
			}
		}
		seen[trimmed] = i
	}
	if got != want {
		return &EPFanoutTopologyError{
			Reason: EPCoverMiscount, WorldSize: worldSize, Want: want, Got: got,
			Detail: fmt.Sprintf("a world of %d needs exactly %d distinct follower endpoint(s)", worldSize, want),
		}
	}
	return nil
}
