package model

import (
	"os"
	"sync/atomic"
	"testing"
)

func TestParForShardCoverageExactlyOnce(t *testing.T) {
	if numWorkers <= 1 {
		t.Skip("pool disabled (numWorkers<=1); sharding is a no-op")
	}
	for _, shards := range []string{"1", "2", "3", "5", "7", "8", "64"} {
		t.Run("shards="+shards, func(t *testing.T) {
			t.Setenv("FAK_PAR_SHARDS", shards)
			for _, n := range []int{1, 2, 7, 63, 64, 65, 1000, 4096} {
				counts := make([]int32, n)
				parFor(n, numWorkers, func(lo, hi int) {
					for i := lo; i < hi; i++ {
						atomic.AddInt32(&counts[i], 1)
					}
				})
				for i, c := range counts {
					if c != 1 {
						t.Fatalf("shards=%s n=%d: index %d ran %d times, want exactly 1", shards, n, i, c)
					}
				}
			}
		})
	}
}

func TestParShardCountResolution(t *testing.T) {
	orig, had := os.LookupEnv("FAK_PAR_SHARDS")
	defer func() {
		if had {
			os.Setenv("FAK_PAR_SHARDS", orig)
		} else {
			os.Unsetenv("FAK_PAR_SHARDS")
		}
	}()

	os.Setenv("FAK_PAR_SHARDS", "8")
	if got := parShardCount(64); got != 8 {
		t.Fatalf("pinned shards = %d, want 8", got)
	}
	if got := parShardCount(4); got != 4 {
		t.Fatalf("shards with 4 participants = %d, want clamp to 4", got)
	}
	os.Setenv("FAK_PAR_SHARDS", "1")
	if got := parShardCount(64); got != 1 {
		t.Fatalf("shards=1 must reproduce the single-cursor path, got %d", got)
	}
	if got := parShardCount(1); got != 1 {
		t.Fatalf("single participant shards = %d, want 1", got)
	}
}
