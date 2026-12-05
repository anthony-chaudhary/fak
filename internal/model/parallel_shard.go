package model

import (
	"os"
	"strconv"
	"strings"
)

func parShardCount(participants int) int {
	if participants < 1 {
		return 1
	}
	shards := 1
	if v := strings.TrimSpace(os.Getenv("FAK_PAR_SHARDS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			shards = n
		}
	}
	if shards > participants {
		shards = participants
	}
	if shards < 1 {
		shards = 1
	}
	return shards
}
