package gateway

import (
	"os"
	"strconv"
	"time"
)

func serveWriteTimeoutDefault(kind string) time.Duration {
	if kind == "inkernel" {
		return 0 // a local model turn can legitimately run for minutes — no whole-handler deadline
	}
	return 90 * time.Second
}

func durEnv(name string, def time.Duration) time.Duration {
	v := os.Getenv(name)
	if v == "" {
		return def
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 0 {
		return def
	}
	return time.Duration(n) * time.Second
}
