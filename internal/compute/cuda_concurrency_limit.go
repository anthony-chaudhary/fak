package compute

import (
	"os"
	"strconv"
	"strings"
)

// cudaStreamConcurrencyLimit returns the configured concurrent CUDA stream limit from
// FAK_CUDA_SESSIONS (default 1; values <= 1 resolve to 1).
func cudaStreamConcurrencyLimit() int {
	return parseCUDAStreamConcurrencyLimit(os.Getenv("FAK_CUDA_SESSIONS"))
}

func parseCUDAStreamConcurrencyLimit(raw string) int {
	s := strings.TrimSpace(raw)
	if s == "" {
		return 1
	}
	n, err := strconv.Atoi(s)
	if err != nil || n <= 1 {
		return 1
	}
	return n
}
