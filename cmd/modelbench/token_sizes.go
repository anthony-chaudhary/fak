package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

func parseTokenSize(s string) (int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, fmt.Errorf("empty token size")
	}
	lower := strings.ToLower(s)
	if strings.HasSuffix(lower, "k") {
		numStr := strings.TrimSuffix(lower, "k")
		f, err := strconv.ParseFloat(numStr, 64)
		if err != nil {
			return 0, fmt.Errorf("invalid token size %q: %w", s, err)
		}
		if f <= 0 {
			return 0, fmt.Errorf("token size must be positive")
		}
		return int(math.Round(f * 1024)), nil
	}
	val, err := strconv.Atoi(s)
	if err != nil || val <= 0 {
		return 0, fmt.Errorf("invalid positive integer %q", s)
	}
	return val, nil
}

func parsePositiveInts(csv string) ([]int, error) {
	var out []int
	for _, part := range strings.Split(csv, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		n, err := parseTokenSize(part)
		if err != nil || n <= 0 {
			return nil, fmt.Errorf("invalid positive integer %q", part)
		}
		out = append(out, n)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("at least one size is required")
	}
	return out, nil
}
