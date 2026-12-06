package engine

import (
	"os"
	"strconv"
	"strings"
)

const (
	envBatcherWaitingServedRatio        = "FAK_BATCHER_WAITING_SERVED_RATIO"
	envBatcherMaxWaitingDecodeSteps     = "FAK_BATCHER_MAX_WAITING_DECODE_STEPS"
	defaultBatcherWaitingServedRatio    = 1.0
	defaultBatcherMaxWaitingDecodeSteps = 8
)

func batcherStarvationOptOut(raw string) bool {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "0", "false", "no", "off":
		return true
	default:
		return false
	}
}

func applyBatcherStarvationEnv(c *ContinuousBatcherConfig) {
	if c == nil {
		return
	}
	c.WaitingServedRatio = defaultBatcherWaitingServedRatio
	c.MaxWaitingDecodeSteps = defaultBatcherMaxWaitingDecodeSteps

	if raw := strings.TrimSpace(os.Getenv(envBatcherWaitingServedRatio)); raw != "" {
		if batcherStarvationOptOut(raw) {
			c.WaitingServedRatio = 0
		} else if r, err := strconv.ParseFloat(raw, 64); err == nil {
			if r <= 0 {
				c.WaitingServedRatio = 0
			} else if r <= 1e6 {
				c.WaitingServedRatio = r
			}
		}
	}
	if raw := strings.TrimSpace(os.Getenv(envBatcherMaxWaitingDecodeSteps)); raw != "" {
		if batcherStarvationOptOut(raw) {
			c.MaxWaitingDecodeSteps = 0
		} else if n, err := strconv.Atoi(raw); err == nil {
			if n <= 0 {
				c.MaxWaitingDecodeSteps = 0
			} else {
				c.MaxWaitingDecodeSteps = n
			}
		}
	}
}
