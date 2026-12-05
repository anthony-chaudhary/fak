package gateway

import (
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type firstDeltaClock struct {
	atNS atomic.Int64
}

func (c *firstDeltaClock) wrap(sink agent.StreamSink) agent.StreamSink {
	return func(delta string) error {
		if delta != "" && c.atNS.Load() == 0 {
			c.atNS.CompareAndSwap(0, time.Now().UnixNano())
		}
		return sink(delta)
	}
}

func (c *firstDeltaClock) ttft(began time.Time) time.Duration {
	if c == nil {
		return 0
	}
	at := c.atNS.Load()
	if at == 0 {
		return 0
	}
	if d := time.Unix(0, at).Sub(began); d > 0 {
		return d
	}
	return 0
}
