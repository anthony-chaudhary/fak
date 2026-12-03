package perfledger

import (
	"math"
	"strings"
	"testing"
	"time"
)

func TestQueueWaitMetrics(t *testing.T) {
	m := NewQueueWaitMetrics()
	m.RecordWait(250*time.Millisecond, false)
	m.RecordWait(1500*time.Millisecond, true)
	m.RecordWait(500*time.Millisecond, false)
	m.RecordWait(-10*time.Millisecond, true)

	s := m.Snapshot()
	if s.QueueWaitedTotal != 4 {
		t.Fatalf("QueueWaitedTotal = %d, want 4", s.QueueWaitedTotal)
	}
	if s.QueueGaveUpTotal != 2 {
		t.Fatalf("QueueGaveUpTotal = %d, want 2", s.QueueGaveUpTotal)
	}
	if math.Abs(s.QueueWaitSecondsTotal-2.25) > 1e-6 {
		t.Fatalf("QueueWaitSecondsTotal = %f, want 2.25", s.QueueWaitSecondsTotal)
	}
	if math.Abs(s.QueueWaitLongestSeconds-1.5) > 1e-6 {
		t.Fatalf("QueueWaitLongestSeconds = %f, want 1.5", s.QueueWaitLongestSeconds)
	}

	prom := m.FormatPrometheus()
	for _, metric := range []string{
		"queue_waited_total 4",
		"queue_wait_seconds_total 2.250000",
		"queue_wait_longest_seconds 1.500000",
		"queue_gaveup_total 2",
	} {
		if !strings.Contains(prom, metric) {
			t.Errorf("FormatPrometheus() missing %q in:\n%s", metric, prom)
		}
	}
}
