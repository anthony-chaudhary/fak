package perfledger

import (
	"fmt"
	"sync"
	"time"
)

// QueueWaitSnapshot holds an atomic point-in-time view of queue-wait metrics.
type QueueWaitSnapshot struct {
	QueueWaitedTotal        uint64
	QueueWaitSecondsTotal   float64
	QueueWaitLongestSeconds float64
	QueueGaveUpTotal        uint64
}

// QueueWaitMetrics records queue wait counts, cumulative wait duration,
// longest single wait duration, and gave-up abandonment counts.
type QueueWaitMetrics struct {
	mu                      sync.Mutex
	queueWaitedTotal        uint64
	queueWaitSecondsTotal   float64
	queueWaitLongestSeconds float64
	queueGaveUpTotal        uint64
}

// NewQueueWaitMetrics creates a zeroed QueueWaitMetrics collector.
func NewQueueWaitMetrics() *QueueWaitMetrics {
	return &QueueWaitMetrics{}
}

// RecordWait records a single queued request's wait duration and whether it gave up.
func (m *QueueWaitMetrics) RecordWait(d time.Duration, gaveUp bool) {
	if d < 0 {
		d = 0
	}
	secs := d.Seconds()

	m.mu.Lock()
	defer m.mu.Unlock()

	m.queueWaitedTotal++
	m.queueWaitSecondsTotal += secs
	if secs > m.queueWaitLongestSeconds {
		m.queueWaitLongestSeconds = secs
	}
	if gaveUp {
		m.queueGaveUpTotal++
	}
}

// Snapshot returns a consistent copy of the recorded queue-wait metrics.
func (m *QueueWaitMetrics) Snapshot() QueueWaitSnapshot {
	m.mu.Lock()
	defer m.mu.Unlock()

	return QueueWaitSnapshot{
		QueueWaitedTotal:        m.queueWaitedTotal,
		QueueWaitSecondsTotal:   m.queueWaitSecondsTotal,
		QueueWaitLongestSeconds: m.queueWaitLongestSeconds,
		QueueGaveUpTotal:        m.queueGaveUpTotal,
	}
}

// FormatPrometheus renders the four queue-wait metrics in Prometheus exposition format.
func (m *QueueWaitMetrics) FormatPrometheus() string {
	s := m.Snapshot()
	return fmt.Sprintf(
		"queue_waited_total %d\nqueue_wait_seconds_total %.6f\nqueue_wait_longest_seconds %.6f\nqueue_gaveup_total %d\n",
		s.QueueWaitedTotal,
		s.QueueWaitSecondsTotal,
		s.QueueWaitLongestSeconds,
		s.QueueGaveUpTotal,
	)
}
