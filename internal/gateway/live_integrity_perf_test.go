package gateway

import (
	"fmt"
	"sort"
	"sync"
	"testing"
	"time"
)

// fak-test:runtime fast est=2s
func BenchmarkLiveIntegrityOffVsAdvisory16Streams(b *testing.B) {
	const streams = 16
	for _, mode := range []LiveIntegrityMode{LiveIntegrityOff, LiveIntegrityAdvisory} {
		b.Run(string(mode), func(b *testing.B) {
			tap := NewLiveIntegrityTap(mode, nil)
			defer tap.Close()

			sessions := make([]string, streams)
			for i := range sessions {
				sessions[i] = fmt.Sprintf("bench-stream-%02d", i)
			}

			b.ReportAllocs()
			b.ResetTimer()
			var wg sync.WaitGroup
			perWorker := b.N / streams
			if perWorker < 1 {
				perWorker = 1
			}
			for s := 0; s < streams; s++ {
				sid := sessions[s]
				wg.Add(1)
				go func() {
					defer wg.Done()
					for i := 0; i < perWorker; i++ {
						tap.Observe(LiveIntegrityObservation{
							SessionID:     sid,
							Wire:          "openai_chat_completions",
							FinishReason:  "stop",
							ToolCalls:     []string{"read_file"},
							AssistantText: "Checked file contents and verified assertions.",
						})
					}
				}()
			}
			wg.Wait()
			b.StopTimer()
		})
	}
}

func measureLiveIntegrity16StreamLatencies(mode LiveIntegrityMode, perStream int) []time.Duration {
	const streams = 16
	tap := NewLiveIntegrityTap(mode, nil)
	defer tap.Close()

	latencies := make([]time.Duration, streams*perStream)
	var wg sync.WaitGroup
	for s := 0; s < streams; s++ {
		s := s
		sid := fmt.Sprintf("p99-stream-%02d", s)
		wg.Add(1)
		go func() {
			defer wg.Done()
			base := s * perStream
			for i := 0; i < perStream; i++ {
				start := time.Now()
				tap.Observe(LiveIntegrityObservation{
					SessionID:     sid,
					Wire:          "openai_chat_completions",
					FinishReason:  "stop",
					ToolCalls:     []string{"read_file"},
					AssistantText: "Checked file contents and verified assertions.",
				})
				latencies[base+i] = time.Since(start)
			}
		}()
	}
	wg.Wait()
	return latencies
}

func percentileDuration(samples []time.Duration, pct int) time.Duration {
	if len(samples) == 0 {
		return 0
	}
	cp := append([]time.Duration(nil), samples...)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	idx := (len(cp)*pct + 99) / 100
	if idx >= len(cp) {
		idx = len(cp) - 1
	}
	return cp[idx]
}

// fak-test:runtime fast est=2s
func TestLiveIntegrity16StreamP99OverheadAndBoundedMemory(t *testing.T) {
	const perStream = 500
	offP99 := percentileDuration(measureLiveIntegrity16StreamLatencies(LiveIntegrityOff, perStream), 99)
	advP99 := percentileDuration(measureLiveIntegrity16StreamLatencies(LiveIntegrityAdvisory, perStream), 99)

	overhead := advP99 - offP99
	if overhead < 0 {
		overhead = 0
	}
	const maxP99Overhead = 200 * time.Microsecond
	if overhead >= maxP99Overhead {
		t.Fatalf("16-stream p99 overhead=%v (off=%v, advisory=%v), want < %v", overhead, offP99, advP99, maxP99Overhead)
	}
	t.Logf("16-stream p99: off=%v advisory=%v overhead=%v (< %v)", offP99, advP99, overhead, maxP99Overhead)

	// Verify bounded session-ring memory (MaxSessions=512, WindowTurns=32)
	// directly through process() so every observation is accounted for without drops.
	tap := NewLiveIntegrityTap(LiveIntegrityAdvisory, nil)
	defer tap.Close()

	totalSessions := LiveIntegrityMaxSessions + 128
	totalTurnsPerSession := LiveIntegrityWindowTurns + 16
	baseTime := time.Now()
	for s := 0; s < totalSessions; s++ {
		sid := fmt.Sprintf("mem-session-%04d", s)
		for turn := 0; turn < totalTurnsPerSession; turn++ {
			tap.process(LiveIntegrityObservation{
				SessionID:     sid,
				Wire:          "openai_chat_completions",
				FinishReason:  "stop",
				ToolCalls:     []string{"read_file"},
				AssistantText: "ok",
				Timestamp:     baseTime.Add(time.Duration(s*totalTurnsPerSession+turn) * time.Millisecond),
			})
		}
	}

	sessions, maxTurns := tap.sessionStats()
	if sessions > LiveIntegrityMaxSessions {
		t.Fatalf("sessions=%d exceeds LiveIntegrityMaxSessions=%d", sessions, LiveIntegrityMaxSessions)
	}
	if maxTurns > LiveIntegrityWindowTurns {
		t.Fatalf("maxTurns=%d exceeds LiveIntegrityWindowTurns=%d", maxTurns, LiveIntegrityWindowTurns)
	}
	t.Logf("bounded memory verified: sessions=%d (max %d), maxTurns=%d (max %d)", sessions, LiveIntegrityMaxSessions, maxTurns, LiveIntegrityWindowTurns)
}
