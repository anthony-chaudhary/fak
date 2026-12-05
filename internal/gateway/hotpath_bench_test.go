package gateway

import (
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"
)

func benchObserveMetricsServer() *gatewayMetrics {
	m := newGatewayMetrics(time.Now())
	m.observeHTTP("/v1/chat/completions", http.MethodPost, http.StatusOK, time.Millisecond)
	return m
}

func BenchmarkMetricsObserveHTTP(b *testing.B) {
	m := benchObserveMetricsServer()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		m.observeHTTP("/v1/chat/completions", http.MethodPost, http.StatusOK, time.Millisecond)
	}
}

func TestMetricsObserveAllocFloor(t *testing.T) {
	m := benchObserveMetricsServer()
	const budget = 1.0 // bucket scan touches no heap; allow a rare runtime spike
	allocs := testing.AllocsPerRun(500, func() {
		m.observeHTTP("/v1/chat/completions", http.MethodPost, http.StatusOK, time.Millisecond)
	})
	if allocs > budget {
		t.Fatalf("observeHTTP steady-state must not allocate: got %v allocs/op (budget %v)", allocs, budget)
	}
}

type flushRecorder struct {
	*httptest.ResponseRecorder
	flushes int
}

func (f *flushRecorder) Flush() { f.flushes++ }

func BenchmarkSSEChunkFlush(b *testing.B) {
	for _, segs := range []int{64, 512, 4096} {
		b.Run("segs="+strconv.Itoa(segs), func(b *testing.B) {
			payload := strings.Repeat("token ", 16)
			w := &flushRecorder{ResponseRecorder: httptest.NewRecorder()}
			b.SetBytes(int64(len(payload)))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				w.Body.Reset()
				for j := 0; j < segs; j++ {
					if err := writeSSEData(w, map[string]string{"content": payload}); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}

func TestSSEChunkFlushFlushes(t *testing.T) {
	w := &flushRecorder{ResponseRecorder: httptest.NewRecorder()}
	for i := 0; i < 10; i++ {
		if err := writeSSEData(w, map[string]string{"content": "x"}); err != nil {
			t.Fatal(err)
		}
	}
	if w.flushes != 10 {
		t.Fatalf("expected 10 flushes (one per chunk), got %d", w.flushes)
	}
}

func TestSSEChunkFlushPerChunkAllocsFlat(t *testing.T) {
	const measuredChunks = 204800
	perChunk := func(segs int) float64 {
		w := &flushRecorder{ResponseRecorder: httptest.NewRecorder()}
		w.Body = nil
		allocs := testing.AllocsPerRun(measuredChunks/segs, func() {
			for j := 0; j < segs; j++ {
				if err := writeSSEData(w, map[string]string{"content": "token token "}); err != nil {
					t.Fatal(err)
				}
			}
		})
		return allocs / float64(segs)
	}
	short := perChunk(64)
	long := perChunk(4096)
	const perChunkSlack = 0.5
	if long > short+perChunkSlack {
		t.Fatalf("per-chunk allocs grew with completion length: short=%.3f long=%.3f", short, long)
	}
	t.Logf("per-chunk allocs: short=%.3f long=%.3f", short, long)
}
