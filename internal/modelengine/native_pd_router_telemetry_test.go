package modelengine

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestDefaultPDPeerLaneFetcherRejectsInvalidTelemetryAndRanksUnknownAfterBusy(t *testing.T) {
	validBusyBody := "fak_native_pd_active_lanes{role=\"decode\",worker=\"0\"} 3\n"
	validZeroBody := "fak_native_pd_active_lanes{role=\"decode\",worker=\"0\"} 0\n"
	oversizedBody := validZeroBody + strings.Repeat("# padding\n", (1<<20)/10+16)
	overflowBody := fmt.Sprintf("fak_native_pd_active_lanes{role=\"decode\",worker=\"0\"} %d\nfak_native_pd_active_lanes{role=\"decode\",worker=\"1\"} 1\n", math.MaxInt)

	invalidCases := []struct {
		name string
		body string
	}{
		{name: "empty", body: ""},
		{name: "foreign", body: "go_goroutines 12\n"},
		{name: "prefill_only", body: "fak_native_pd_active_lanes{role=\"prefill\",worker=\"0\"} 0\n"},
		{name: "missing_brace", body: "fak_native_pd_active_lanes{role=\"decode\" 0\n"},
		{name: "bad_value", body: "fak_native_pd_active_lanes{role=\"decode\"} NaN\n"},
		{name: "negative_value", body: "fak_native_pd_active_lanes{role=\"decode\"} -1\n"},
		{name: "overflow", body: overflowBody},
		{name: "oversized", body: oversizedBody},
	}

	busySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(validBusyBody))
	}))
	defer busySrv.Close()
	busyAddr := strings.TrimPrefix(busySrv.URL, "http://")

	fetcher := DefaultPDPeerLaneFetcher(2 * time.Second)
	for _, tc := range invalidCases {
		t.Run(tc.name, func(t *testing.T) {
			badSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer badSrv.Close()
			badAddr := strings.TrimPrefix(badSrv.URL, "http://")

			if _, err := fetcher(context.Background(), badAddr); err == nil {
				t.Fatalf("expected error for %s exposition, got nil", tc.name)
			}

			router := NewPDPeerRouter(nil, []PDDecodePeer{
				{WireAddr: "127.0.0.1:1", ControlAddr: badAddr},
				{WireAddr: "127.0.0.1:2", ControlAddr: busyAddr},
			}, nil)
			counts := router.scrapeLaneCounts(context.Background())
			if counts[0] != -1 || counts[1] != 3 {
				t.Fatalf("counts = %v, want [-1 3]", counts)
			}
			order := selectPeerOrder(counts)
			if len(order) != 2 || order[0] != 1 || order[1] != 0 {
				t.Fatalf("order = %v, want [1 0]", order)
			}
		})
	}

	t.Run("valid_zero_ranks_ahead_of_busy", func(t *testing.T) {
		zeroSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(validZeroBody))
		}))
		defer zeroSrv.Close()
		zeroAddr := strings.TrimPrefix(zeroSrv.URL, "http://")

		router := NewPDPeerRouter(nil, []PDDecodePeer{
			{WireAddr: "127.0.0.1:1", ControlAddr: busyAddr},
			{WireAddr: "127.0.0.1:2", ControlAddr: zeroAddr},
		}, nil)
		counts := router.scrapeLaneCounts(context.Background())
		if counts[0] != 3 || counts[1] != 0 {
			t.Fatalf("counts = %v, want [3 0]", counts)
		}
		order := selectPeerOrder(counts)
		if order[0] != 1 || order[1] != 0 {
			t.Fatalf("order = %v, want [1 0]", order)
		}
	})

	t.Run("all_unknown_retains_deterministic_fallback", func(t *testing.T) {
		emptySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
		}))
		defer emptySrv.Close()
		emptyAddr := strings.TrimPrefix(emptySrv.URL, "http://")

		router := NewPDPeerRouter(nil, []PDDecodePeer{
			{WireAddr: "127.0.0.1:1", ControlAddr: emptyAddr},
			{WireAddr: "127.0.0.1:2", ControlAddr: emptyAddr},
		}, nil)
		counts := router.scrapeLaneCounts(context.Background())
		if counts[0] != -1 || counts[1] != -1 {
			t.Fatalf("counts = %v, want [-1 -1]", counts)
		}
		order := selectPeerOrder(counts)
		if order[0] != 0 || order[1] != 1 {
			t.Fatalf("order = %v, want [0 1]", order)
		}
	})

	t.Run("public_parse_active_lanes_preserved", func(t *testing.T) {
		if got := ParseActiveLanes(""); got != 0 {
			t.Fatalf("ParseActiveLanes(\"\") = %d, want 0", got)
		}
		if got := ParseActiveLanes("fak_native_pd_active_lanes{role=\"decode\" bad\n"); got != 0 {
			t.Fatalf("ParseActiveLanes(malformed) = %d, want 0", got)
		}
	})
}
