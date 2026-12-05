package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/bgloop"
	"github.com/anthony-chaudhary/fak/internal/marketing"
	"github.com/anthony-chaudhary/fak/internal/scoreboard"
)

const defaultHeartbeatInterval = 30 * time.Second

func newBgloopSupervisor(s *Server) *bgloop.Supervisor {
	sup := bgloop.New()
	if iv := heartbeatInterval(); iv > 0 {
		_ = sup.Register(bgloop.Loop{
			Name:     "heartbeat",
			Interval: iv,
			Tick:     func(context.Context) error { return nil },
		})
	}
	if iv := marketingLoopInterval(); iv > 0 {
		_ = sup.Register(bgloop.Loop{
			Name:     "marketing",
			Interval: iv,
			Tick:     s.marketingTick,
		})
	}
	_ = sup.Register(bgloop.Loop{
		Name:     "fleet-health",
		Interval: 0,
		Tick:     s.runFleetHealthLoop,
	})
	if len(s.upstreamWindowTargets()) > 0 {
		s.upstreamWindows = newUpstreamWindowCache()
		_ = sup.Register(bgloop.Loop{
			Name:     "upstream-context-window",
			Interval: upstreamWindowLoopInterval,
			Tick:     s.upstreamWindowTick,
		})
	}
	return sup
}

func marketingLoopInterval() time.Duration {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("FAK_MARKETING_LOOP"))) {
	case "1", "true", "on", "yes":
	default:
		return 0
	}
	iv := time.Hour
	if v := strings.TrimSpace(os.Getenv("FAK_MARKETING_LOOP_S")); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			if n <= 0 {
				return 0
			}
			iv = time.Duration(n) * time.Second
		}
	}
	return iv
}

func (s *Server) marketingTick(ctx context.Context) error {
	ch := marketing.ResolveChannel()
	if ch == "" {
		return nil // inert until configured — not a failure
	}
	client, err := scoreboard.NewClient(marketing.ResolveToken())
	if err != nil {
		return nil // no token yet — inert, not a failure (a real token error surfaces on post)
	}
	opts := marketing.Opts{
		Root:   ".",
		Source: "serve",
		Poster: marketingLoopPoster{client: client, channel: ch},
	}
	res, err := opts.Tick(ctx, time.Now())
	if err != nil {
		return err // a real post/transport error -> the supervisor records it + backs off
	}
	if res.Status == "posted" {
		s.logf("fak marketing: posted %d witnessed ship(s) to #marketing ts=%s", res.NewShips, res.PostedTS)
	}
	return nil
}

type marketingLoopPoster struct {
	client  *scoreboard.Client
	channel string
}

func (p marketingLoopPoster) PostArtifact(ctx context.Context, a marketing.Artifact) (string, error) {
	return p.client.PostWithUpdate(ctx, p.channel, scoreboard.Update{Title: a.DedupeKey}, a.Text(), a.Blocks())
}

func heartbeatInterval() time.Duration {
	if v := strings.TrimSpace(os.Getenv("FAK_BGLOOP_HEARTBEAT_S")); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			if n <= 0 {
				return 0
			}
			return time.Duration(n) * time.Second
		}
	}
	return defaultHeartbeatInterval
}

func (s *Server) startLoops(ctx context.Context) {
	if s.loops == nil {
		return
	}
	s.loops.Start(ctx)
}

func (s *Server) stopLoops() {
	if s.loops == nil {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := s.loops.Shutdown(ctx); err != nil {
		s.logf("fak bgloop: %v", err)
	}
}

type BgloopsResponse struct {
	Schema string          `json:"schema"`
	Loops  []bgloop.Status `json:"loops"`
}

func (s *Server) handleFakLoops(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	loops := []bgloop.Status{}
	if s.loops != nil {
		loops = s.loops.Snapshot()
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(BgloopsResponse{Schema: "fak.bgloops.v1", Loops: loops})
}

func (s *Server) writeBgloopMetrics(b *strings.Builder) {
	if s.loops == nil {
		return
	}
	snap := s.loops.Snapshot()
	writeHelpType(b, "fak_bgloop_registered", "In-kernel background loops registered with the supervisor.", "gauge")
	fmt.Fprintf(b, "fak_bgloop_registered %d\n", len(snap))
	if len(snap) == 0 {
		return
	}
	writeHelpType(b, "fak_bgloop_ticks_total", "Background-loop ticks that completed cleanly, by loop.", "counter")
	for _, st := range snap {
		fmt.Fprintf(b, "fak_bgloop_ticks_total{loop=\"%s\"} %d\n", promQuote(st.Name), st.Ticks)
	}
	writeHelpType(b, "fak_bgloop_errors_total", "Background-loop ticks that returned an error, by loop.", "counter")
	for _, st := range snap {
		fmt.Fprintf(b, "fak_bgloop_errors_total{loop=\"%s\"} %d\n", promQuote(st.Name), st.Errors)
	}
	writeHelpType(b, "fak_bgloop_panics_total", "Background-loop ticks that panicked and were recovered, by loop.", "counter")
	for _, st := range snap {
		fmt.Fprintf(b, "fak_bgloop_panics_total{loop=\"%s\"} %d\n", promQuote(st.Name), st.Panics)
	}
	writeHelpType(b, "fak_bgloop_restarts_total", "Background-loop backoff restarts (errors + panics), by loop.", "counter")
	for _, st := range snap {
		fmt.Fprintf(b, "fak_bgloop_restarts_total{loop=\"%s\"} %d\n", promQuote(st.Name), st.Restarts)
	}
	writeHelpType(b, "fak_bgloop_pauses_total", "Background-loop fires the admit gate refused, by loop.", "counter")
	for _, st := range snap {
		fmt.Fprintf(b, "fak_bgloop_pauses_total{loop=\"%s\"} %d\n", promQuote(st.Name), st.Pauses)
	}
	writeHelpType(b, "fak_bgloop_last_tick_timestamp_seconds", "Unix time of each background loop's last completed tick (0 if none yet).", "gauge")
	for _, st := range snap {
		var ts int64
		if !st.LastTickAt.IsZero() {
			ts = st.LastTickAt.Unix()
		}
		fmt.Fprintf(b, "fak_bgloop_last_tick_timestamp_seconds{loop=\"%s\"} %d\n", promQuote(st.Name), ts)
	}
	writeHelpType(b, "fak_bgloop_up", "Background-loop liveness: 1 when not stopped, 0 when stopped.", "gauge")
	for _, st := range snap {
		up := 1
		if st.State == bgloop.StateStopped {
			up = 0
		}
		fmt.Fprintf(b, "fak_bgloop_up{loop=\"%s\",state=\"%s\"} %d\n", promQuote(st.Name), promQuote(string(st.State)), up)
	}
}
