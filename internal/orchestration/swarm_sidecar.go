package orchestration

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	SwarmSidecarSchema          = "fak.ultracode.swarm.sidecar.v1"
	maxSwarmSidecarWaitDuration = 5 * time.Second
)

type SwarmSidecarOptions struct {
	Dir             string
	TailLimit       int
	PollInterval    time.Duration
	PollWaitDefault time.Duration
}

type SwarmSidecarStateResponse struct {
	Schema    string              `json:"schema"`
	ETag      string              `json:"etag"`
	Status    SwarmStatus         `json:"status"`
	Analytics SwarmAnalytics      `json:"analytics"`
	Stall     SwarmStallVerdict   `json:"stall"`
	Tail      SwarmTailProjection `json:"tail"`
	Overview  *SwarmOverview      `json:"overview,omitempty"`
}

type SwarmBoardDeltaResponse struct {
	Schema   string      `json:"schema"`
	SwarmID  string      `json:"swarm_id"`
	Head     uint64      `json:"head"`
	SinceSeq uint64      `json:"since_seq"`
	Reset    bool        `json:"reset"`
	ETag     string      `json:"etag"`
	Posts    []SwarmPost `json:"posts"`
}

type swarmSidecarHandler struct {
	opts        SwarmSidecarOptions
	mu          sync.Mutex
	transcripts map[string]*SwarmTranscriptTailer
}

func NewSwarmSidecarHandler(opts SwarmSidecarOptions) http.Handler {
	if opts.TailLimit <= 0 {
		opts.TailLimit = 50
	}
	if opts.PollInterval <= 0 {
		opts.PollInterval = 25 * time.Millisecond
	}
	h := &swarmSidecarHandler{
		opts:        opts,
		transcripts: make(map[string]*SwarmTranscriptTailer),
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", h.handleHealth)
	mux.HandleFunc("/api/swarm/state", h.handleState)
	mux.HandleFunc("/api/swarm/board", h.handleBoard)
	mux.HandleFunc("/", h.handleRoot)
	return mux
}

func (h *swarmSidecarHandler) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	writeJSONResponse(w, http.StatusOK, map[string]any{
		"ok":     true,
		"schema": SwarmSidecarSchema,
	})
}

func loadSwarmStateRetry(dir string) (*SwarmState, error) {
	var lastErr error
	for attempt := 0; attempt < 6; attempt++ {
		st, err := LoadSwarmState(dir)
		if err == nil || errors.Is(err, os.ErrNotExist) {
			return st, err
		}
		lastErr = err
		time.Sleep(10 * time.Millisecond)
	}
	return nil, lastErr
}

func (h *swarmSidecarHandler) loadSnapshot(now time.Time) (*SwarmState, map[string]*SwarmTranscriptSummary, *SwarmOverview, []byte, error) {
	state, err := loadSwarmStateRetry(h.opts.Dir)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	summaries := h.refreshTranscripts(state)
	var overview *SwarmOverview
	var viewRaw []byte
	viewPath := filepath.Join(h.opts.Dir, "view.json")
	if raw, err := os.ReadFile(viewPath); err == nil {
		viewRaw = raw
		var ov SwarmOverview
		if json.Unmarshal(raw, &ov) == nil {
			san := SanitizeSwarmOverview(ov, state)
			overview = &san
		}
	}
	return state, summaries, overview, viewRaw, nil
}

func (h *swarmSidecarHandler) refreshTranscripts(state *SwarmState) map[string]*SwarmTranscriptSummary {
	h.mu.Lock()
	defer h.mu.Unlock()
	out := make(map[string]*SwarmTranscriptSummary)
	for _, m := range state.Members {
		p := strings.TrimSpace(m.TranscriptPath)
		if p == "" {
			continue
		}
		tailer, ok := h.transcripts[m.Name]
		if !ok || tailer.tailer.Path != p {
			tailer = NewSwarmTranscriptTailer(p)
			h.transcripts[m.Name] = tailer
		}
		if sum, _, err := tailer.Refresh(); err == nil {
			cp := sum
			out[m.Name] = &cp
		}
	}
	return out
}

func computeStateETag(state *SwarmState, summaries map[string]*SwarmTranscriptSummary, viewRaw []byte) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s|%d|%s|%d", state.ID, state.NextSeq, state.UpdatedAt.UTC().Format(time.RFC3339Nano), len(state.Members))
	for _, m := range state.Members {
		fmt.Fprintf(h, "|%s:%s:%s:%d:%d", m.Name, m.State, m.Model, m.LastReadSeq, m.UpdatedAt.UnixNano())
		if tr := summaries[m.Name]; tr != nil {
			fmt.Fprintf(h, ":%d:%v:%s", tr.Steps, tr.Idle, tr.Activity)
		}
	}
	if len(viewRaw) > 0 {
		vh := sha256.Sum256(viewRaw)
		h.Write(vh[:])
	}
	return fmt.Sprintf(`W/"%s"`, hex.EncodeToString(h.Sum(nil)[:12]))
}

func computeBoardDeltaETag(swarmID string, head, sinceSeq uint64, channel string, limit int, reset bool, posts []SwarmPost) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s|%d|%s|%v", swarmID, head, channel, reset)
	if limit > 0 && len(posts) == limit && posts[len(posts)-1].Seq < head {
		fmt.Fprintf(h, "|page:%d:%d", sinceSeq, posts[len(posts)-1].Seq)
	}
	return fmt.Sprintf(`W/"%s"`, hex.EncodeToString(h.Sum(nil)[:12]))
}

func etagMatches(ifNoneMatch, current string) bool {
	trimmed := strings.TrimSpace(ifNoneMatch)
	if trimmed == "" || current == "" {
		return false
	}
	if trimmed == "*" {
		return true
	}
	normCur := strings.TrimPrefix(current, "W/")
	for _, part := range strings.Split(trimmed, ",") {
		cand := strings.TrimSpace(part)
		if cand == current || strings.TrimPrefix(cand, "W/") == normCur {
			return true
		}
	}
	return false
}

func (h *swarmSidecarHandler) handleState(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	now := time.Now().UTC()
	state, summaries, overview, viewRaw, err := h.loadSnapshot(now)
	if err != nil {
		status := http.StatusInternalServerError
		if errors.Is(err, os.ErrNotExist) {
			status = http.StatusNotFound
		}
		http.Error(w, err.Error(), status)
		return
	}
	etag := computeStateETag(state, summaries, viewRaw)
	w.Header().Set("ETag", etag)
	if etagMatches(r.Header.Get("If-None-Match"), etag) {
		w.WriteHeader(http.StatusNotModified)
		return
	}
	resp := SwarmSidecarStateResponse{
		Schema:    SwarmSidecarSchema,
		ETag:      etag,
		Status:    state.StatusSnapshot(),
		Analytics: ComputeSwarmAnalytics(state, summaries, now),
		Stall:     EvaluateSwarmStall(state, summaries, now),
		Tail:      BuildTailProjection(state, r.URL.Query().Get("member"), h.opts.TailLimit),
		Overview:  overview,
	}
	writeJSONResponse(w, http.StatusOK, resp)
}

func (h *swarmSidecarHandler) handleBoard(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	q := r.URL.Query()
	var sinceSeq uint64
	if raw := strings.TrimSpace(q.Get("since_seq")); raw != "" {
		v, err := strconv.ParseUint(raw, 10, 64)
		if err != nil {
			http.Error(w, "invalid since_seq", http.StatusBadRequest)
			return
		}
		sinceSeq = v
	}
	var limit int
	if raw := strings.TrimSpace(q.Get("limit")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v < 0 {
			http.Error(w, "invalid limit", http.StatusBadRequest)
			return
		}
		limit = v
	}
	channel := strings.TrimSpace(strings.ToLower(q.Get("channel")))
	waitDur := h.opts.PollWaitDefault
	if raw := strings.TrimSpace(q.Get("wait_ms")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v < 0 {
			http.Error(w, "invalid wait_ms", http.StatusBadRequest)
			return
		}
		waitDur = time.Duration(v) * time.Millisecond
		if waitDur > maxSwarmSidecarWaitDuration {
			waitDur = maxSwarmSidecarWaitDuration
		}
	}

	ifNoneMatch := r.Header.Get("If-None-Match")
	deadline := time.Now().Add(waitDur)
	for {
		resp, status, err := h.buildBoardDelta(sinceSeq, limit, channel)
		if err != nil {
			http.Error(w, err.Error(), status)
			return
		}
		if !etagMatches(ifNoneMatch, resp.ETag) {
			w.Header().Set("ETag", resp.ETag)
			writeJSONResponse(w, http.StatusOK, resp)
			return
		}
		if waitDur <= 0 || time.Now().After(deadline) {
			w.Header().Set("ETag", resp.ETag)
			w.WriteHeader(http.StatusNotModified)
			return
		}
		select {
		case <-r.Context().Done():
			return
		case <-time.After(h.opts.PollInterval):
		}
	}
}

func (h *swarmSidecarHandler) buildBoardDelta(sinceSeq uint64, limit int, channel string) (SwarmBoardDeltaResponse, int, error) {
	state, err := loadSwarmStateRetry(h.opts.Dir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return SwarmBoardDeltaResponse{}, http.StatusNotFound, err
		}
		return SwarmBoardDeltaResponse{}, http.StatusInternalServerError, err
	}
	reset := sinceSeq > state.NextSeq
	effectiveSince := sinceSeq
	if reset {
		effectiveSince = 0
	}
	posts := state.BoardSince(effectiveSince, 0)
	if channel != "" {
		filtered := make([]SwarmPost, 0, len(posts))
		for _, p := range posts {
			if ChannelOf(p) == channel {
				filtered = append(filtered, p)
			}
		}
		posts = filtered
	}
	if limit > 0 && len(posts) > limit {
		posts = posts[:limit]
	}
	etag := computeBoardDeltaETag(state.ID, state.NextSeq, effectiveSince, channel, limit, reset, posts)
	return SwarmBoardDeltaResponse{
		Schema:   SwarmSidecarSchema,
		SwarmID:  state.ID,
		Head:     state.NextSeq,
		SinceSeq: effectiveSince,
		Reset:    reset,
		ETag:     etag,
		Posts:    posts,
	}, http.StatusOK, nil
}

func (h *swarmSidecarHandler) handleRoot(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	now := time.Now().UTC()
	state, _, _, _, err := h.loadSnapshot(now)
	if err != nil {
		status := http.StatusInternalServerError
		if errors.Is(err, os.ErrNotExist) {
			status = http.StatusNotFound
		}
		http.Error(w, err.Error(), status)
		return
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	fmt.Fprintf(w, "swarm=%s title=%q head=#%d members=%d\n", state.ID, state.Title, state.NextSeq, len(state.Members))
}

func writeJSONResponse(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}

type SwarmSidecarServer struct {
	server *http.Server
	addr   string
	errCh  chan error
}

func StartSwarmSidecar(ctx context.Context, addr string, opts SwarmSidecarOptions) (*SwarmSidecarServer, error) {
	if strings.TrimSpace(addr) == "" {
		addr = "127.0.0.1:0"
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, err
	}
	srv := &http.Server{
		Handler:           NewSwarmSidecarHandler(opts),
		ReadHeaderTimeout: 5 * time.Second,
	}
	out := &SwarmSidecarServer{
		server: srv,
		addr:   ln.Addr().String(),
		errCh:  make(chan error, 1),
	}
	go func() {
		err := srv.Serve(ln)
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			out.errCh <- err
		}
		close(out.errCh)
	}()
	if ctx != nil {
		go func() {
			<-ctx.Done()
			shutCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer cancel()
			_ = srv.Shutdown(shutCtx)
		}()
	}
	return out, nil
}

func (s *SwarmSidecarServer) Addr() string {
	if s == nil {
		return ""
	}
	return s.addr
}

func (s *SwarmSidecarServer) URL() string {
	if s == nil || s.addr == "" {
		return ""
	}
	return "http://" + s.addr
}

func (s *SwarmSidecarServer) Close(ctx context.Context) error {
	if s == nil || s.server == nil {
		return nil
	}
	if ctx == nil {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
	}
	return s.server.Shutdown(ctx)
}
