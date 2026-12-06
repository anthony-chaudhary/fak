package orchestration

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

type SwarmWatcherConfig struct {
	BaseURL   string
	Client    *http.Client
	SinceSeq  uint64
	Channel   string
	Limit     int
	WaitMS    int
	MirrorDir string
	OnDelta   func(SwarmBoardDeltaResponse)
}

type SwarmWatcherStats struct {
	LastSeq          uint64 `json:"last_seq"`
	LastETag         string `json:"last_etag,omitempty"`
	SwarmID          string `json:"swarm_id,omitempty"`
	Polls            int    `json:"polls"`
	NotModifiedCount int    `json:"not_modified_count"`
	Resyncs          int    `json:"resyncs"`
	PostCount        int    `json:"post_count"`
}

type SwarmRemoteWatcher struct {
	cfg               SwarmWatcherConfig
	client            *http.Client
	lastSeq           uint64
	lastETag          string
	stateETag         string
	swarmID           string
	posts             []SwarmPost
	polls             int
	notMod            int
	resyncs           int
	mirrorInitialized bool
}

func NewSwarmRemoteWatcher(cfg SwarmWatcherConfig) (*SwarmRemoteWatcher, error) {
	base := strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	if base == "" {
		return nil, fmt.Errorf("%w: watcher BaseURL is required", ErrSwarmInvalidRequest)
	}
	if _, err := url.ParseRequestURI(base); err != nil {
		return nil, fmt.Errorf("%w: invalid watcher BaseURL %q: %v", ErrSwarmInvalidRequest, base, err)
	}
	cfg.BaseURL = base
	client := cfg.Client
	if client == nil {
		client = &http.Client{Timeout: 10 * time.Second}
	}
	return &SwarmRemoteWatcher{
		cfg:     cfg,
		client:  client,
		lastSeq: cfg.SinceSeq,
	}, nil
}

func (w *SwarmRemoteWatcher) Stats() SwarmWatcherStats {
	return SwarmWatcherStats{
		LastSeq:          w.lastSeq,
		LastETag:         w.lastETag,
		SwarmID:          w.swarmID,
		Polls:            w.polls,
		NotModifiedCount: w.notMod,
		Resyncs:          w.resyncs,
		PostCount:        len(w.posts),
	}
}

func (w *SwarmRemoteWatcher) Posts() []SwarmPost {
	out := make([]SwarmPost, len(w.posts))
	copy(out, w.posts)
	return out
}

func (w *SwarmRemoteWatcher) PollOnce(ctx context.Context) (SwarmBoardDeltaResponse, bool, error) {
	delta, changed, err := w.fetchBoard(ctx, w.lastSeq, w.lastETag)
	if err != nil {
		return SwarmBoardDeltaResponse{}, false, err
	}
	if !changed {
		return SwarmBoardDeltaResponse{}, false, nil
	}

	swarmChanged := w.swarmID != "" && delta.SwarmID != "" && w.swarmID != delta.SwarmID
	needFullResync := delta.Reset || swarmChanged || delta.Head < w.lastSeq
	if needFullResync {
		w.posts = nil
		w.resyncs++
		if delta.SinceSeq > 0 {
			full, _, err := w.fetchBoard(ctx, 0, "")
			if err != nil {
				return SwarmBoardDeltaResponse{}, false, err
			}
			full.Reset = true
			delta = full
		}
		w.lastSeq = 0
	}

	if delta.SwarmID != "" {
		w.swarmID = delta.SwarmID
	}

	appended := make([]SwarmPost, 0, len(delta.Posts))
	for _, p := range delta.Posts {
		if p.Seq <= w.lastSeq {
			continue
		}
		w.posts = append(w.posts, p)
		appended = append(appended, p)
		w.lastSeq = p.Seq
	}
	delta.Posts = appended

	if err := w.syncMirror(appended, needFullResync || !w.mirrorInitialized); err != nil {
		return delta, true, err
	}
	if w.cfg.OnDelta != nil {
		w.cfg.OnDelta(delta)
	}
	return delta, true, nil
}

func (w *SwarmRemoteWatcher) fetchBoard(ctx context.Context, sinceSeq uint64, etag string) (SwarmBoardDeltaResponse, bool, error) {
	w.polls++
	u, _ := url.Parse(w.cfg.BaseURL + "/api/swarm/board")
	q := u.Query()
	q.Set("since_seq", strconv.FormatUint(sinceSeq, 10))
	if w.cfg.Channel != "" {
		q.Set("channel", w.cfg.Channel)
	}
	if w.cfg.Limit > 0 {
		q.Set("limit", strconv.Itoa(w.cfg.Limit))
	}
	if w.cfg.WaitMS > 0 {
		q.Set("wait_ms", strconv.Itoa(w.cfg.WaitMS))
	}
	u.RawQuery = q.Encode()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return SwarmBoardDeltaResponse{}, false, err
	}
	if etag != "" {
		req.Header.Set("If-None-Match", etag)
	}

	resp, err := w.client.Do(req)
	if err != nil {
		return SwarmBoardDeltaResponse{}, false, err
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotModified {
		w.notMod++
		return SwarmBoardDeltaResponse{}, false, nil
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return SwarmBoardDeltaResponse{}, false, fmt.Errorf("watcher board HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var delta SwarmBoardDeltaResponse
	if err := json.NewDecoder(resp.Body).Decode(&delta); err != nil {
		return SwarmBoardDeltaResponse{}, false, err
	}
	if hdrETag := strings.TrimSpace(resp.Header.Get("ETag")); hdrETag != "" {
		w.lastETag = hdrETag
	} else if delta.ETag != "" {
		w.lastETag = delta.ETag
	}
	return delta, true, nil
}

func (w *SwarmRemoteWatcher) FetchState(ctx context.Context) (SwarmSidecarStateResponse, bool, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, w.cfg.BaseURL+"/api/swarm/state", nil)
	if err != nil {
		return SwarmSidecarStateResponse{}, false, err
	}
	if w.stateETag != "" {
		req.Header.Set("If-None-Match", w.stateETag)
	}
	resp, err := w.client.Do(req)
	if err != nil {
		return SwarmSidecarStateResponse{}, false, err
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotModified {
		return SwarmSidecarStateResponse{}, false, nil
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return SwarmSidecarStateResponse{}, false, fmt.Errorf("watcher state HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var st SwarmSidecarStateResponse
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		return SwarmSidecarStateResponse{}, false, err
	}
	if hdrETag := strings.TrimSpace(resp.Header.Get("ETag")); hdrETag != "" {
		w.stateETag = hdrETag
	} else if st.ETag != "" {
		w.stateETag = st.ETag
	}
	return st, true, nil
}

func (w *SwarmRemoteWatcher) Run(ctx context.Context, interval time.Duration) error {
	if interval <= 0 {
		interval = 100 * time.Millisecond
	}
	for {
		if _, _, err := w.PollOnce(ctx); err != nil && ctx.Err() == nil {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(interval):
		}
	}
}

func (w *SwarmRemoteWatcher) syncMirror(appended []SwarmPost, fullRewrite bool) error {
	dir := strings.TrimSpace(w.cfg.MirrorDir)
	if dir == "" {
		return nil
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	boardPath := filepath.Join(dir, "board.jsonl")
	if fullRewrite {
		buf, err := marshalBoardMirrorLines(w.posts)
		if err != nil {
			return err
		}
		tmpFile, err := os.CreateTemp(dir, ".board-*.tmp")
		if err != nil {
			return err
		}
		tmpName := tmpFile.Name()
		if _, err := tmpFile.Write(buf); err != nil {
			_ = tmpFile.Close()
			_ = os.Remove(tmpName)
			return err
		}
		if err := tmpFile.Close(); err != nil {
			_ = os.Remove(tmpName)
			return err
		}
		if err := os.Chmod(tmpName, 0o600); err != nil {
			_ = os.Remove(tmpName)
			return err
		}
		if err := os.Rename(tmpName, boardPath); err != nil {
			_ = os.Remove(tmpName)
			return err
		}
		w.mirrorInitialized = true
		return nil
	}
	if len(appended) == 0 {
		return nil
	}
	buf, err := marshalBoardMirrorLines(appended)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(boardPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	if _, err := f.Write(buf); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

func marshalBoardMirrorLines(posts []SwarmPost) ([]byte, error) {
	var buf bytes.Buffer
	for _, p := range posts {
		row := SwarmBoardLine{
			Seq:     p.Seq,
			Agent:   p.Author,
			Text:    p.Body,
			Time:    p.CreatedAt.UTC().Format(time.RFC3339Nano),
			Channel: p.Channel,
		}
		b, err := json.Marshal(row)
		if err != nil {
			return nil, err
		}
		buf.Write(b)
		buf.WriteByte('\n')
	}
	return buf.Bytes(), nil
}
