package orchestration

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	SwarmForkSchema        = "fak.ultracode.swarm.fork.v1"
	defaultWakeTurnTimeout = 30 * time.Second
	defaultWakeMaxTurns    = 1
	maxForkTranscriptSteps = 64
)

type SwarmForkMessage struct {
	Role    string    `json:"role"`
	Author  string    `json:"author,omitempty"`
	Channel string    `json:"channel,omitempty"`
	Seq     uint64    `json:"seq,omitempty"`
	Content string    `json:"content"`
	At      time.Time `json:"at,omitempty"`
}

type SwarmForkHistory struct {
	Schema          string             `json:"schema"`
	SwarmID         string             `json:"swarm_id"`
	Member          string             `json:"member"`
	SourceMember    string             `json:"source_member"`
	HistoryEpoch    int                `json:"history_epoch"`
	BoardThroughSeq uint64             `json:"board_through_seq"`
	TranscriptSteps int                `json:"transcript_steps"`
	SeedPath        string             `json:"seed_path,omitempty"`
	Messages        []SwarmForkMessage `json:"messages"`
}

type SwarmWakeTurnRequest struct {
	SwarmID     string            `json:"swarm_id"`
	SwarmDir    string            `json:"swarm_dir,omitempty"`
	Member      SwarmMember       `json:"member"`
	TriggerPost SwarmPost         `json:"trigger_post"`
	UnreadPosts []SwarmPost       `json:"unread_posts,omitempty"`
	ForkHistory *SwarmForkHistory `json:"fork_history,omitempty"`
	MaxTurns    int               `json:"max_turns"`
	Timeout     time.Duration     `json:"timeout"`
}

type SwarmWakeTurnResult struct {
	Reply     string           `json:"reply"`
	Channel   string           `json:"channel,omitempty"`
	Posted    bool             `json:"posted,omitempty"`
	NextState SwarmMemberState `json:"next_state,omitempty"`
	StepsUsed int              `json:"steps_used,omitempty"`
}

type SwarmTurnRunner func(ctx context.Context, req SwarmWakeTurnRequest) (SwarmWakeTurnResult, error)

type SwarmWakeConfig struct {
	Dir                 string
	Runner              SwarmTurnRunner
	MaxTurns            int
	TurnTimeout         time.Duration
	MaxConcurrent       int
	DispatchCoordinator bool
	Now                 func() time.Time
}

type SwarmWakeExecution struct {
	Member     string           `json:"member"`
	FromState  SwarmMemberState `json:"from_state"`
	EndState   SwarmMemberState `json:"end_state"`
	ForkSeeded bool             `json:"fork_seeded,omitempty"`
	ReplySeq   uint64           `json:"reply_seq,omitempty"`
	StepsUsed  int              `json:"steps_used,omitempty"`
	Err        string           `json:"err,omitempty"`
}

func MaterializeSwarmForkHistory(dir string, s *SwarmState, memberName string) (*SwarmForkHistory, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	mIdx := s.memberIndex(strings.TrimSpace(memberName))
	if mIdx < 0 {
		return nil, fmt.Errorf("%w: member %q", ErrSwarmUnknownMember, memberName)
	}
	m := s.Members[mIdx]
	srcName := strings.TrimSpace(m.ForkFrom)
	if srcName == "" {
		return nil, nil
	}
	srcIdx := s.memberIndex(srcName)
	if srcIdx < 0 {
		return nil, fmt.Errorf("%w: fork source %q", ErrSwarmUnknownMember, srcName)
	}
	src := s.Members[srcIdx]

	if strings.TrimSpace(dir) != "" {
		seedPath := filepath.Join(dir, "forks", m.Name+".json")
		if existing, err := LoadSwarmForkHistory(seedPath); err == nil &&
			existing.SourceMember == src.Name && existing.HistoryEpoch == src.HistoryEpoch {
			existing.SeedPath = seedPath
			return existing, nil
		}
	}

	view := ComputeMemberView(src.Name, src.Role, src.Channels, s.Board, s.Channels)
	var msgs []SwarmForkMessage
	var throughSeq uint64
	for i, p := range s.Board {
		if !view.Visible[i] || p.Control != nil || p.Kind == SwarmPostControl {
			continue
		}
		role := "board"
		if p.Author == src.Name {
			role = "assistant"
		}
		msgs = append(msgs, SwarmForkMessage{
			Role:    role,
			Author:  p.Author,
			Channel: ChannelOf(p),
			Seq:     p.Seq,
			Content: p.Body,
			At:      p.CreatedAt.UTC(),
		})
		if p.Seq > throughSeq {
			throughSeq = p.Seq
		}
	}

	trSteps := 0
	if p := strings.TrimSpace(src.TranscriptPath); p != "" {
		if raw, err := os.ReadFile(p); err == nil {
			trMsgs, steps := extractForkTranscriptMessages(string(raw), maxForkTranscriptSteps)
			msgs = append(msgs, trMsgs...)
			trSteps = steps
		}
	}

	fork := &SwarmForkHistory{
		Schema:          SwarmForkSchema,
		SwarmID:         s.ID,
		Member:          m.Name,
		SourceMember:    src.Name,
		HistoryEpoch:    src.HistoryEpoch,
		BoardThroughSeq: throughSeq,
		TranscriptSteps: trSteps,
		Messages:        msgs,
	}
	if strings.TrimSpace(dir) != "" {
		seedPath := filepath.Join(dir, "forks", m.Name+".json")
		if err := saveSwarmForkHistory(seedPath, fork); err != nil {
			return nil, err
		}
		fork.SeedPath = seedPath
	}
	return fork, nil
}

func extractForkTranscriptMessages(raw string, limit int) ([]SwarmForkMessage, int) {
	var out []SwarmForkMessage
	steps := 0
	for _, line := range strings.Split(raw, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		var st transcriptStep
		if err := json.Unmarshal([]byte(trimmed), &st); err != nil || st.Type == "" {
			continue
		}
		steps++
		content := strings.TrimSpace(st.Content)
		if content == "" {
			continue
		}
		switch st.Type {
		case "USER_INPUT":
			out = append(out, SwarmForkMessage{Role: "user", Content: content})
		case "PLANNER_RESPONSE":
			out = append(out, SwarmForkMessage{Role: "assistant", Content: content})
		}
	}
	if limit > 0 && len(out) > limit {
		out = out[len(out)-limit:]
	}
	return out, steps
}

func LoadSwarmForkHistory(path string) (*SwarmForkHistory, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var fork SwarmForkHistory
	if err := json.Unmarshal(data, &fork); err != nil {
		return nil, err
	}
	if fork.Schema != SwarmForkSchema {
		return nil, fmt.Errorf("unsupported fork schema %q", fork.Schema)
	}
	return &fork, nil
}

func saveSwarmForkHistory(path string, fork *SwarmForkHistory) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	encoded, err := json.MarshalIndent(fork, "", "  ")
	if err != nil {
		return err
	}
	encoded = append(encoded, '\n')
	return os.WriteFile(path, encoded, 0o600)
}

func collectMemberUnreadPosts(s *SwarmState, memberName string) []SwarmPost {
	idx := s.memberIndex(memberName)
	if idx < 0 {
		return nil
	}
	m := s.Members[idx]
	view := ComputeMemberView(m.Name, m.Role, m.Channels, s.Board, s.Channels)
	var unread []SwarmPost
	for i, p := range s.Board {
		if p.Seq > m.LastReadSeq && p.Author != m.Name && view.Unread[i] {
			unread = append(unread, p)
		}
	}
	return unread
}

func PostAndWake(ctx context.Context, cfg SwarmWakeConfig, actor, channel, body string) (SwarmPost, []string, []SwarmWakeExecution, error) {
	if strings.TrimSpace(cfg.Dir) == "" {
		return SwarmPost{}, nil, nil, fmt.Errorf("%w: swarm dir is required", ErrSwarmInvalidRequest)
	}
	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = func() time.Time { return time.Now().UTC() }
	}
	state, err := loadSwarmStateRetry(cfg.Dir)
	if err != nil {
		return SwarmPost{}, nil, nil, err
	}
	prevStates := make(map[string]SwarmMemberState, len(state.Members))
	for _, m := range state.Members {
		prevStates[m.Name] = m.State
	}

	post, woken, err := state.PostInChannel(actor, channel, body, nowFn())
	if err != nil {
		return SwarmPost{}, nil, nil, err
	}
	if err := SaveSwarmState(cfg.Dir, state); err != nil {
		return SwarmPost{}, nil, nil, err
	}
	if cfg.Runner == nil || len(woken) == 0 {
		return post, woken, nil, nil
	}

	var mu sync.Mutex
	execs := dispatchWokenBatch(ctx, &mu, cfg, woken, prevStates, post, nowFn)
	return post, woken, execs, nil
}

func dispatchWokenBatch(
	ctx context.Context,
	stateMu *sync.Mutex,
	cfg SwarmWakeConfig,
	targets []string,
	prevStates map[string]SwarmMemberState,
	trigger SwarmPost,
	nowFn func() time.Time,
) []SwarmWakeExecution {
	maxConc := cfg.MaxConcurrent
	if maxConc <= 0 {
		maxConc = 4
	}
	sem := make(chan struct{}, maxConc)
	execs := make([]SwarmWakeExecution, len(targets))
	var wg sync.WaitGroup

	for i, name := range targets {
		if !cfg.DispatchCoordinator && name == SwarmCoordinatorName {
			execs[i] = SwarmWakeExecution{Member: name, FromState: prevStates[name], EndState: prevStates[name]}
			continue
		}
		wg.Add(1)
		go func(idx int, memberName string) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			execs[idx] = executeMemberWakeTurn(ctx, stateMu, cfg, memberName, prevStates[memberName], trigger, nowFn)
		}(i, name)
	}
	wg.Wait()
	return execs
}

func executeMemberWakeTurn(
	ctx context.Context,
	stateMu *sync.Mutex,
	cfg SwarmWakeConfig,
	memberName string,
	fromState SwarmMemberState,
	trigger SwarmPost,
	nowFn func() time.Time,
) SwarmWakeExecution {
	exec := SwarmWakeExecution{
		Member:    memberName,
		FromState: fromState,
		EndState:  SwarmStateWaiting,
	}

	maxTurns := cfg.MaxTurns
	if maxTurns <= 0 {
		maxTurns = defaultWakeMaxTurns
	}
	timeout := cfg.TurnTimeout
	if timeout <= 0 {
		timeout = defaultWakeTurnTimeout
	}

	var memberCopy SwarmMember
	var unread []SwarmPost
	var forkHist *SwarmForkHistory
	var swarmID string

	stateMu.Lock()
	st, err := loadSwarmStateRetry(cfg.Dir)
	if err != nil {
		stateMu.Unlock()
		exec.Err = err.Error()
		return exec
	}
	mIdx := st.memberIndex(memberName)
	if mIdx < 0 {
		stateMu.Unlock()
		exec.Err = fmt.Sprintf("unknown member %q", memberName)
		return exec
	}
	if st.Members[mIdx].State == SwarmStateKilled {
		exec.EndState = SwarmStateKilled
		stateMu.Unlock()
		return exec
	}
	swarmID = st.ID
	unread = collectMemberUnreadPosts(st, memberName)
	if st.Members[mIdx].ForkFrom != "" {
		fh, fErr := MaterializeSwarmForkHistory(cfg.Dir, st, memberName)
		if fErr != nil {
			stateMu.Unlock()
			exec.Err = fErr.Error()
			return exec
		}
		forkHist = fh
		exec.ForkSeeded = fh != nil
	}
	if _, err := st.SetState(memberName, memberName, SwarmStateWorking, nowFn()); err != nil {
		stateMu.Unlock()
		exec.Err = err.Error()
		return exec
	}
	if err := SaveSwarmState(cfg.Dir, st); err != nil {
		stateMu.Unlock()
		exec.Err = err.Error()
		return exec
	}
	memberCopy = st.Members[mIdx]
	stateMu.Unlock()

	turnCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	res, runErr := cfg.Runner(turnCtx, SwarmWakeTurnRequest{
		SwarmID:     swarmID,
		SwarmDir:    cfg.Dir,
		Member:      memberCopy,
		TriggerPost: trigger,
		UnreadPosts: unread,
		ForkHistory: forkHist,
		MaxTurns:    maxTurns,
		Timeout:     timeout,
	})

	stateMu.Lock()
	defer stateMu.Unlock()

	stAfter, err := loadSwarmStateRetry(cfg.Dir)
	if err != nil {
		exec.Err = err.Error()
		return exec
	}
	now := nowFn()
	_, _ = stAfter.MarkRead(memberName, trigger.Seq, now)

	if runErr != nil {
		exec.Err = runErr.Error()
		exec.EndState = SwarmStateStopped
		_, _ = stAfter.SetState(memberName, memberName, SwarmStateStopped, now)
		errBody := fmt.Sprintf("@%s [%s turn error] %v", trigger.Author, memberName, runErr)
		if p, _, pErr := stAfter.PostInChannel(memberName, ChannelOf(trigger), errBody, now); pErr == nil {
			exec.ReplySeq = p.Seq
		}
		_ = SaveSwarmState(cfg.Dir, stAfter)
		return exec
	}

	exec.StepsUsed = res.StepsUsed
	reply := strings.TrimSpace(res.Reply)
	if !res.Posted && reply != "" {
		ch := strings.TrimSpace(res.Channel)
		if ch == "" {
			ch = ChannelOf(trigger)
		}
		p, _, pErr := stAfter.PostInChannel(memberName, ch, reply, now)
		if pErr != nil {
			exec.Err = pErr.Error()
		} else {
			exec.ReplySeq = p.Seq
		}
	}

	nextState := res.NextState
	if nextState != SwarmStateStopped && nextState != SwarmStateWaiting {
		nextState = SwarmStateWaiting
	}
	if m, sErr := stAfter.SetState(memberName, memberName, nextState, now); sErr == nil {
		exec.EndState = m.State
	}
	if err := SaveSwarmState(cfg.Dir, stAfter); err != nil {
		exec.Err = err.Error()
	}
	return exec
}

type SwarmWakeWatcher struct {
	cfg         SwarmWakeConfig
	stateMu     sync.Mutex
	boardTailer *SwarmBoardTailer
	lastSeq     uint64
	active      map[string]bool
	nowFn       func() time.Time
}

func NewSwarmWakeWatcher(cfg SwarmWakeConfig) (*SwarmWakeWatcher, error) {
	if strings.TrimSpace(cfg.Dir) == "" {
		return nil, fmt.Errorf("%w: swarm dir is required", ErrSwarmInvalidRequest)
	}
	if cfg.Runner == nil {
		return nil, fmt.Errorf("%w: wake watcher Runner is required", ErrSwarmInvalidRequest)
	}
	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = func() time.Time { return time.Now().UTC() }
	}
	var tailer *SwarmBoardTailer
	boardPath := filepath.Join(cfg.Dir, "board.jsonl")
	if _, err := os.Stat(boardPath); err == nil {
		tailer = NewSwarmBoardTailer(boardPath)
	}
	return &SwarmWakeWatcher{
		cfg:         cfg,
		boardTailer: tailer,
		active:      make(map[string]bool),
		nowFn:       nowFn,
	}, nil
}

func (w *SwarmWakeWatcher) PollOnce(ctx context.Context) ([]SwarmWakeExecution, error) {
	if w.boardTailer != nil {
		_, _, _, _ = w.boardTailer.Poll()
	}
	w.stateMu.Lock()
	st, err := loadSwarmStateRetry(w.cfg.Dir)
	if err != nil {
		w.stateMu.Unlock()
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	if st.NextSeq <= w.lastSeq {
		w.stateMu.Unlock()
		return nil, nil
	}

	activeLookup := func(c string) bool {
		idx := st.channelIndex(c)
		return idx >= 0 && !st.Channels[idx].Archived
	}

	type pendingWake struct {
		member    string
		fromState SwarmMemberState
		trigger   SwarmPost
	}
	latestByMember := make(map[string]pendingWake)
	for _, post := range st.Board {
		if post.Seq <= w.lastSeq || post.Control != nil || post.Kind == SwarmPostControl {
			continue
		}
		for _, m := range st.Members {
			if m.Name == post.Author || m.State == SwarmStateKilled || m.State == SwarmStateWorking {
				continue
			}
			if !w.cfg.DispatchCoordinator && m.Name == SwarmCoordinatorName {
				continue
			}
			if w.active[m.Name] || post.Seq <= m.LastReadSeq {
				continue
			}
			eff := EffectiveChannels(m.Role, m.Channels, m.Name)
			wakes := MentionsIn(post.Body, m.Name, eff, activeLookup)
			if !wakes && m.WakeMode == SwarmWakeAnything {
				ch := ChannelOf(post)
				wakes = ch == SwarmChannelMain || containsString(eff, SwarmChannelAll) || containsString(eff, ch)
			}
			if wakes {
				latestByMember[m.Name] = pendingWake{
					member:    m.Name,
					fromState: m.State,
					trigger:   post,
				}
			}
		}
	}
	w.lastSeq = st.NextSeq
	if len(latestByMember) == 0 {
		w.stateMu.Unlock()
		return nil, nil
	}

	targets := make([]string, 0, len(latestByMember))
	prevStates := make(map[string]SwarmMemberState, len(latestByMember))
	var trigger SwarmPost
	for name, pw := range latestByMember {
		w.active[name] = true
		if pw.fromState == SwarmStateStopped {
			_, _ = st.SetState(name, name, SwarmStateWaiting, w.nowFn())
		}
		targets = append(targets, name)
		prevStates[name] = pw.fromState
		if pw.trigger.Seq > trigger.Seq {
			trigger = pw.trigger
		}
	}
	_ = SaveSwarmState(w.cfg.Dir, st)
	w.stateMu.Unlock()

	defer func() {
		w.stateMu.Lock()
		for _, name := range targets {
			delete(w.active, name)
		}
		w.stateMu.Unlock()
	}()

	execs := dispatchWokenBatch(ctx, &w.stateMu, w.cfg, targets, prevStates, trigger, w.nowFn)
	return execs, nil
}

func (w *SwarmWakeWatcher) Run(ctx context.Context, interval time.Duration) error {
	if interval <= 0 {
		interval = 50 * time.Millisecond
	}
	for {
		if _, err := w.PollOnce(ctx); err != nil && ctx.Err() == nil {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(interval):
		}
	}
}
