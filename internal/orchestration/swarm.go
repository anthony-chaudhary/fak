package orchestration

import (
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

const (
	// SwarmSchemaVersion identifies the durable swarm state JSON contract.
	SwarmSchemaVersion = "fak.ultracode.swarm.v1"

	// SwarmCoordinatorName is the reserved roster name for the swarm lead.
	SwarmCoordinatorName = "coordinator"

	// SwarmDefaultModelFallback is used when neither request nor swarm specifies a model.
	SwarmDefaultModelFallback = "default"
)

// SwarmMemberState models the zero-cost sleep and active execution lifecycle.
type SwarmMemberState string

const (
	SwarmStateWaiting SwarmMemberState = "waiting"
	SwarmStateWorking SwarmMemberState = "working"
	SwarmStateStopped SwarmMemberState = "stopped"
	SwarmStateKilled  SwarmMemberState = "killed"
)

// SwarmWorkspaceMode controls how a worker's repository copy is isolated.
type SwarmWorkspaceMode string

const (
	SwarmWorkspaceInherit SwarmWorkspaceMode = "inherit"
	SwarmWorkspaceShare   SwarmWorkspaceMode = "share"
	SwarmWorkspaceBranch  SwarmWorkspaceMode = "branch"
)

type SwarmRole string

const (
	SwarmRoleCoordinator SwarmRole = "coordinator"
	SwarmRoleWorker      SwarmRole = "worker"
	SwarmRoleMonitor     SwarmRole = "monitor"
	SwarmRoleNarrator    SwarmRole = "narrator"
)

type SwarmWakeMode string

const (
	SwarmWakeMentions SwarmWakeMode = "mentions"
	SwarmWakeAnything SwarmWakeMode = "anything"
	SwarmWakeWorking  SwarmWakeMode = "working"
)

// SwarmPostKind categorizes entries appended to the shared public board.
type SwarmPostKind string

const (
	SwarmPostBrief       SwarmPostKind = "brief"
	SwarmPostMessage     SwarmPostKind = "message"
	SwarmPostModelSwitch SwarmPostKind = "model_switch"
	SwarmPostKill        SwarmPostKind = "kill"
	SwarmPostSystem      SwarmPostKind = "system"
	SwarmPostControl     SwarmPostKind = "control"
)

var (
	ErrSwarmInvalidName       = errors.New("invalid swarm worker name")
	ErrSwarmDuplicateMember   = errors.New("swarm member already exists")
	ErrSwarmUnknownMember     = errors.New("unknown swarm member")
	ErrSwarmPermissionDenied  = errors.New("swarm permission denied")
	ErrSwarmInvalidState      = errors.New("invalid swarm member state")
	ErrSwarmWorkspaceUnlanded = errors.New("swarm workspace must be landed before kill")
	ErrSwarmInvalidRequest    = errors.New("invalid swarm request")
	ErrSwarmInvalidChannel    = errors.New("invalid swarm channel")
)

var (
	swarmMentionPattern    = regexp.MustCompile(`(^|[^A-Za-z0-9_-])@([a-z0-9][a-z0-9_-]{0,23})`)
	swarmCopyPrefixPattern = regexp.MustCompile(`^(.+)-\d+$`)
	swarmRoleNamePattern   = regexp.MustCompile(`^(?:narrator|monitor)(?:-\d+)?$`)
)

// SwarmModelSwitch records an in-place model transition without losing history.
type SwarmModelSwitch struct {
	FromModel  string    `json:"from_model"`
	ToModel    string    `json:"to_model"`
	Reason     string    `json:"reason"`
	SwitchedBy string    `json:"switched_by"`
	At         time.Time `json:"at"`
}

// SwarmMember represents one participant (coordinator or worker) on the roster.
type SwarmMember struct {
	Name               string             `json:"name"`
	Owner              string             `json:"owner"`
	Role               SwarmRole          `json:"role,omitempty"`
	Model              string             `json:"model"`
	State              SwarmMemberState   `json:"state"`
	WakeMode           SwarmWakeMode      `json:"wake_mode,omitempty"`
	WaitSince          uint64             `json:"wait_since,omitempty"`
	LastReadSeq        uint64             `json:"last_read_seq,omitempty"`
	LastNudgedSeq      uint64             `json:"last_nudged_seq,omitempty"`
	LastParkBlockedSeq uint64             `json:"last_park_blocked_seq,omitempty"`
	Channels           []string           `json:"channels,omitempty"`
	TranscriptPath     string             `json:"transcript_path,omitempty"`
	Workspace          SwarmWorkspaceMode `json:"workspace"`
	ForkFrom           string             `json:"fork_from,omitempty"`
	Brief              string             `json:"brief,omitempty"`
	WorktreeRef        string             `json:"worktree_ref,omitempty"`
	HistoryEpoch       int                `json:"history_epoch"`
	ModelHistory       []SwarmModelSwitch `json:"model_history,omitempty"`
	CreatedAt          time.Time          `json:"created_at"`
	UpdatedAt          time.Time          `json:"updated_at"`
	KilledAt           *time.Time         `json:"killed_at,omitempty"`
}

// SwarmPost is an immutable public message on the shared swarm board.
type SwarmPost struct {
	Seq       uint64               `json:"seq"`
	Author    string               `json:"author"`
	Kind      SwarmPostKind        `json:"kind"`
	Channel   string               `json:"channel,omitempty"`
	Control   *SwarmChannelControl `json:"control,omitempty"`
	Mentions  []string             `json:"mentions,omitempty"`
	Body      string               `json:"body"`
	CreatedAt time.Time            `json:"created_at"`
}

// SwarmAddRequest specifies one or more workers to spawn onto the roster.
type SwarmAddRequest struct {
	Actor          string             `json:"actor,omitempty"`
	Name           string             `json:"name"`
	Brief          string             `json:"brief"`
	Role           SwarmRole          `json:"role,omitempty"`
	Model          string             `json:"model,omitempty"`
	N              int                `json:"n,omitempty"`
	Tasks          []string           `json:"tasks,omitempty"`
	ForkFrom       string             `json:"fork,omitempty"`
	Workspace      SwarmWorkspaceMode `json:"workspace,omitempty"`
	Channels       []string           `json:"channels,omitempty"`
	TranscriptPath string             `json:"transcript_path,omitempty"`
}

// SwarmStatus is a compact status projection suitable for CLI/TUI reporting.
type SwarmStatus struct {
	Schema       string        `json:"schema"`
	ID           string        `json:"id"`
	Title        string        `json:"title,omitempty"`
	DefaultModel string        `json:"default_model"`
	BoardPosts   int           `json:"board_posts"`
	NextSeq      uint64        `json:"next_seq"`
	Members      []SwarmMember `json:"members"`
}

// SwarmState is the durable state of a board-coordinated swarm.
type SwarmState struct {
	Schema       string             `json:"schema"`
	ID           string             `json:"id"`
	Title        string             `json:"title,omitempty"`
	DefaultModel string             `json:"default_model"`
	NextSeq      uint64             `json:"next_seq"`
	Members      []SwarmMember      `json:"members"`
	Board        []SwarmPost        `json:"board"`
	Channels     []SwarmChannel     `json:"channels,omitempty"`
	Plan         *SwarmPlan         `json:"plan,omitempty"`
	Monitor      *SwarmMonitorState `json:"monitor,omitempty"`
	CreatedAt    time.Time          `json:"created_at"`
	UpdatedAt    time.Time          `json:"updated_at"`
}

// NewSwarm initializes a swarm with a waiting coordinator member.
func NewSwarm(id, defaultModel string, now time.Time) *SwarmState {
	ts := now.UTC()
	if strings.TrimSpace(id) == "" {
		id = "default"
	}
	model := strings.TrimSpace(defaultModel)
	if model == "" {
		model = SwarmDefaultModelFallback
	}
	return &SwarmState{
		Schema:       SwarmSchemaVersion,
		ID:           strings.TrimSpace(id),
		DefaultModel: model,
		NextSeq:      0,
		Members: []SwarmMember{
			{
				Name:         SwarmCoordinatorName,
				Owner:        SwarmCoordinatorName,
				Role:         SwarmRoleCoordinator,
				Model:        model,
				State:        SwarmStateWaiting,
				WakeMode:     SwarmWakeMentions,
				Workspace:    SwarmWorkspaceInherit,
				HistoryEpoch: 1,
				CreatedAt:    ts,
				UpdatedAt:    ts,
			},
		},
		Board:     []SwarmPost{},
		CreatedAt: ts,
		UpdatedAt: ts,
	}
}

// ValidateSwarmWorkerName enforces the worker roster naming rules:
// lowercase, starts with [a-z0-9], up to 24 chars of [a-z0-9_-], and not
// reserved ("all", "coordinator", or "coordinator-*").
func ValidateSwarmWorkerName(name string) error {
	if len(name) == 0 || len(name) > 24 {
		return fmt.Errorf("%w: %q must be 1..24 characters", ErrSwarmInvalidName, name)
	}
	if name == "all" || name == SwarmCoordinatorName || strings.HasPrefix(name, SwarmCoordinatorName+"-") {
		return fmt.Errorf("%w: %q is reserved", ErrSwarmInvalidName, name)
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		isAlpha := c >= 'a' && c <= 'z'
		isDigit := c >= '0' && c <= '9'
		if i == 0 {
			if !isAlpha && !isDigit {
				return fmt.Errorf("%w: %q must start with [a-z0-9]", ErrSwarmInvalidName, name)
			}
			continue
		}
		if !isAlpha && !isDigit && c != '-' && c != '_' {
			return fmt.Errorf("%w: %q contains invalid character %q", ErrSwarmInvalidName, name, c)
		}
	}
	return nil
}

// SetTitle updates the swarm title. Only the coordinator may call SetTitle.
func (s *SwarmState) SetTitle(actor, title string, now time.Time) error {
	if s == nil {
		return fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	actor = normalizeSwarmActor(actor)
	if actor != SwarmCoordinatorName {
		return fmt.Errorf("%w: only coordinator may set swarm title", ErrSwarmPermissionDenied)
	}
	trimmed := strings.TrimSpace(title)
	if trimmed == "" {
		return fmt.Errorf("%w: title is required", ErrSwarmInvalidRequest)
	}
	ts := now.UTC()
	s.Title = trimmed
	s.UpdatedAt = ts
	return nil
}

// Add spawns one worker, N homogeneous copies (<name>-1..<name>-N), or
// sharded workers (<name>-1..<name>-len(Tasks)) and posts each brief on the board.
func (s *SwarmState) Add(req SwarmAddRequest, now time.Time) ([]SwarmMember, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	actorName := normalizeSwarmActor(req.Actor)
	actorIdx := s.memberIndex(actorName)
	if actorIdx < 0 {
		return nil, fmt.Errorf("%w: actor %q", ErrSwarmUnknownMember, actorName)
	}
	if s.Members[actorIdx].State == SwarmStateKilled {
		return nil, fmt.Errorf("%w: killed actor %q cannot spawn workers", ErrSwarmInvalidState, actorName)
	}

	baseName := strings.TrimSpace(req.Name)
	brief := strings.TrimSpace(req.Brief)
	if baseName == "" || brief == "" {
		return nil, fmt.Errorf("%w: name and brief are required", ErrSwarmInvalidRequest)
	}
	if req.N < 0 {
		return nil, fmt.Errorf("%w: n must be non-negative", ErrSwarmInvalidRequest)
	}
	if req.N > 1 && len(req.Tasks) > 0 {
		return nil, fmt.Errorf("%w: n and tasks are mutually exclusive", ErrSwarmInvalidRequest)
	}

	ws := req.Workspace
	if ws == "" {
		ws = SwarmWorkspaceInherit
	}
	switch ws {
	case SwarmWorkspaceInherit, SwarmWorkspaceShare, SwarmWorkspaceBranch:
	default:
		return nil, fmt.Errorf("%w: unknown workspace mode %q", ErrSwarmInvalidRequest, ws)
	}

	forkFrom := strings.TrimSpace(req.ForkFrom)
	if forkFrom != "" {
		forkIdx := s.memberIndex(forkFrom)
		if forkIdx < 0 {
			return nil, fmt.Errorf("%w: fork source %q", ErrSwarmUnknownMember, forkFrom)
		}
		if s.Members[forkIdx].State == SwarmStateKilled {
			return nil, fmt.Errorf("%w: cannot fork from killed member %q", ErrSwarmInvalidState, forkFrom)
		}
	}

	model := strings.TrimSpace(req.Model)
	if model == "" {
		model = s.Members[actorIdx].Model
		if model == "" {
			model = s.DefaultModel
		}
	}

	type spawnSpec struct {
		name  string
		brief string
	}
	var specs []spawnSpec
	switch {
	case len(req.Tasks) > 0:
		for i, task := range req.Tasks {
			t := strings.TrimSpace(task)
			if t == "" {
				return nil, fmt.Errorf("%w: task slice %d is empty", ErrSwarmInvalidRequest, i+1)
			}
			specs = append(specs, spawnSpec{
				name:  fmt.Sprintf("%s-%d", baseName, i+1),
				brief: fmt.Sprintf("%s\n\nAssigned slice: %s", brief, t),
			})
		}
	case req.N > 1:
		for i := 1; i <= req.N; i++ {
			specs = append(specs, spawnSpec{
				name:  fmt.Sprintf("%s-%d", baseName, i),
				brief: brief,
			})
		}
	default:
		specs = append(specs, spawnSpec{name: baseName, brief: brief})
	}

	seenNew := make(map[string]struct{}, len(specs))
	for _, spec := range specs {
		if err := ValidateSwarmWorkerName(spec.name); err != nil {
			return nil, err
		}
		if _, dup := seenNew[spec.name]; dup {
			return nil, fmt.Errorf("%w: %q", ErrSwarmDuplicateMember, spec.name)
		}
		seenNew[spec.name] = struct{}{}
		if s.memberIndex(spec.name) >= 0 {
			return nil, fmt.Errorf("%w: %q", ErrSwarmDuplicateMember, spec.name)
		}
	}

	ts := now.UTC()
	created := make([]SwarmMember, 0, len(specs))
	var initChannels []string
	for _, ch := range req.Channels {
		c := strings.TrimSpace(strings.ToLower(ch))
		if c != "" {
			if err := ValidateSwarmChannelName(c); err != nil && c != SwarmChannelAll {
				return nil, err
			}
			initChannels = append(initChannels, c)
		}
	}
	for _, spec := range specs {
		var worktreeRef string
		if ws != SwarmWorkspaceInherit {
			worktreeRef = fmt.Sprintf("swarm-%s-%s", s.ID, spec.name)
		}
		role := EffectiveRole(spec.name, req.Role)
		member := SwarmMember{
			Name:           spec.name,
			Owner:          actorName,
			Role:           role,
			Model:          model,
			State:          SwarmStateWaiting,
			WakeMode:       SwarmWakeMentions,
			Channels:       append([]string(nil), initChannels...),
			TranscriptPath: strings.TrimSpace(req.TranscriptPath),
			Workspace:      ws,
			ForkFrom:       forkFrom,
			Brief:          spec.brief,
			WorktreeRef:    worktreeRef,
			HistoryEpoch:   1,
			CreatedAt:      ts,
			UpdatedAt:      ts,
		}
		s.Members = append(s.Members, member)
		s.appendPost(actorName, SwarmPostBrief, SwarmChannelMain, nil, []string{spec.name}, fmt.Sprintf("@%s %s", spec.name, spec.brief), ts)
		created = append(created, member)
	}
	s.UpdatedAt = ts
	return created, nil
}

func (s *SwarmState) Post(actor, body string, now time.Time) (SwarmPost, []string, error) {
	return s.PostInChannel(actor, SwarmChannelMain, body, now)
}

// SetState transitions a non-killed member between waiting, working, and stopped.
func (s *SwarmState) SetState(actor, target string, next SwarmMemberState, now time.Time) (SwarmMember, error) {
	if s == nil {
		return SwarmMember{}, fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	actorName := normalizeSwarmActor(actor)
	if s.memberIndex(actorName) < 0 {
		return SwarmMember{}, fmt.Errorf("%w: actor %q", ErrSwarmUnknownMember, actorName)
	}
	idx := s.memberIndex(strings.TrimSpace(target))
	if idx < 0 {
		return SwarmMember{}, fmt.Errorf("%w: target %q", ErrSwarmUnknownMember, target)
	}
	m := &s.Members[idx]
	if actorName != SwarmCoordinatorName && actorName != m.Name && actorName != m.Owner {
		return SwarmMember{}, fmt.Errorf("%w: %q cannot change state of %q", ErrSwarmPermissionDenied, actorName, m.Name)
	}
	if m.State == SwarmStateKilled {
		return SwarmMember{}, fmt.Errorf("%w: killed member %q cannot change state", ErrSwarmInvalidState, m.Name)
	}
	switch next {
	case SwarmStateWaiting, SwarmStateWorking, SwarmStateStopped:
	default:
		return SwarmMember{}, fmt.Errorf("%w: %q (use kill to terminate)", ErrSwarmInvalidState, next)
	}
	ts := now.UTC()
	m.State = next
	if next == SwarmStateWorking {
		m.WakeMode = SwarmWakeWorking
	} else if next == SwarmStateWaiting && m.WakeMode == "" {
		m.WakeMode = SwarmWakeMentions
	}
	m.UpdatedAt = ts
	s.UpdatedAt = ts
	return *m, nil
}

// SwitchModel switches a waiting member's model in place, preserving HistoryEpoch.
func (s *SwarmState) SwitchModel(actor, target, newModel, reason string, now time.Time) (SwarmMember, error) {
	if s == nil {
		return SwarmMember{}, fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	actorName := normalizeSwarmActor(actor)
	if s.memberIndex(actorName) < 0 {
		return SwarmMember{}, fmt.Errorf("%w: actor %q", ErrSwarmUnknownMember, actorName)
	}
	targetName := strings.TrimSpace(target)
	if targetName == "" {
		targetName = actorName
	}
	idx := s.memberIndex(targetName)
	if idx < 0 {
		return SwarmMember{}, fmt.Errorf("%w: target %q", ErrSwarmUnknownMember, targetName)
	}
	m := &s.Members[idx]
	if actorName != SwarmCoordinatorName && actorName != m.Name && actorName != m.Owner {
		return SwarmMember{}, fmt.Errorf("%w: %q cannot switch model for %q", ErrSwarmPermissionDenied, actorName, m.Name)
	}
	if m.State != SwarmStateWaiting {
		return SwarmMember{}, fmt.Errorf("%w: model switch requires waiting state (got %s)", ErrSwarmInvalidState, m.State)
	}
	nextModel := strings.TrimSpace(newModel)
	why := strings.TrimSpace(reason)
	if nextModel == "" || why == "" {
		return SwarmMember{}, fmt.Errorf("%w: model and reason are required", ErrSwarmInvalidRequest)
	}

	ts := now.UTC()
	prevModel := m.Model
	m.Model = nextModel
	m.ModelHistory = append(m.ModelHistory, SwarmModelSwitch{
		FromModel:  prevModel,
		ToModel:    nextModel,
		Reason:     why,
		SwitchedBy: actorName,
		At:         ts,
	})
	m.UpdatedAt = ts
	s.appendPost(actorName, SwarmPostModelSwitch, SwarmChannelMain, nil, []string{m.Name},
		fmt.Sprintf("@%s model switched %s -> %s (%s)", m.Name, prevModel, nextModel, why), ts)
	s.UpdatedAt = ts
	return *m, nil
}

// Kill permanently terminates a worker. Helpers spawned by target stay alive.
// Workers with share/branch workspaces require landed=true before kill.
func (s *SwarmState) Kill(actor, target string, landed bool, now time.Time) (SwarmMember, error) {
	if s == nil {
		return SwarmMember{}, fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	actorName := normalizeSwarmActor(actor)
	if s.memberIndex(actorName) < 0 {
		return SwarmMember{}, fmt.Errorf("%w: actor %q", ErrSwarmUnknownMember, actorName)
	}
	targetName := strings.TrimSpace(target)
	if targetName == SwarmCoordinatorName {
		return SwarmMember{}, fmt.Errorf("%w: coordinator cannot be killed", ErrSwarmPermissionDenied)
	}
	idx := s.memberIndex(targetName)
	if idx < 0 {
		return SwarmMember{}, fmt.Errorf("%w: target %q", ErrSwarmUnknownMember, targetName)
	}
	m := &s.Members[idx]
	if actorName != SwarmCoordinatorName && actorName != m.Owner {
		return SwarmMember{}, fmt.Errorf("%w: %q does not own %q", ErrSwarmPermissionDenied, actorName, m.Name)
	}
	if m.State == SwarmStateKilled {
		return SwarmMember{}, fmt.Errorf("%w: %q is already killed", ErrSwarmInvalidState, m.Name)
	}
	if (m.Workspace == SwarmWorkspaceShare || m.Workspace == SwarmWorkspaceBranch) && !landed {
		return SwarmMember{}, fmt.Errorf("%w: %s workspace %q requires --landed", ErrSwarmWorkspaceUnlanded, m.Workspace, m.Name)
	}

	ts := now.UTC()
	m.State = SwarmStateKilled
	m.KilledAt = &ts
	m.UpdatedAt = ts
	s.appendPost(actorName, SwarmPostKill, SwarmChannelMain, nil, []string{m.Name}, fmt.Sprintf("@%s killed", m.Name), ts)
	s.UpdatedAt = ts
	return *m, nil
}

// BoardSince returns posts with Seq > sinceSeq, bounded by limit (0 = all).
func (s *SwarmState) BoardSince(sinceSeq uint64, limit int) []SwarmPost {
	if s == nil {
		return nil
	}
	out := make([]SwarmPost, 0, len(s.Board))
	for _, post := range s.Board {
		if post.Seq <= sinceSeq {
			continue
		}
		out = append(out, post)
		if limit > 0 && len(out) >= limit {
			break
		}
	}
	return out
}

// StatusSnapshot returns a deterministic view of the swarm roster.
func (s *SwarmState) StatusSnapshot() SwarmStatus {
	if s == nil {
		return SwarmStatus{Schema: SwarmSchemaVersion}
	}
	members := make([]SwarmMember, len(s.Members))
	copy(members, s.Members)
	return SwarmStatus{
		Schema:       s.Schema,
		ID:           s.ID,
		Title:        s.Title,
		DefaultModel: s.DefaultModel,
		BoardPosts:   len(s.Board),
		NextSeq:      s.NextSeq,
		Members:      members,
	}
}

func EffectiveRole(name string, role SwarmRole) SwarmRole {
	if strings.TrimSpace(name) == SwarmCoordinatorName || role == SwarmRoleCoordinator {
		return SwarmRoleCoordinator
	}
	switch role {
	case SwarmRoleMonitor, SwarmRoleNarrator:
		return role
	case "", SwarmRoleWorker:
		if swarmRoleNamePattern.MatchString(strings.ToLower(strings.TrimSpace(name))) {
			if strings.HasPrefix(strings.ToLower(strings.TrimSpace(name)), "narrator") {
				return SwarmRoleNarrator
			}
			return SwarmRoleMonitor
		}
		return SwarmRoleWorker
	default:
		return role
	}
}

func IsRoleWorker(name string, role SwarmRole) bool {
	r := EffectiveRole(name, role)
	return r == SwarmRoleMonitor || r == SwarmRoleNarrator
}

func (s *SwarmState) MarkRead(actor string, seq uint64, now time.Time) (SwarmMember, error) {
	if s == nil {
		return SwarmMember{}, fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	actorName := normalizeSwarmActor(actor)
	idx := s.memberIndex(actorName)
	if idx < 0 {
		return SwarmMember{}, fmt.Errorf("%w: actor %q", ErrSwarmUnknownMember, actorName)
	}
	m := &s.Members[idx]
	if m.State == SwarmStateKilled {
		return SwarmMember{}, fmt.Errorf("%w: killed member %q cannot mark read", ErrSwarmInvalidState, actorName)
	}
	clamped := seq
	if clamped > s.NextSeq {
		clamped = s.NextSeq
	}
	if clamped > m.LastReadSeq {
		m.LastReadSeq = clamped
	}
	ts := now.UTC()
	m.UpdatedAt = ts
	s.UpdatedAt = ts
	return *m, nil
}

func (s *SwarmState) ParkWait(actor string, sinceSeq uint64, mode SwarmWakeMode, now time.Time) (SwarmMember, bool, error) {
	if s == nil {
		return SwarmMember{}, false, fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	actorName := normalizeSwarmActor(actor)
	idx := s.memberIndex(actorName)
	if idx < 0 {
		return SwarmMember{}, false, fmt.Errorf("%w: actor %q", ErrSwarmUnknownMember, actorName)
	}
	m := &s.Members[idx]
	if m.State == SwarmStateKilled {
		return SwarmMember{}, false, fmt.Errorf("%w: killed member %q cannot wait", ErrSwarmInvalidState, actorName)
	}
	if mode == "" {
		mode = SwarmWakeMentions
	}
	if mode != SwarmWakeMentions && mode != SwarmWakeAnything {
		return SwarmMember{}, false, fmt.Errorf("%w: invalid wake mode %q", ErrSwarmInvalidRequest, mode)
	}

	ts := now.UTC()
	view := ComputeMemberView(m.Name, m.Role, m.Channels, s.Board, s.Channels)
	activeAt := ActiveChannelsAt(s.Channels, s.Board)
	sets := ChannelsAt(m.Name, m.Channels, s.Board)
	for i, post := range s.Board {
		if post.Seq <= sinceSeq || !view.Unread[i] || post.Author == m.Name {
			continue
		}
		shouldWake := mode == SwarmWakeAnything
		if !shouldWake {
			eff := EffectiveChannels(m.Role, sets[i], m.Name)
			shouldWake = MentionsIn(post.Body, m.Name, eff, activeAt[i])
		}
		if shouldWake {
			m.LastParkBlockedSeq = s.NextSeq
			m.UpdatedAt = ts
			s.UpdatedAt = ts
			return *m, false, nil
		}
	}

	m.State = SwarmStateWaiting
	m.WakeMode = mode
	m.WaitSince = sinceSeq
	m.UpdatedAt = ts
	s.UpdatedAt = ts
	return *m, true, nil
}

func isSwarmNameRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || r == '-'
}

func hasSwarmNamedToken(lowerText, lowerName string) bool {
	if lowerName == "" {
		return false
	}
	for offset := 0; offset < len(lowerText); {
		rel := strings.IndexByte(lowerText[offset:], '@')
		if rel < 0 {
			return false
		}
		i := offset + rel
		offset = i + 1
		if i > 0 {
			prev, _ := utf8.DecodeLastRuneInString(lowerText[:i])
			if isSwarmNameRune(prev) {
				continue
			}
		}
		if !strings.HasPrefix(lowerText[i+1:], lowerName) {
			continue
		}
		j := i + 1 + len(lowerName)
		if j >= len(lowerText) {
			return true
		}
		next, _ := utf8.DecodeRuneInString(lowerText[j:])
		if !isSwarmNameRune(next) {
			return true
		}
	}
	return false
}

func MatchesSwarmMention(body, memberName string) bool {
	lower := strings.ToLower(body)
	target := strings.ToLower(strings.TrimSpace(memberName))
	if target == "" {
		return false
	}
	if hasSwarmNamedToken(lower, "all") || hasSwarmNamedToken(lower, target) {
		return true
	}
	if m := swarmCopyPrefixPattern.FindStringSubmatch(target); len(m) == 2 {
		return hasSwarmNamedToken(lower, m[1])
	}
	return false
}

// ParseSwarmMentions extracts unique @mention tokens in order of first appearance.
func ParseSwarmMentions(body string) []string {
	lower := strings.ToLower(body)
	var out []string
	seen := make(map[string]struct{})
	for offset := 0; offset < len(lower); {
		rel := strings.IndexByte(lower[offset:], '@')
		if rel < 0 {
			break
		}
		i := offset + rel
		offset = i + 1
		if i > 0 {
			prev, _ := utf8.DecodeLastRuneInString(lower[:i])
			if isSwarmNameRune(prev) {
				continue
			}
		}
		j := i + 1
		for j < len(lower) {
			r, size := utf8.DecodeRuneInString(lower[j:])
			if !isSwarmNameRune(r) {
				break
			}
			j += size
		}
		tok := lower[i+1 : j]
		if len(tok) == 0 || len(tok) > 24 {
			continue
		}
		if tok[0] < 'a' || tok[0] > 'z' {
			if tok[0] < '0' || tok[0] > '9' {
				continue
			}
		}
		if _, ok := seen[tok]; ok {
			continue
		}
		seen[tok] = struct{}{}
		out = append(out, tok)
	}
	return out
}

func (s *SwarmState) memberIndex(name string) int {
	for i := range s.Members {
		if s.Members[i].Name == name {
			return i
		}
	}
	return -1
}

func (s *SwarmState) appendPost(author string, kind SwarmPostKind, channel string, control *SwarmChannelControl, mentions []string, body string, ts time.Time) SwarmPost {
	s.NextSeq++
	if channel == SwarmChannelMain {
		channel = ""
	}
	post := SwarmPost{
		Seq:       s.NextSeq,
		Author:    author,
		Kind:      kind,
		Channel:   channel,
		Control:   control,
		Mentions:  append([]string(nil), mentions...),
		Body:      body,
		CreatedAt: ts,
	}
	s.Board = append(s.Board, post)
	return post
}

func normalizeSwarmActor(actor string) string {
	trimmed := strings.TrimSpace(actor)
	if trimmed == "" {
		return SwarmCoordinatorName
	}
	return trimmed
}

var _ = sort.Strings
