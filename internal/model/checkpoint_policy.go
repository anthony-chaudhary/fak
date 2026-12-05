package model

import (
	"errors"
	"sort"
)

// RequestID identifies one request whose cache the policy may checkpoint.
type RequestID string

// EventKind is a point in a request's lifecycle.
type EventKind int

const (
	// EndOfPrompt marks where a prompt ends.
	EndOfPrompt EventKind = iota
	// Release marks where a request releases its cache.
	Release
)

// Event is something that happened to a request at a token position.
type Event struct {
	RequestID RequestID
	Kind      EventKind
	Position  int // the exact token index the event happened at
}

// Checkpoint is a token position of a request to persist the cache at.
type Checkpoint struct {
	RequestID RequestID
	Position  int // the exact token index to checkpoint at
}

type CandidateQuery func(requestID RequestID, position int) (int, bool)

// Context is the context needed by checkpoint heuristics.
type Context struct {
	query      CandidateQuery
	events     map[EventKind][]Event
	candidates map[candidateKey]candidateResult
}

type candidateKey struct {
	requestID RequestID
	position  int
}

type candidateResult struct {
	position int
	found    bool
}

func NewContext(query CandidateQuery) *Context {
	return &Context{
		query:      query,
		events:     map[EventKind][]Event{},
		candidates: map[candidateKey]candidateResult{},
	}
}

// Events returns the events of kind reported since the last step.
func (c *Context) Events(kind EventKind) []Event {
	return c.events[kind]
}

func (c *Context) CandidateAtOrBefore(requestID RequestID, position int) (int, bool) {
	key := candidateKey{requestID, position}
	if r, ok := c.candidates[key]; ok {
		return r.position, r.found
	}
	p, found := c.query(requestID, position)
	c.candidates[key] = candidateResult{position: p, found: found}
	return p, found
}

// Record records an event.
func (c *Context) Record(event Event) {
	c.events[event.Kind] = append(c.events[event.Kind], event)
}

// Reset forgets the step's events and query results.
func (c *Context) Reset() {
	c.events = map[EventKind][]Event{}
	c.candidates = map[candidateKey]candidateResult{}
}

type Heuristic interface {
	// Subscribe runs this heuristic on its own event kinds.
	Subscribe(triggers *Triggers)
	// Run returns the checkpoints this heuristic chose for the step's events.
	Run(ctx *Context) []Checkpoint
}

// Triggers decides when each subscribed heuristic's callback runs.
type Triggers struct {
	byKind map[EventKind][]Heuristic
}

// NewTriggers returns an empty trigger table.
func NewTriggers() *Triggers {
	return &Triggers{byKind: map[EventKind][]Heuristic{}}
}

// OnEvent runs h at the next step after any event of kinds.
func (t *Triggers) OnEvent(h Heuristic, kinds ...EventKind) {
	for _, kind := range kinds {
		t.byKind[kind] = append(t.byKind[kind], h)
	}
}

// Handles reports whether any heuristic runs on kind.
func (t *Triggers) Handles(kind EventKind) bool {
	return len(t.byKind[kind]) > 0
}

func (t *Triggers) Triggered(kinds []EventKind) []Heuristic {
	var out []Heuristic
	for _, kind := range kinds {
		for _, h := range t.byKind[kind] {
			dup := false
			for _, seen := range out {
				if seen == h {
					dup = true
					break
				}
			}
			if !dup {
				out = append(out, h)
			}
		}
	}
	return out
}

// Checkpointer collects lifecycle events and runs heuristics.
type Checkpointer struct {
	ctx      *Context
	triggers *Triggers
	pending  map[EventKind]bool
}

// Register subscribes each heuristic and returns this checkpointer.
func (cp *Checkpointer) Register(heuristics ...Heuristic) *Checkpointer {
	for _, h := range heuristics {
		h.Subscribe(cp.triggers)
	}
	return cp
}

// Handles reports whether any heuristic runs on events of kind.
func (cp *Checkpointer) Handles(kind EventKind) bool {
	return cp.triggers.Handles(kind)
}

func (cp *Checkpointer) Record(event Event) {
	if !cp.Handles(event.Kind) {
		return
	}
	cp.ctx.Record(event)
	cp.pending[event.Kind] = true
}

func (cp *Checkpointer) Step() []Checkpoint {
	var checkpoints []Checkpoint
	seen := map[Checkpoint]bool{}
	add := func(more ...Checkpoint) {
		for _, c := range more {
			if !seen[c] {
				seen[c] = true
				checkpoints = append(checkpoints, c)
			}
		}
	}
	for _, h := range cp.triggers.Triggered(cp.pendingKinds()) {
		add(h.Run(cp.ctx)...)
	}
	cp.pending = map[EventKind]bool{}
	cp.ctx.Reset()
	return checkpoints
}

// pendingKinds lists the step's pending event kinds in stable order.
func (cp *Checkpointer) pendingKinds() []EventKind {
	kinds := make([]EventKind, 0, len(cp.pending))
	for kind := range cp.pending {
		kinds = append(kinds, kind)
	}
	sort.Slice(kinds, func(i, j int) bool { return kinds[i] < kinds[j] })
	return kinds
}

var ErrMissingCandidateQuery = errors.New("checkpoint: a checkpointer needs a candidate_at_or_before query")

type CheckpointerFactory struct {
	heuristics          []Heuristic
	candidateAtOrBefore CandidateQuery
	disabled            bool
}

func NewCheckpointerFactory() *CheckpointerFactory {
	return &CheckpointerFactory{}
}

// WithHeuristics adds heuristics for the checkpointer to run.
func (f *CheckpointerFactory) WithHeuristics(heuristics ...Heuristic) *CheckpointerFactory {
	f.heuristics = append(f.heuristics, heuristics...)
	return f
}

func (f *CheckpointerFactory) WithCandidateAtOrBefore(query CandidateQuery) *CheckpointerFactory {
	f.candidateAtOrBefore = query
	return f
}

// Disabled makes the checkpointer drop every event.
func (f *CheckpointerFactory) Disabled() *CheckpointerFactory {
	f.disabled = true
	return f
}

func (f *CheckpointerFactory) Build() (*Checkpointer, error) {
	if f.disabled {
		alwaysNone := func(RequestID, int) (int, bool) { return 0, false }
		return newCheckpointer(NewContext(alwaysNone)), nil
	}
	if f.candidateAtOrBefore == nil {
		return nil, ErrMissingCandidateQuery
	}
	cp := newCheckpointer(NewContext(f.candidateAtOrBefore))
	return cp.Register(f.heuristics...), nil
}

func newCheckpointer(ctx *Context) *Checkpointer {
	return &Checkpointer{ctx: ctx, triggers: NewTriggers(), pending: map[EventKind]bool{}}
}

type AtEventHeuristic struct {
	kinds   []EventKind
	targets func(Event) []int
}

func NewAtEventHeuristic(kinds []EventKind, targets func(Event) []int) *AtEventHeuristic {
	if targets == nil {
		targets = func(event Event) []int { return []int{event.Position} }
	}
	ks := make([]EventKind, len(kinds))
	copy(ks, kinds)
	return &AtEventHeuristic{kinds: ks, targets: targets}
}

// Subscribe runs this heuristic on its event kinds.
func (h *AtEventHeuristic) Subscribe(triggers *Triggers) {
	triggers.OnEvent(h, h.kinds...)
}

// Run returns a checkpoint per target that has a candidate at or before it.
func (h *AtEventHeuristic) Run(ctx *Context) []Checkpoint {
	var checkpoints []Checkpoint
	for _, kind := range h.kinds {
		for _, event := range ctx.Events(kind) {
			for _, target := range h.targets(event) {
				if position, ok := ctx.CandidateAtOrBefore(event.RequestID, target); ok {
					checkpoints = append(checkpoints, Checkpoint{RequestID: event.RequestID, Position: position})
				}
			}
		}
	}
	return checkpoints
}

func EndOfPromptHeuristic() *AtEventHeuristic {
	return NewAtEventHeuristic([]EventKind{EndOfPrompt}, func(event Event) []int {
		return []int{event.Position, event.Position - 1}
	})
}

// ReleaseHeuristic checkpoints a request where it releases its cache.
func ReleaseHeuristic() *AtEventHeuristic {
	return NewAtEventHeuristic([]EventKind{Release}, nil)
}
