package policy

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
)

const DefaultReloadInterval = time.Second

type ReloadEvent struct {
	Path     string
	Changed  bool
	Reloaded bool
	Reloads  int64
	Rejects  int64
	Err      error
}

type fileSig struct {
	size    int64
	modNano int64
}

type PolicyWatcher struct {
	path     string
	adj      *adjudicator.Adjudicator
	interval time.Duration
	onEvent  func(ReloadEvent)
	readFile func(string) ([]byte, error)
	prepare  func(Runtime) (Runtime, error)
	apply    func(Runtime)

	reloadMu sync.Mutex
	mu       sync.Mutex
	lastSig  fileSig
	lastGood []byte
	reloads  atomic.Int64
	rejects  atomic.Int64
}

func NewPolicyWatcher(path string, adj *adjudicator.Adjudicator, interval time.Duration, onEvent func(ReloadEvent)) *PolicyWatcher {
	if adj == nil {
		adj = adjudicator.Default
	}
	if interval <= 0 {
		interval = DefaultReloadInterval
	}
	w := &PolicyWatcher{
		path:     path,
		adj:      adj,
		interval: interval,
		onEvent:  onEvent,
		readFile: os.ReadFile,
	}
	w.seedBaseline()
	return w
}

func (w *PolicyWatcher) SetPrepare(fn func(Runtime) (Runtime, error)) {
	w.mu.Lock()
	w.prepare = fn
	w.mu.Unlock()
	w.seedBaseline()
}

func (w *PolicyWatcher) SetApply(fn func(Runtime)) {
	w.mu.Lock()
	w.apply = fn
	w.mu.Unlock()
}

func (w *PolicyWatcher) seedBaseline() {
	b, err := os.ReadFile(w.path)
	if err != nil {
		return
	}
	rt, err := ParseRuntime(b)
	if err != nil {
		return
	}
	w.mu.Lock()
	prepare := w.prepare
	w.mu.Unlock()
	if prepare != nil {
		rt, err = prepare(rt)
		if err != nil {
			return
		}
	}
	if !DiffAmendment(w.adj.PolicySnapshot(), normalizePolicyForDiff(rt.Adjudicator)).Empty() {
		return
	}
	w.mu.Lock()
	w.lastGood = b
	if fi, err := os.Stat(w.path); err == nil {
		w.lastSig = sigOf(fi)
	}
	w.mu.Unlock()
}

func (w *PolicyWatcher) Reloads() int64 { return w.reloads.Load() }

func (w *PolicyWatcher) Rejects() int64 { return w.rejects.Load() }

func (w *PolicyWatcher) Run(ctx context.Context) error {
	t := time.NewTicker(w.interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-t.C:
			w.poll()
		}
	}
}

func (w *PolicyWatcher) poll() ReloadEvent {
	w.reloadMu.Lock()
	defer w.reloadMu.Unlock()
	fi, err := os.Stat(w.path)
	if err != nil {
		return ReloadEvent{Path: w.path}
	}
	sig := sigOf(fi)
	w.mu.Lock()
	unchanged := sig == w.lastSig && w.lastGood != nil
	w.mu.Unlock()
	if unchanged {
		return ReloadEvent{Path: w.path}
	}
	ev, readOK := w.applyFromFile()
	if readOK {
		w.mu.Lock()
		w.lastSig = sig
		w.mu.Unlock()
	}
	return ev
}

func (w *PolicyWatcher) Reload() ReloadEvent {
	w.reloadMu.Lock()
	defer w.reloadMu.Unlock()
	if fi, err := os.Stat(w.path); err == nil {
		w.mu.Lock()
		w.lastSig = sigOf(fi)
		w.mu.Unlock()
	}
	ev, _ := w.applyFromFile()
	return ev
}

func (w *PolicyWatcher) applyFromFile() (ReloadEvent, bool) {
	b, err := w.readFile(w.path)
	if err != nil {
		return ReloadEvent{Path: w.path}, false
	}
	w.mu.Lock()
	same := w.lastGood != nil && bytes.Equal(b, w.lastGood)
	prepare := w.prepare
	apply := w.apply
	w.mu.Unlock()
	if same {
		return ReloadEvent{Path: w.path}, true
	}
	rt, perr := ParseRuntime(b)
	if perr != nil {
		return w.reject(fmt.Errorf("policy reload rejected (last-good kept): %w", perr)), true
	}
	if prepare != nil {
		rt, perr = prepare(rt)
		if perr != nil {
			return w.reject(fmt.Errorf("policy reload rejected (last-good kept): %w", perr)), true
		}
	}
	current := w.adj.PolicySnapshot()
	delta := DiffAmendment(current, normalizePolicyForDiff(rt.Adjudicator))
	switch delta.Class() {
	case AmendmentWiden, AmendmentFrozenViolation:
		detail := formatRejectedDelta(delta)
		return w.reject(fmt.Errorf("policy reload rejected (tighten-only, last-good kept): %s", detail)), true
	}
	if apply != nil {
		apply(rt)
	} else {
		w.adj.SetPolicy(rt.Adjudicator)
	}
	reloads := w.reloads.Add(1)
	w.mu.Lock()
	w.lastGood = b
	w.mu.Unlock()
	ev := ReloadEvent{
		Path:     w.path,
		Changed:  true,
		Reloaded: true,
		Reloads:  reloads,
		Rejects:  w.rejects.Load(),
	}
	w.emit(ev)
	return ev, true
}

func (w *PolicyWatcher) reject(err error) ReloadEvent {
	ev := ReloadEvent{
		Path:    w.path,
		Changed: true,
		Reloads: w.reloads.Load(),
		Rejects: w.rejects.Add(1),
		Err:     err,
	}
	w.emit(ev)
	return ev
}

func (w *PolicyWatcher) emit(ev ReloadEvent) {
	if w.onEvent != nil {
		w.onEvent(ev)
	}
}

func sigOf(fi os.FileInfo) fileSig {
	return fileSig{size: fi.Size(), modNano: fi.ModTime().UnixNano()}
}

func normalizePolicyForDiff(p adjudicator.Policy) adjudicator.Policy {
	if len(p.Deny) > 0 {
		norm := make(map[string]abi.ReasonCode, len(p.Deny))
		for k, v := range p.Deny {
			norm[strings.ToLower(k)] = v
		}
		p.Deny = norm
	}
	return p
}

func formatRejectedDelta(d AmendmentDelta) string {
	var parts []string
	if s := FormatAmendmentChanges(d.Frozen); s != "" {
		parts = append(parts, s)
	}
	if s := FormatAmendmentChanges(d.Widen); s != "" {
		parts = append(parts, s)
	}
	return strings.Join(parts, "; ")
}
