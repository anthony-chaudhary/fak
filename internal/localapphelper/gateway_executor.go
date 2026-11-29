package localapphelper

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/localappcontract"
)

// ChatCompleter is injected by the higher-level transport owner.
// The helper owns task/receipt semantics, not provider wire details.
type ChatCompleter func(context.Context, *http.Client, string, string, string, string) (string, error)

// NativeClient composes the app helper with an already-running fak-native gateway.
// The private helper authenticates apps; the gateway endpoint stays loopback/private.
type NativeClient struct {
	Endpoint string
	Model    string
	Artifact string
	Revision string
	Client   *http.Client
	Complete ChatCompleter
}

func (e NativeClient) Execute(ctx context.Context, task TaskRequest) (TaskResult, error) {
	if e.Endpoint == "" || e.Model == "" || e.Artifact == "" || e.Revision == "" {
		return TaskResult{}, errors.New("localapphelper: incomplete native gateway identity")
	}
	if e.Complete == nil {
		return TaskResult{}, errors.New("localapphelper: no native chat transport configured")
	}
	client := e.Client
	if client == nil {
		client = &http.Client{Timeout: 10 * time.Minute}
	}
	started := time.Now()
	output, err := e.Complete(ctx, client, e.Endpoint, e.Model,
		"Return only valid JSON for the requested app task.", string(task.Payload))
	if err != nil {
		return TaskResult{}, fmt.Errorf("localapphelper native gateway: %w", err)
	}
	sum := sha256.Sum256([]byte(output))
	elapsed := time.Since(started).Milliseconds()
	receipt := localappcontract.Receipt{Schema: localappcontract.Schema, TaskID: task.TaskID, Engine: "fak-native", Location: "local-app-helper", Revision: e.Revision, AdmittedEnvelope: map[string]int64{}, ObservedEnvelope: map[string]int64{"wall_ms": elapsed, "output_bytes": int64(len(output))}, Quality: "captured", Attempts: 1, Authority: "authenticated-app-scope", Terminal: localappcontract.Completed, Reason: "artifact=" + e.Artifact + ";fallback=none;output_sha256=" + hex.EncodeToString(sum[:])}
	events := []localappcontract.Event{{Schema: localappcontract.Schema, Sequence: 1, TaskID: task.TaskID, Kind: "ready"}, {Schema: localappcontract.Schema, Sequence: 2, TaskID: task.TaskID, Kind: "output", Reason: output}, {Schema: localappcontract.Schema, Sequence: 3, TaskID: task.TaskID, Kind: "completed"}}
	return TaskResult{Events: events, Receipt: receipt}, nil
}

// LoadTimeHistory tracks the last observed load duration per recipe so readiness
// reporting adapts its load-time estimate instead of relying on a fixed constant.
type LoadTimeHistory struct {
	mu   sync.RWMutex
	last map[string]time.Duration
}

// NewLoadTimeHistory creates an empty per-recipe load-time history.
func NewLoadTimeHistory() *LoadTimeHistory {
	return &LoadTimeHistory{last: map[string]time.Duration{}}
}

// Record stores the latest positive load duration for recipe.
func (h *LoadTimeHistory) Record(recipe string, d time.Duration) {
	if h == nil || strings.TrimSpace(recipe) == "" || d <= 0 {
		return
	}
	h.mu.Lock()
	if h.last == nil {
		h.last = map[string]time.Duration{}
	}
	h.last[recipe] = d
	h.mu.Unlock()
}

// Estimate returns the last recorded load duration for recipe, or fallback if none exists.
func (h *LoadTimeHistory) Estimate(recipe string, fallback time.Duration) time.Duration {
	if h == nil || strings.TrimSpace(recipe) == "" {
		return fallback
	}
	h.mu.RLock()
	d, ok := h.last[recipe]
	h.mu.RUnlock()
	if ok && d > 0 {
		return d
	}
	return fallback
}

// ReadinessState represents the behavioral readiness status of a local-app gateway.
type ReadinessState string

const (
	ReadinessUnverified ReadinessState = "unverified"
	ReadinessReady      ReadinessState = "ready"
	ReadinessError      ReadinessState = "error"
)

// ReadinessCheck captures the behavioral assertions required to declare a gateway ready:
// an unauthenticated request must be refused, and a keyed request must return a non-empty
// reply whose throughput clears MinGPUTPS (distinguishing GPU decode from CPU fallback).
type ReadinessCheck struct {
	UnauthenticatedRefused bool
	KeyedRefused           bool
	KeyedReply             string
	ObservedTPS            float64
	MinGPUTPS              float64
}

// ReadinessTracker evaluates behavioral readiness assertions and preserves state transitions.
// A refused or empty reply demotes a stale ready state to error, whereas a merely slow reply
// does not demote an already-ready gateway.
type ReadinessTracker struct {
	mu    sync.Mutex
	state ReadinessState
}

// NewReadinessTracker initializes a tracker in the unverified state.
func NewReadinessTracker() *ReadinessTracker {
	return &ReadinessTracker{state: ReadinessUnverified}
}

// State returns the current readiness state.
func (t *ReadinessTracker) State() ReadinessState {
	if t == nil {
		return ReadinessUnverified
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.state
}

// Evaluate applies one behavioral check and returns the updated ReadinessState and reason.
func (t *ReadinessTracker) Evaluate(c ReadinessCheck) (ReadinessState, string) {
	if t == nil {
		return ReadinessUnverified, "nil tracker"
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	if !c.UnauthenticatedRefused {
		t.state = ReadinessError
		return t.state, "gateway accepted unauthenticated request"
	}
	if c.KeyedRefused || strings.TrimSpace(c.KeyedReply) == "" {
		t.state = ReadinessError
		if c.KeyedRefused {
			return t.state, "gateway refused keyed request"
		}
		return t.state, "gateway returned empty reply"
	}
	if c.MinGPUTPS > 0 && c.ObservedTPS < c.MinGPUTPS {
		if t.state == ReadinessReady {
			return t.state, fmt.Sprintf("slow reply (%.2f tok/s < %.2f tok/s floor); keeping ready", c.ObservedTPS, c.MinGPUTPS)
		}
		return t.state, fmt.Sprintf("throughput %.2f tok/s below GPU floor %.2f tok/s", c.ObservedTPS, c.MinGPUTPS)
	}
	t.state = ReadinessReady
	return t.state, "ready"
}
