package superstream

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// SweepSchema versions the JSON output of a directory sweep.
const SweepSchema = "fak.superstream.sweep.v1"

// StreamHealthStatus classifies a stream's overall health for worst-first ranking.
type StreamHealthStatus string

const (
	StreamStatusError    StreamHealthStatus = "error"
	StreamStatusFailed   StreamHealthStatus = "failed"
	StreamStatusBlocked  StreamHealthStatus = "blocked"
	StreamStatusInFlight StreamHealthStatus = "in-flight"
	StreamStatusDone     StreamHealthStatus = "done"
)

// StreamSummary is a compact O(1)-sized scalar summary of one stream for
// worst-first ranking over W streams without retaining any queue copy.
type StreamSummary struct {
	StreamID        string             `json:"stream_id"`
	SpecPath        string             `json:"spec_path"`
	Status          StreamHealthStatus `json:"status"`
	Rank            int                `json:"rank"`
	TotalItems      int                `json:"total_items"`
	Completed       int                `json:"completed"`
	Failed          int                `json:"failed"`
	Yielded         int                `json:"yielded"`
	TotalTurnsSpent int                `json:"total_turns_spent"`
	ActiveItemID    string             `json:"active_item_id,omitempty"`
	Closed          bool               `json:"closed"`
	Error           string             `json:"error,omitempty"`
}

// StreamStateFilePath returns `<repo>/.fak/streams/<id>.json` for a stream ID.
func StreamStateFilePath(repoRoot, streamID string) string {
	safeID := strings.ReplaceAll(streamID, "/", "_")
	safeID = strings.ReplaceAll(safeID, "\\", "_")
	safeID = strings.ReplaceAll(safeID, "..", "_")
	if safeID == "" {
		safeID = "unnamed"
	}
	return filepath.Join(repoRoot, ".fak", "streams", safeID+".json")
}

// ResolveRepoRoot walks upward from startDir looking for a .git entry.
// If none is found, it returns startDir so isolated temp directories stay self-contained.
func ResolveRepoRoot(startDir string) string {
	cur := filepath.Clean(startDir)
	for {
		if _, err := os.Stat(filepath.Join(cur, ".git")); err == nil {
			return cur
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return startDir
		}
		cur = parent
	}
}

// SaveStreamState persists state to `<repo>/.fak/streams/<id>.json` atomically
// via a same-directory temp file and rename.
func SaveStreamState(repoRoot string, state StreamState, now time.Time) error {
	target := StreamStateFilePath(repoRoot, state.StreamID)
	payload, err := json.MarshalIndent(stateEnvelope{
		Schema:    StateSchema,
		UpdatedAt: now,
		State:     state,
	}, "", "  ")
	if err != nil {
		return fmt.Errorf("encode stream state %s: %w", state.StreamID, err)
	}
	if err := writeFileAtomic(target, append(payload, '\n')); err != nil {
		return fmt.Errorf("write stream state %s: %w", target, err)
	}
	return nil
}

// LoadStreamState loads fail-open state from `<repo>/.fak/streams/<id>.json`.
// Absent, unreadable, corrupt, schema-mismatched, or ID-mismatched state is
// recomputed fresh from spec and never returns an error.
func LoadStreamState(repoRoot string, spec StreamSpec) (StreamState, bool) {
	norm := spec.NormalizedSpec()
	if norm.ID == "" {
		return NewStreamState(norm), false
	}
	raw, err := os.ReadFile(StreamStateFilePath(repoRoot, norm.ID))
	if err != nil {
		return NewStreamState(norm), false
	}

	var env stateEnvelope
	if err := json.Unmarshal(raw, &env); err == nil && env.Schema == StateSchema && env.State.StreamID == norm.ID {
		return reconcileState(norm, env.State), true
	}

	// Also tolerate a bare StreamState JSON if written without an envelope, as long
	// as the StreamID matches.
	var bare StreamState
	if err := json.Unmarshal(raw, &bare); err == nil && bare.StreamID == norm.ID && len(bare.Queue) > 0 {
		return reconcileState(norm, bare), true
	}

	return NewStreamState(norm), false
}

// SummarizeStream computes the scalar worst-first StreamSummary for a normalized
// spec and its current state.
func SummarizeStream(specPath string, norm StreamSpec, state StreamState) StreamSummary {
	status, rank := classifyStreamHealth(norm, state)
	activeID := ""
	if active := state.ActiveItem(); active != nil {
		activeID = active.ID
	}
	return StreamSummary{
		StreamID:        state.StreamID,
		SpecPath:        specPath,
		Status:          status,
		Rank:            rank,
		TotalItems:      len(state.Queue),
		Completed:       state.CompletedCount,
		Failed:          state.FailedCount,
		Yielded:         state.YieldedCount,
		TotalTurnsSpent: state.TotalTurnsSpent,
		ActiveItemID:    activeID,
		Closed:          state.Closed,
	}
}

func classifyStreamHealth(norm StreamSpec, state StreamState) (StreamHealthStatus, int) {
	if state.FailedCount > 0 || (state.Closed && !state.AllTerminal()) {
		return StreamStatusFailed, 0
	}
	safety := evaluateContextSafetyNormalized(norm, state)
	if state.YieldedCount > 0 || safety.Status == StatusContextExhausted {
		return StreamStatusBlocked, 1
	}
	if state.AllTerminal() {
		return StreamStatusDone, 3
	}
	return StreamStatusInFlight, 2
}

// SweepStreams enumerates `*.json` spec files in dir, loads each stream's
// persisted state from `<repoRoot>/.fak/streams/<id>.json` when present, and
// returns one worst-first StreamSummary per stream. A malformed spec becomes
// an error row (rank -1) and the sweep continues. Only one full StreamState is
// held at a time; only O(W) scalar summaries are retained.
func SweepStreams(dir, repoRoot string) ([]StreamSummary, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read specs dir %s: %w", dir, err)
	}

	summaries := make([]StreamSummary, 0, len(entries))
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		specPath := filepath.Join(dir, entry.Name())
		summaries = append(summaries, sweepOneSpec(specPath, entry.Name(), repoRoot))
	}

	sort.Slice(summaries, func(i, j int) bool {
		if summaries[i].Rank != summaries[j].Rank {
			return summaries[i].Rank < summaries[j].Rank
		}
		if summaries[i].StreamID != summaries[j].StreamID {
			return summaries[i].StreamID < summaries[j].StreamID
		}
		return summaries[i].SpecPath < summaries[j].SpecPath
	})
	return summaries, nil
}

// sweepOneSpec processes a single spec file in its own frame so the parsed
// StreamSpec and StreamState can be collected before the next file is read.
func sweepOneSpec(specPath, fileName, repoRoot string) StreamSummary {
	stem := strings.TrimSuffix(fileName, filepath.Ext(fileName))
	raw, err := os.ReadFile(specPath)
	if err != nil {
		return StreamSummary{
			StreamID: stem,
			SpecPath: specPath,
			Status:   StreamStatusError,
			Rank:     -1,
			Error:    err.Error(),
		}
	}
	var spec StreamSpec
	if err := json.Unmarshal(raw, &spec); err != nil {
		return StreamSummary{
			StreamID: stem,
			SpecPath: specPath,
			Status:   StreamStatusError,
			Rank:     -1,
			Error:    err.Error(),
		}
	}
	if err := spec.Validate(); err != nil {
		id := spec.ID
		if id == "" {
			id = stem
		}
		return StreamSummary{
			StreamID: id,
			SpecPath: specPath,
			Status:   StreamStatusError,
			Rank:     -1,
			Error:    err.Error(),
		}
	}
	norm := spec.NormalizedSpec()
	state, _ := LoadStreamState(repoRoot, spec)
	return SummarizeStream(specPath, norm, state)
}
