package guard

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
)

// ObservedFileToken binds a file path to its observed content/version digest at Read time.
type ObservedFileToken struct {
	Path    string
	Version string
}

// IssueObservedFileToken computes an opaque observed version token for path and content.
func IssueObservedFileToken(path string, content []byte) ObservedFileToken {
	sum := sha256.Sum256(content)
	return ObservedFileToken{
		Path:    path,
		Version: hex.EncodeToString(sum[:]),
	}
}

// VerifyObservedFileWrite enforces that an Edit/overwrite presents the current
// observed target/version token; stale or identity-mismatched writes refuse.
func VerifyObservedFileWrite(tok ObservedFileToken, currentPath string, currentContent []byte) error {
	if tok.Path == "" || tok.Version == "" {
		return errors.New("guard: missing observed file version token")
	}
	if tok.Path != currentPath {
		return fmt.Errorf("guard: observed path mismatch: token=%q target=%q", tok.Path, currentPath)
	}
	cur := IssueObservedFileToken(currentPath, currentContent)
	if tok.Version != cur.Version {
		return fmt.Errorf("guard: stale observed file version for %q", currentPath)
	}
	return nil
}

// ModelVisibleSegment records one ordered segment's provenance and digest in a request.
type ModelVisibleSegment struct {
	Role   string
	Digest string
	Seq    uint64
}

// ModelVisibleReceipt reconstructs the exact model-visible boundary for a turn.
type ModelVisibleReceipt struct {
	TurnSeq  uint64
	Segments []ModelVisibleSegment
	Hash     string
}

// BuildModelVisibleReceipt hashes the ordered segments into a deterministic boundary receipt.
func BuildModelVisibleReceipt(turnSeq uint64, segments []ModelVisibleSegment) ModelVisibleReceipt {
	h := sha256.New()
	for _, seg := range segments {
		fmt.Fprintf(h, "%s:%s:%d\n", seg.Role, seg.Digest, seg.Seq)
	}
	return ModelVisibleReceipt{
		TurnSeq:  turnSeq,
		Segments: slices.Clone(segments),
		Hash:     hex.EncodeToString(h.Sum(nil)),
	}
}

// InterruptedPrefixDecision decides whether an interrupted completion's visible
// assistant prefix must be persisted into durable session truth.
func PersistInterruptedAssistantPrefix(prefix string, completionErr error) (persist bool, sanitized string) {
	if completionErr == nil {
		return false, prefix
	}
	if strings.TrimSpace(prefix) == "" {
		return false, ""
	}
	return true, prefix
}

// ExtensionStatus represents the post-mount lifecycle state of an enabled extension.
type ExtensionStatus string

const (
	ExtPending ExtensionStatus = "PENDING"
	ExtRunning ExtensionStatus = "RUNNING"
	ExtFailed  ExtensionStatus = "FAILED"
)

// MountedExtension describes an enabled extension's post-mount readiness.
type MountedExtension struct {
	Name    string
	Enabled bool
	Status  ExtensionStatus
}

// AuditMountedExtensions fails loud if any enabled extension did not reach RUNNING.
func AuditMountedExtensions(exts []MountedExtension) error {
	for _, ext := range exts {
		if !ext.Enabled {
			continue
		}
		if ext.Status != ExtRunning {
			return fmt.Errorf("guard: enabled extension %q not RUNNING (status=%s)", ext.Name, ext.Status)
		}
	}
	return nil
}

// ExtensionGraph represents a mounted set of extension names.
type ExtensionGraph struct {
	Version int
	Nodes   []string
}

// TransactionalGraphStore swaps mounted extension graphs atomically, restoring
// the previous last-good graph on any validation or activation failure.
type TransactionalGraphStore struct {
	mu      sync.Mutex
	current ExtensionGraph
}

// NewTransactionalGraphStore initializes the store with an initial active graph.
func NewTransactionalGraphStore(initial ExtensionGraph) *TransactionalGraphStore {
	return &TransactionalGraphStore{current: ExtensionGraph{Version: initial.Version, Nodes: slices.Clone(initial.Nodes)}}
}

// Current returns a copy of the active extension graph.
func (s *TransactionalGraphStore) Current() ExtensionGraph {
	s.mu.Lock()
	defer s.mu.Unlock()
	return ExtensionGraph{Version: s.current.Version, Nodes: slices.Clone(s.current.Nodes)}
}

// Swap validates candidate via activate; on failure the previous graph remains intact.
func (s *TransactionalGraphStore) Swap(candidate ExtensionGraph, activate func(ExtensionGraph) error) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	prev := ExtensionGraph{Version: s.current.Version, Nodes: slices.Clone(s.current.Nodes)}
	if activate != nil {
		if err := activate(candidate); err != nil {
			s.current = prev
			return err
		}
	}
	s.current = ExtensionGraph{Version: candidate.Version, Nodes: slices.Clone(candidate.Nodes)}
	return nil
}

// SessionGenerationPin enforces immutable standing generations for active sessions:
// blank sessions may recompose to targetGen, while sessions with output cannot switch.
type SessionGenerationPin struct {
	Generation     string
	ProducedOutput bool
}

// Recompose attempts to move the session to targetGen, refusing once output exists.
func (p *SessionGenerationPin) Recompose(targetGen string) error {
	if p == nil {
		return errors.New("guard: nil session generation pin")
	}
	if p.ProducedOutput && p.Generation != targetGen {
		return fmt.Errorf("guard: cannot switch active session from generation %q to %q after output", p.Generation, targetGen)
	}
	p.Generation = targetGen
	return nil
}
