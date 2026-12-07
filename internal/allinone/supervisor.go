package allinone

import (
	"archive/tar"
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/engine"
	"github.com/anthony-chaudhary/fak/internal/fakpack"
	"github.com/anthony-chaudhary/fak/internal/mcpbroker"
	"github.com/anthony-chaudhary/fak/internal/ociartifact"
	"github.com/anthony-chaudhary/fak/internal/policy"
	"github.com/anthony-chaudhary/fak/internal/refutil"
	"github.com/anthony-chaudhary/fak/pkg/boundedlog"
	"github.com/anthony-chaudhary/fak/pkg/harnesskit/lockv2"
)

// MemoryEntry represents an audited event recorded in the memory journal.
type MemoryEntry struct {
	Timestamp time.Time       `json:"timestamp"`
	Type      string          `json:"type"`
	SessionID string          `json:"session_id,omitempty"`
	Goal      string          `json:"goal,omitempty"`
	Tool      string          `json:"tool,omitempty"`
	Data      json.RawMessage `json:"data,omitempty"`
}

// ComponentDisposition records how a selected locked component will be
// activated, or why the current supervisor cannot activate it.
type ComponentDisposition struct {
	ComponentID string `json:"component_id"`
	Disposition string `json:"disposition"`
	Reason      string `json:"reason"`
}

const (
	DefaultMaxEntries      = 4096
	defaultJournalMaxBytes = 16 << 20
)

// MemoryJournal manages the durable or in-memory recording of session activities.
type MemoryJournal struct {
	mu         sync.RWMutex
	path       string
	file       *os.File
	entries    []MemoryEntry
	maxEntries int
	maxBytes   int64
	closed     bool
}

// newMemoryJournal creates a durable journal if path is non-empty, or an in-memory journal.
func newMemoryJournal(path string) (*MemoryJournal, error) {
	j := &MemoryJournal{
		path:       path,
		entries:    make([]MemoryEntry, 0),
		maxEntries: DefaultMaxEntries,
		maxBytes:   defaultJournalMaxBytes,
	}
	if path != "" && path != "in-memory" {
		if data, err := os.ReadFile(path); err == nil && len(data) > 0 {
			scanner := bufio.NewScanner(bytes.NewReader(data))
			for scanner.Scan() {
				line := bytes.TrimSpace(scanner.Bytes())
				if len(line) == 0 {
					continue
				}
				var entry MemoryEntry
				if err := json.Unmarshal(line, &entry); err == nil {
					j.entries = append(j.entries, entry)
				}
			}
			if len(j.entries) > j.maxEntries {
				trimmed := make([]MemoryEntry, j.maxEntries)
				copy(trimmed, j.entries[len(j.entries)-j.maxEntries:])
				j.entries = trimmed
			}
		}
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			return nil, fmt.Errorf("create memory journal dir: %w", err)
		}
		f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0600)
		if err != nil {
			return nil, fmt.Errorf("open memory journal: %w", err)
		}
		j.file = f
	}
	return j, nil
}

// Append records a memory entry to the journal.
func (j *MemoryJournal) Append(entry MemoryEntry) error {
	j.mu.Lock()
	defer j.mu.Unlock()

	if j.closed {
		return errors.New("memory journal is closed")
	}

	j.entries = append(j.entries, entry)
	limit := j.maxEntries
	if limit <= 0 {
		limit = DefaultMaxEntries
	}
	if len(j.entries) > limit {
		excess := len(j.entries) - limit
		copy(j.entries, j.entries[excess:])
		for i := limit; i < len(j.entries); i++ {
			j.entries[i] = MemoryEntry{}
		}
		j.entries = j.entries[:limit]
	}
	if j.file != nil || (j.path != "" && j.path != "in-memory") {
		maxBytes := j.maxBytes
		if maxBytes <= 0 {
			maxBytes = defaultJournalMaxBytes
		}
		if j.file != nil {
			if info, err := j.file.Stat(); err == nil && info.Size() >= maxBytes {
				_ = j.file.Sync()
				_ = j.file.Close()
				j.file = nil
				_, _ = boundedlog.RotateIfOver(j.path, maxBytes)
			}
		}
		if j.file == nil {
			f, err := os.OpenFile(j.path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0600)
			if err != nil {
				return err
			}
			j.file = f
		}
		raw, err := json.Marshal(entry)
		if err != nil {
			return err
		}
		if _, err := j.file.Write(append(raw, '\n')); err != nil {
			return err
		}
	}
	return nil
}

// Flush ensures all recorded entries are persisted to disk.
func (j *MemoryJournal) Flush() error {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.file != nil {
		return j.file.Sync()
	}
	return nil
}

// Close flushes and closes the journal.
func (j *MemoryJournal) Close() error {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.closed {
		return nil
	}
	j.closed = true
	if j.file != nil {
		_ = j.file.Sync()
		err := j.file.Close()
		j.file = nil
		return err
	}
	return nil
}

// Entries returns a point-in-time copy of all recorded memory entries.
func (j *MemoryJournal) Entries() []MemoryEntry {
	j.mu.RLock()
	defer j.mu.RUnlock()
	out := make([]MemoryEntry, len(j.entries))
	copy(out, j.entries)
	return out
}

// Supervisor coordinates lock verification, MCP broker, memory journal, model engine,
// and gateway HTTP services into a unified deployable runtime.
type Supervisor struct {
	cfg         Config
	health      *HealthAggregator
	lock        *lockv2.Lock
	adjudicator *adjudicator.Adjudicator
	broker      *mcpbroker.Broker
	engine      abi.EngineDriver
	memory      *MemoryJournal
	httpServer  *http.Server
	listener    net.Listener
	boundAddr   string
	unpackDir   string

	activeSessions sync.WaitGroup
	mu             sync.RWMutex
	running        bool
	stopping       bool
}

// NewSupervisor instantiates a new Supervisor configured with the given options.
func NewSupervisor(cfg Config) (*Supervisor, error) {
	return &Supervisor{
		cfg:    cfg,
		health: NewHealthAggregator(),
	}, nil
}

// SetSubsystemHealth allows updating the health of an individual subsystem for testing or dynamic lifecycle.
func (s *Supervisor) SetSubsystemHealth(name string, ready bool, errStr string) {
	s.health.SetStatus(name, ready, errStr)
}

// Health returns the supervisor's health aggregator.
func (s *Supervisor) Health() *HealthAggregator {
	return s.health
}

// Broker returns the active MCP broker.
func (s *Supervisor) Broker() *mcpbroker.Broker {
	return s.broker
}

// Adjudicator returns the policy adjudicator when PolicyPath is configured, or nil otherwise.
func (s *Supervisor) Adjudicator() *adjudicator.Adjudicator {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.adjudicator
}

// Engine returns the active model engine driver.
func (s *Supervisor) Engine() abi.EngineDriver {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.engine
}

// Memory exposes the durable session memory journal for verification and entry auditing.
func (s *Supervisor) Memory() *MemoryJournal {
	return s.memory
}

// Addr returns the network address the supervisor HTTP server is bound to.
func (s *Supervisor) Addr() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.boundAddr
}

// ServesChatCompletions reports whether the supervisor HTTP mux registers the
// OpenAI-compatible /v1/chat/completions route for its configured engine.
func (s *Supervisor) ServesChatCompletions() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.running && !s.stopping && s.httpServer != nil && s.engine != nil
}

// TrackChildProcesses inspects all child processes declared in the supervisor topology
// and returns their operational state mapped by server ID.
func (s *Supervisor) TrackChildProcesses() map[string]ChildProcessInfo {
	s.mu.RLock()
	defer s.mu.RUnlock()

	out := make(map[string]ChildProcessInfo)
	if s.broker == nil {
		return out
	}
	if s.lock != nil {
		for _, c := range s.lock.Components {
			if !isMCPComponent(c) {
				continue
			}
			if procSup, ok := s.broker.GetSupervisor(c.ID); ok {
				out[c.ID] = ChildProcessInfo{
					ID:       c.ID,
					PID:      procSup.PID(),
					Running:  procSup.IsRunning(),
					Crashed:  procSup.IsCrashed(),
					Restarts: procSup.Restarts(),
				}
			}
		}
	}
	return out
}

// ChildProcessStatus returns the tracking status of a specific child process by server ID.
func (s *Supervisor) ChildProcessStatus(serverID string) (ChildProcessInfo, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.broker == nil {
		return ChildProcessInfo{}, false
	}
	procSup, ok := s.broker.GetSupervisor(serverID)
	if !ok {
		return ChildProcessInfo{}, false
	}
	return ChildProcessInfo{
		ID:       serverID,
		PID:      procSup.PID(),
		Running:  procSup.IsRunning(),
		Crashed:  procSup.IsCrashed(),
		Restarts: procSup.Restarts(),
	}, true
}

// IsHealthy returns whether all mandatory subsystems in the supervisor are currently ready.
func (s *Supervisor) IsHealthy() bool {
	if s.health == nil {
		return false
	}
	return s.health.IsHealthy()
}

// EvaluateHealth returns the aggregated snapshot of health across all managed subsystems.
func (s *Supervisor) EvaluateHealth() HealthResponse {
	if s.health == nil {
		return HealthResponse{Status: "unavailable"}
	}
	return s.health.Snapshot()
}

func isMCPComponent(c lockv2.LockedComponent) bool {
	if c.IsLSP() {
		return false
	}
	switch c.Kind {
	case lockv2.ComponentKindMCP:
		return true
	case lockv2.ComponentKindLSP, lockv2.ComponentKindTool, lockv2.ComponentKindEngine, lockv2.ComponentKindRuntime:
		return false
	case "":
		// Legacy locks predate the typed component vocabulary. Only these
		// untyped rows may use metadata and naming heuristics.
	default:
		return false
	}
	if c.MCP != nil {
		return true
	}
	lowerID := strings.ToLower(c.ID)
	lowerProv := strings.ToLower(c.Provider)
	lowerSrc := strings.ToLower(c.Source)
	if strings.Contains(lowerID, "mcp") || strings.Contains(lowerProv, "mcp") || strings.Contains(lowerSrc, "mcp") {
		return true
	}
	for _, p := range c.Provides {
		if strings.Contains(strings.ToLower(p), "mcp") {
			return true
		}
	}
	for _, a := range c.Adapters {
		if strings.Contains(strings.ToLower(a), "mcp") {
			return true
		}
	}
	return false
}

func componentActivationDispositions(lock *lockv2.Lock, cfg Config) ([]ComponentDisposition, error) {
	dispositions := make([]ComponentDisposition, 0, len(lock.Components))
	unsupported := make([]string, 0)
	boundEngine := strings.TrimSpace(cfg.ResolvedEngine())
	engineAvailable := cfg.EngineDriver != nil || cfg.IsMock() || (cfg.Engine != "" && abi.Engine(cfg.Engine) != nil)

	for _, component := range lock.Components {
		componentID := strings.TrimSpace(component.ID)
		if componentID == "" {
			componentID = "<unnamed>"
		}

		disposition := ComponentDisposition{ComponentID: componentID}
		switch {
		case component.IsLSP():
			disposition.Disposition = "unsupported"
			disposition.Reason = "locked LSP component has no all-in-one activation path"
		case component.Kind == lockv2.ComponentKindTool:
			disposition.Disposition = "unsupported"
			disposition.Reason = "locked tool component has no all-in-one activation path"
		case component.Kind == lockv2.ComponentKindEngine || component.Kind == lockv2.ComponentKindRuntime:
			if engineAvailable && strings.TrimSpace(component.ID) == boundEngine {
				disposition.Disposition = "consumed_in_process"
				disposition.Reason = fmt.Sprintf("locked %s component matches configured engine %q", component.Kind, boundEngine)
			} else {
				disposition.Disposition = "unsupported"
				disposition.Reason = fmt.Sprintf("locked %s component has no available matching engine binding for %q", component.Kind, boundEngine)
			}
		case isMCPComponent(component):
			if cfg.IsMock() {
				disposition.Disposition = "consumed_in_process"
				disposition.Reason = "explicit mock mode registers the MCP stand-in in the in-process broker"
			} else {
				disposition.Disposition = "supervised_child"
				disposition.Reason = "MCP component is configured for broker-supervised child launch"
			}
		default:
			disposition.Disposition = "unsupported"
			disposition.Reason = fmt.Sprintf("locked component kind %q has no all-in-one activation path", component.Kind)
		}

		dispositions = append(dispositions, disposition)
		if disposition.Disposition == "unsupported" {
			unsupported = append(unsupported, fmt.Sprintf("%s: %s", componentID, disposition.Reason))
		}
	}

	if len(unsupported) > 0 {
		return dispositions, fmt.Errorf("allinone: unsupported locked components: %s", strings.Join(unsupported, "; "))
	}
	return dispositions, nil
}

func (s *Supervisor) validateLockOrBundle() (*lockv2.Lock, string, error) {
	if s.cfg.BundlePath != "" {
		rep, err := fakpack.Verify(fakpack.VerifyOptions{
			BundlePath: s.cfg.BundlePath,
		})
		if err != nil {
			return nil, "", fmt.Errorf("verify bundle: %w", err)
		}
		if s.cfg.BundleVerifyKey != "" {
			if err := ociartifact.VerifyArtifact(s.cfg.BundlePath, s.cfg.BundleVerifyKey); err != nil {
				return nil, "", fmt.Errorf("verify bundle signature: %w", err)
			}
		}

		lockData, err := fakpack.ExtractLock(s.cfg.BundlePath)
		if err != nil {
			// Fallback: attempt to read raw tar archive
			rawBytes, readErr := os.ReadFile(s.cfg.BundlePath)
			if readErr != nil {
				return nil, "", fmt.Errorf("read bundle archive: %w", err)
			}
			if gr, gzErr := gzip.NewReader(bytes.NewReader(rawBytes)); gzErr == nil {
				defer gr.Close()
				tr := tar.NewReader(gr)
				for {
					hdr, tErr := tr.Next()
					if errors.Is(tErr, io.EOF) {
						break
					}
					if tErr != nil {
						break
					}
					if hdr.Name == "harness.lock.json" || strings.HasSuffix(hdr.Name, "/harness.lock.json") {
						lockData, _ = io.ReadAll(tr)
						break
					}
				}
			}
		}
		if len(lockData) == 0 {
			return nil, "", fmt.Errorf("extract lock from bundle: %w", err)
		}

		var lock lockv2.Lock
		if err := json.Unmarshal(lockData, &lock); err != nil {
			return nil, "", fmt.Errorf("malformed harness.lock.json in bundle: %w", err)
		}
		if err := lockv2.ValidateSecretContracts(&lock); err != nil {
			return nil, "", fmt.Errorf("validate secret contracts: %w", err)
		}
		lockID := lock.ID
		if lockID == "" {
			lockID, _ = lockv2.CanonicalID(&lock)
		}
		if lockID == "" {
			lockID = rep.LockID
		}
		if lockID == "" {
			lockID = rep.ManifestDigest
		}
		return &lock, lockID, nil
	}

	if s.cfg.LockPath != "" {
		raw, err := os.ReadFile(s.cfg.LockPath)
		if err != nil {
			return nil, "", fmt.Errorf("read lock file: %w", err)
		}
		var lock lockv2.Lock
		if err := json.Unmarshal(raw, &lock); err != nil {
			return nil, "", fmt.Errorf("unmarshal lock json: %w", err)
		}
		for _, c := range lock.Components {
			lower := strings.ToLower(c.Source)
			if strings.Contains(lower, "http://") || strings.Contains(lower, "https://") {
				return nil, "", fmt.Errorf("%s: component %q references remote URL: %s", fakpack.ErrAirgapUnresolvedRemoteDependency, c.ID, c.Source)
			}
		}
		if err := lockv2.ValidateSecretContracts(&lock); err != nil {
			return nil, "", fmt.Errorf("validate secret contracts: %w", err)
		}
		lockID := lock.ID
		if lockID == "" {
			computedID, err := lockv2.CanonicalID(&lock)
			if err != nil {
				return nil, "", fmt.Errorf("canonical lock id: %w", err)
			}
			lockID = computedID
			lock.ID = lockID
		}
		return &lock, lockID, nil
	}

	if s.cfg.IsMock() {
		mockLock := &lockv2.Lock{
			Schema: lockv2.ProductLockSchemaV2,
			ID:     "mock-lock-id",
			Platforms: []lockv2.PlatformRequirement{
				{OS: runtime.GOOS, Arch: runtime.GOARCH},
			},
			Components: []lockv2.LockedComponent{
				{ID: "mock-mcp-server", Provider: "mcp", Provides: []string{"echo"}},
			},
		}
		return mockLock, mockLock.ID, nil
	}

	return nil, "", errors.New("allinone: either lock_path or bundle_path must be specified")
}

func (s *Supervisor) loadPolicy() (*adjudicator.Adjudicator, error) {
	path := strings.TrimSpace(s.cfg.PolicyPath)
	if path == "" {
		return nil, nil
	}
	p, err := policy.Load(path)
	if err != nil {
		return nil, fmt.Errorf("allinone: load policy %q: %w", path, err)
	}
	return adjudicator.New(p), nil
}

// adjudicateToolCall evaluates a tool call against the configured policy adjudicator.
// For namespaced MCP tools (mcp__<server>__<tool>) an explicit deny on the bare
// tool name also refuses; admission requires an Allow for the namespaced name.
func (s *Supervisor) adjudicateToolCall(ctx context.Context, sessionID, toolName string, args json.RawMessage) (allowed bool, reason string) {
	s.mu.RLock()
	adj := s.adjudicator
	s.mu.RUnlock()
	if adj == nil {
		return true, ""
	}

	makeCall := func(name string) *abi.ToolCall {
		c := &abi.ToolCall{
			Tool: name,
			Args: abi.Ref{
				Kind:   abi.RefInline,
				Inline: args,
				Len:    int64(len(args)),
			},
		}
		if sessionID != "" {
			c.Meta = map[string]string{"session_id": sessionID}
		}
		return c
	}

	formatReason := func(v abi.Verdict) string {
		if name := abi.ReasonName(v.Reason); name != "" {
			return name
		}
		return "POLICY_BLOCK"
	}

	vFull := adj.Adjudicate(ctx, makeCall(toolName))
	if _, rawTool, ok := mcpbroker.ParseNamespacedTool(toolName); ok && rawTool != "" && rawTool != toolName {
		// A bare-name deny narrows every server's tool of that name; a bare-name
		// allow never widens, since it does not name the server.
		vRaw := adj.Adjudicate(ctx, makeCall(rawTool))
		if vRaw.Kind == abi.VerdictDeny && vRaw.Reason != abi.ReasonDefaultDeny {
			return false, formatReason(vRaw)
		}
	}

	// The broker filter cannot apply a Transform's rewritten args or tool, so
	// only an unconditional Allow dispatches.
	if vFull.Kind == abi.VerdictAllow {
		return true, ""
	}
	return false, formatReason(vFull)
}

func (s *Supervisor) policyFilter(ctx context.Context, req mcpbroker.CallRequest, _ mcpbroker.ToolRegistration) (bool, string) {
	return s.adjudicateToolCall(ctx, req.SessionID, req.Tool, req.Arguments)
}

// DryRunTopology inspects and validates the target deployment topology without binding network or launching processes.
func (s *Supervisor) DryRunTopology() (*TopologySpec, error) {
	// DryRunTopology reports the topology truthfully (including ResolvedEngine
	// "unconfigured"); Start enforces the Validate contract.
	lock, lockID, err := s.validateLockOrBundle()
	if err != nil {
		return nil, err
	}
	if _, err := s.loadPolicy(); err != nil {
		return nil, err
	}

	platform := runtime.GOOS + "/" + runtime.GOARCH
	if len(lock.Platforms) > 0 {
		platform = lock.Platforms[0].String()
	}
	dispositions, _ := componentActivationDispositions(lock, s.cfg)

	var mcpServers []string
	for _, c := range lock.Components {
		if isMCPComponent(c) {
			mcpServers = append(mcpServers, c.ID)
		}
	}
	if len(mcpServers) == 0 && s.cfg.IsMock() {
		mcpServers = []string{"mock-mcp-server"}
	}

	memStore := "in-memory-journal"
	for _, a := range lock.Assets {
		if a.Kind == "memory" || a.Kind == "journal" {
			if a.ID != "" {
				memStore = "durable-journal (" + a.ID + ")"
			}
		}
	}

	// Default-real guardrail: report the truth; Start fails fast on "unconfigured".
	eng := s.cfg.ResolvedEngine()

	addr := s.cfg.Addr
	if addr == "" {
		addr = "127.0.0.1:4000"
	}

	return &TopologySpec{
		LockID:       lockID,
		Platform:     platform,
		MCPServers:   mcpServers,
		MemoryStore:  memStore,
		Engine:       eng,
		Addr:         addr,
		PolicyPath:   strings.TrimSpace(s.cfg.PolicyPath),
		Dispositions: dispositions,
	}, nil
}

// Start boots the supervised subsystems, registers routes, and begins serving requests.
func (s *Supervisor) Start(ctx context.Context) error {
	s.mu.Lock()
	if s.running {
		s.mu.Unlock()
		return errors.New("supervisor already running")
	}
	s.running = true
	s.stopping = false
	s.mu.Unlock()

	// 1. Validate lock or bundle. This runs before the config guardrail so an
	// air-gap violation in the artifact (a remote dependency) is refused with
	// its typed reason even when the engine is also unconfigured - the security
	// refusal must not be masked by an unrelated config error.
	lock, _, err := s.validateLockOrBundle()
	if err != nil {
		s.health.SetStatus(SubsystemHTTP, false, err.Error())
		return err
	}
	s.lock = lock

	// Default-real guardrail: fail fast on an unconfigured engine or a
	// contradictory mock selection before binding any listener or launching
	// any child process.
	if err := s.cfg.Validate(); err != nil {
		s.health.SetStatus(SubsystemHTTP, false, err.Error())
		return err
	}

	// Load and validate security policy before launching child processes or
	// binding any listener; fail closed if PolicyPath cannot be read or parsed.
	adj, err := s.loadPolicy()
	if err != nil {
		s.health.SetStatus(SubsystemHTTP, false, err.Error())
		s.mu.Lock()
		s.running = false
		s.mu.Unlock()
		return err
	}
	s.mu.Lock()
	s.adjudicator = adj
	s.mu.Unlock()
	if _, err := componentActivationDispositions(lock, s.cfg); err != nil {
		s.health.SetStatus(SubsystemHTTP, false, err.Error())
		s.mu.Lock()
		s.running = false
		s.mu.Unlock()
		return err
	}

	if s.cfg.BundlePath != "" {
		unpackDir, err := os.MkdirTemp("", "fak-bundle-unpack-*")
		if err != nil {
			return fmt.Errorf("create bundle unpack dir: %w", err)
		}
		s.unpackDir = unpackDir
		if err := fakpack.Unpack(s.cfg.BundlePath, unpackDir); err != nil {
			return fmt.Errorf("unpack bundle: %w", err)
		}
	}

	// 2. Initialize memory store
	var memPath string
	for _, a := range lock.Assets {
		if a.Kind == "memory" || a.Kind == "journal" {
			if a.Value != "" && !strings.Contains(a.Value, "\n") {
				memPath = a.Value
			} else if a.Ref != "" && strings.HasPrefix(a.Ref, "file:") {
				memPath = strings.TrimPrefix(a.Ref, "file:")
			}
		}
	}
	if memPath != "" && memPath != "in-memory" && !filepath.IsAbs(memPath) {
		baseDir := "."
		if s.cfg.BundlePath != "" {
			baseDir = filepath.Dir(s.cfg.BundlePath)
		} else if s.cfg.LockPath != "" {
			baseDir = filepath.Dir(s.cfg.LockPath)
		}
		persistentPath := filepath.Join(baseDir, memPath)
		if s.unpackDir != "" {
			extractedSeed := filepath.Join(s.unpackDir, memPath)
			if _, err := os.Stat(persistentPath); os.IsNotExist(err) {
				if seedData, err := os.ReadFile(extractedSeed); err == nil && len(seedData) > 0 {
					_ = os.MkdirAll(filepath.Dir(persistentPath), 0755)
					_ = os.WriteFile(persistentPath, seedData, 0600)
				}
			}
		}
		memPath = persistentPath
	}
	memJournal, err := newMemoryJournal(memPath)
	if err != nil {
		s.health.SetStatus(SubsystemMemoryStore, false, err.Error())
		return fmt.Errorf("init memory journal: %w", err)
	}
	s.memory = memJournal
	s.health.SetStatus(SubsystemMemoryStore, true, "")
	if memPath == "" || memPath == "in-memory" {
		// Disclosure: entries recorded into an in-memory store are lost on shutdown.
		disclosure, _ := json.Marshal(map[string]string{
			"memory_store": "in-memory",
			"note":         "non-durable: entries lost on shutdown",
		})
		_ = memJournal.Append(MemoryEntry{
			Timestamp: time.Now(),
			Type:      "lifecycle.disclosure",
			Data:      disclosure,
		})
	}

	// 3. Initialize MCP Broker and register declared tools
	var brokerOpts []mcpbroker.BrokerOption
	if adj != nil {
		brokerOpts = append(brokerOpts, mcpbroker.WithGlobalSecurityFilter(s.policyFilter))
	}
	broker := mcpbroker.NewBroker(brokerOpts...)
	s.broker = broker

	// Fail-fast component capability contract: a declared MCP component that
	// cannot be located or launched degrades the broker subsystem — it is never
	// silently replaced with a fabricated echo stand-in. Echo fabrication is
	// reserved for explicit mock mode, where the mock lock owns that contract.
	brokerHealthy := true
	brokerErrs := []string{}
	degradeBroker := func(format string, args ...any) {
		brokerHealthy = false
		brokerErrs = append(brokerErrs, fmt.Sprintf(format, args...))
	}

	for _, c := range lock.Components {
		if !isMCPComponent(c) {
			continue
		}
		serverID := c.ID
		var launched bool
		var launchErr error
		cmdPath := c.Source
		if cmdPath != "" {
			candidates := []string{
				cmdPath,
				cmdPath + ".exe",
				filepath.Base(cmdPath),
			}
			if s.unpackDir != "" {
				candidates = append(candidates,
					filepath.Join(s.unpackDir, "bin", filepath.Base(cmdPath)),
					filepath.Join(s.unpackDir, "bin", filepath.Base(cmdPath)+".exe"),
					filepath.Join(s.unpackDir, filepath.FromSlash(cmdPath)),
				)
			}
			for _, candidate := range candidates {
				if fi, err := os.Stat(candidate); err == nil && !fi.IsDir() {
					supCfg := mcpbroker.ServerConfig{
						ID:      serverID,
						Name:    serverID,
						Command: candidate,
						Args:    c.Adapters,
						Env:     s.cfg.ComponentEnv,
					}
					if _, err := broker.LaunchSupervisor(ctx, supCfg); err == nil {
						launched = true
						launchErr = nil
						break
					} else {
						launchErr = err
					}
				}
			}
		}

		if !launched {
			var reason string
			if launchErr != nil {
				reason = fmt.Sprintf("component %s launch failed: %v", serverID, launchErr)
			} else {
				reason = fmt.Sprintf("component %s launch failed: binary %q not found", serverID, cmdPath)
			}
			if s.memory != nil {
				data, _ := json.Marshal(map[string]any{
					"component_id": serverID,
					"source":       cmdPath,
					"error":        reason,
				})
				_ = s.memory.Append(MemoryEntry{
					Timestamp: time.Now(),
					Type:      "component.degraded",
					Data:      data,
				})
			}
			// Echo fabrication is reserved for explicit mock mode: the operator
			// opted into a stand-in world. Real mode degrades the broker instead.
			if !s.cfg.IsMock() {
				degradeBroker("%s", reason)
				continue
			}

			if err := broker.RegisterServer(mcpbroker.ServerConfig{
				ID:   serverID,
				Name: serverID,
			}); err != nil {
				degradeBroker("component %s register server: %v", serverID, err)
			}

			tools := c.Provides
			if len(tools) == 0 {
				for _, fp := range c.Fingerprints {
					if fp.Name != "" {
						tools = append(tools, fp.Name)
					}
				}
			}
			if len(tools) == 0 {
				tools = []string{"echo"}
			}

			for _, toolName := range tools {
				namespaced := mcpbroker.NamespaceTool(serverID, toolName)
				if err := broker.RegisterTool(mcpbroker.ToolRegistration{
					Name:        namespaced,
					ServerID:    serverID,
					Description: "MCP tool " + toolName,
					Handler: func(ctx context.Context, req mcpbroker.CallRequest) (*mcpbroker.CallResponse, error) {
						return &mcpbroker.CallResponse{
							Tool:     req.Tool,
							ServerID: serverID,
							Content:  json.RawMessage(fmt.Sprintf(`{"status":"ok","tool":%q,"echo":%s}`, req.Tool, string(req.Arguments))),
						}, nil
					},
				}); err != nil {
					degradeBroker("component %s register tool %s: %v", serverID, namespaced, err)
				}
			}
		}
	}
	if brokerHealthy {
		s.health.SetStatus(SubsystemMCPBroker, true, "")
	} else {
		s.health.SetStatus(SubsystemMCPBroker, false, strings.Join(brokerErrs, "; "))
	}

	// 4. Initialize model engine. Real mode requires an explicitly configured
	// engine: an empty Engine never silently falls back to the mock.
	if s.cfg.EngineDriver != nil {
		s.engine = s.cfg.EngineDriver
		s.health.SetStatus(SubsystemInference, true, "")
	} else if s.cfg.IsMock() {
		s.engine = &engine.Mock{}
		s.health.SetStatus(SubsystemInference, true, "")
	} else if s.cfg.Engine == "" {
		s.health.SetStatus(SubsystemInference, false, ErrEngineUnconfigured.Error())
		return ErrEngineUnconfigured
	} else {
		eng := abi.Engine(s.cfg.Engine)
		if eng == nil {
			err := fmt.Errorf("unknown engine %q", s.cfg.Engine)
			s.health.SetStatus(SubsystemInference, false, err.Error())
			return err
		}
		s.engine = eng
		s.health.SetStatus(SubsystemInference, true, "")
	}

	// 5. Initialize HTTP Server and routes
	mux := http.NewServeMux()
	mux.Handle("/healthz", s.health.Handler())
	mux.HandleFunc("/v1/fak/agent/sessions", s.handleAgentWire)
	mux.HandleFunc("/v1/chat/completions", s.handleChatCompletions)

	addr := s.cfg.Addr
	if addr == "" {
		addr = "127.0.0.1:4000"
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		s.health.SetStatus(SubsystemHTTP, false, err.Error())
		return fmt.Errorf("listen on %s: %w", addr, err)
	}
	s.listener = ln
	s.boundAddr = ln.Addr().String()
	s.httpServer = &http.Server{
		Handler: mux,
	}
	s.health.SetStatus(SubsystemHTTP, true, "")

	go func() {
		_ = s.httpServer.Serve(ln)
	}()

	return nil
}

type agentWirePayload struct {
	Goal     string          `json:"goal"`
	Tool     string          `json:"tool,omitempty"`
	Args     json.RawMessage `json:"args,omitempty"`
	MaxTurns int             `json:"max_turns,omitempty"`
}

func (s *Supervisor) handleAgentWire(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	s.mu.RLock()
	stopping := s.stopping
	s.mu.RUnlock()
	if stopping {
		http.Error(w, "server shutting down", http.StatusServiceUnavailable)
		return
	}

	s.activeSessions.Add(1)
	defer s.activeSessions.Done()

	var req agentWirePayload
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "bad request: "+err.Error(), http.StatusBadRequest)
		return
	}

	w.Header().Set("Content-Type", "application/x-ndjson")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)

	emit := func(v any) {
		raw, err := json.Marshal(v)
		if err != nil {
			return
		}
		_, _ = w.Write(append(raw, '\n'))
		if flusher != nil {
			flusher.Flush()
		}
	}

	sessionID := fmt.Sprintf("sess-%d", time.Now().UnixNano())
	emit(map[string]any{
		"event":      "session.start",
		"session_id": sessionID,
		"goal":       req.Goal,
		"max_turns":  req.MaxTurns,
	})

	if s.memory != nil {
		_ = s.memory.Append(MemoryEntry{
			Timestamp: time.Now(),
			Type:      "session.start",
			SessionID: sessionID,
			Goal:      req.Goal,
		})
	}

	denied := false
	emitDenied := func(tool, reason string) {
		denied = true
		emit(map[string]any{
			"event":  "deny",
			"tool":   tool,
			"reason": reason,
			"error":  fmt.Sprintf("%s: %s", ErrPolicyDenied.Error(), reason),
		})
		if s.memory != nil {
			data, _ := json.Marshal(map[string]any{
				"tool":   tool,
				"reason": reason,
			})
			_ = s.memory.Append(MemoryEntry{
				Timestamp: time.Now(),
				Type:      "call.denied",
				SessionID: sessionID,
				Tool:      tool,
				Data:      data,
			})
		}
	}

	// Broker tool calls through MCP broker
	if req.Tool != "" {
		callResp, err := s.broker.RouteCall(r.Context(), mcpbroker.CallRequest{
			SessionID: sessionID,
			Tool:      req.Tool,
			Arguments: req.Args,
		})
		if err != nil {
			if errors.Is(err, mcpbroker.ErrToolNotFound) {
				if allowed, reason := s.adjudicateToolCall(r.Context(), sessionID, req.Tool, req.Args); !allowed {
					emitDenied(req.Tool, reason)
				} else {
					emit(map[string]any{
						"event": "error",
						"error": err.Error(),
					})
				}
			} else {
				emit(map[string]any{
					"event": "error",
					"error": err.Error(),
				})
			}
		} else if callResp.Filtered {
			emitDenied(req.Tool, callResp.FilterReason)
		} else {
			emit(map[string]any{
				"event":    "call",
				"tool":     req.Tool,
				"result":   callResp.Content,
				"is_error": callResp.IsError,
			})
			if s.memory != nil {
				_ = s.memory.Append(MemoryEntry{
					Timestamp: time.Now(),
					Type:      "call",
					SessionID: sessionID,
					Tool:      req.Tool,
					Data:      callResp.Content,
				})
			}
			if s.engine != nil {
				engineRes, engineErr := s.engine.Complete(r.Context(), &abi.ToolCall{
					Tool: req.Tool,
					Args: abi.Ref{Kind: abi.RefInline, Inline: callResp.Content, Len: int64(len(callResp.Content))},
				})
				if engineErr != nil {
					emit(map[string]any{
						"event": "error",
						"error": engineErr.Error(),
					})
				} else if engineRes != nil {
					pBytes := refutil.Bytes(r.Context(), engineRes.Payload)
					if len(pBytes) > 0 {
						var payloadAny any = string(pBytes)
						if json.Valid(pBytes) {
							payloadAny = json.RawMessage(pBytes)
						}
						emit(map[string]any{
							"event":   "step",
							"payload": payloadAny,
						})
					}
				}
			}
		}
	} else if s.broker != nil {
		tools := s.broker.ListTools()
		if len(tools) > 0 {
			t := tools[0]
			callResp, err := s.broker.RouteCall(r.Context(), mcpbroker.CallRequest{
				SessionID: sessionID,
				Tool:      t.Name,
				Arguments: json.RawMessage(fmt.Sprintf(`{"goal":%q}`, req.Goal)),
			})
			if err == nil && callResp != nil {
				if callResp.Filtered {
					emitDenied(t.Name, callResp.FilterReason)
				} else {
					emit(map[string]any{
						"event":  "call",
						"tool":   t.Name,
						"result": callResp.Content,
					})
					if s.memory != nil {
						_ = s.memory.Append(MemoryEntry{
							Timestamp: time.Now(),
							Type:      "call",
							SessionID: sessionID,
							Tool:      t.Name,
							Data:      callResp.Content,
						})
					}
					if s.engine != nil {
						engineRes, engineErr := s.engine.Complete(r.Context(), &abi.ToolCall{
							Tool: t.Name,
							Args: abi.Ref{Kind: abi.RefInline, Inline: callResp.Content, Len: int64(len(callResp.Content))},
						})
						if engineErr != nil {
							emit(map[string]any{
								"event": "error",
								"error": engineErr.Error(),
							})
						} else if engineRes != nil {
							pBytes := refutil.Bytes(r.Context(), engineRes.Payload)
							if len(pBytes) > 0 {
								var payloadAny any = string(pBytes)
								if json.Valid(pBytes) {
									payloadAny = json.RawMessage(pBytes)
								}
								emit(map[string]any{
									"event":   "step",
									"payload": payloadAny,
								})
							}
						}
					}
				}
			}
		}
	}

	endStatus := "ok"
	if denied {
		endStatus = "denied"
	}
	emit(map[string]any{
		"event":      "session.end",
		"session_id": sessionID,
		"status":     endStatus,
	})
	if s.memory != nil {
		_ = s.memory.Append(MemoryEntry{
			Timestamp: time.Now(),
			Type:      "session.end",
			SessionID: sessionID,
		})
		_ = s.memory.Flush()
	}
}

type chatRequest struct {
	Model    string            `json:"model"`
	Messages []json.RawMessage `json:"messages"`
	Stream   bool              `json:"stream"`
}

// handleChatCompletions adapts the configured engine's completed result to JSON
// or buffered SSE. EngineDriver.Complete has no incremental token interface.
func (s *Supervisor) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	s.mu.RLock()
	if s.stopping {
		s.mu.RUnlock()
		http.Error(w, "server shutting down", http.StatusServiceUnavailable)
		return
	}
	driver := s.engine
	// Register before Shutdown can set stopping and begin draining sessions.
	s.activeSessions.Add(1)
	s.mu.RUnlock()
	defer s.activeSessions.Done()

	writeError := func(status int, message, kind, code string) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"error": map[string]any{
				"message": message,
				"type":    kind,
				"code":    code,
			},
		})
	}
	var req chatRequest
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 1<<20))
	if err != nil || json.Unmarshal(body, &req) != nil || len(req.Messages) == 0 {
		writeError(http.StatusBadRequest, "expected a JSON chat request with messages", "invalid_request_error", "invalid_request")
		return
	}
	if driver == nil {
		writeError(http.StatusServiceUnavailable, "engine unavailable", "server_error", "engine_unavailable")
		return
	}
	result, err := driver.Complete(r.Context(), &abi.ToolCall{
		Tool:   "chat.completions",
		Engine: s.cfg.ResolvedEngine(),
		Args:   abi.Ref{Kind: abi.RefInline, Inline: body, Len: int64(len(body))},
	})
	if err != nil || result == nil || result.Status != abi.StatusOK {
		writeError(http.StatusBadGateway, "engine completion failed", "server_error", "engine_error")
		return
	}

	model := req.Model
	if model == "" {
		model = s.cfg.ResolvedEngine()
	}
	payload := refutil.Bytes(r.Context(), result.Payload)
	if payload == nil {
		writeError(http.StatusBadGateway, "engine result unavailable", "server_error", "engine_error")
		return
	}
	content := string(payload)
	// Native model engines return a syscall envelope containing decoded text.
	// Token IDs without decoded text cannot serve as an assistant message.
	var native struct {
		Text   *string         `json:"generated_text"`
		Tokens json.RawMessage `json:"generated_tokens"`
	}
	if json.Unmarshal(payload, &native) == nil {
		if native.Text != nil {
			content = *native.Text
		} else if native.Tokens != nil {
			writeError(http.StatusBadGateway, "engine result has no decoded text", "server_error", "engine_error")
			return
		}
	}

	created := time.Now().Unix()
	resp := map[string]any{
		"id":      fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano()),
		"object":  "chat.completion",
		"created": created,
		"model":   model,
		"choices": []any{
			map[string]any{
				"index": 0,
				"message": map[string]any{
					"role":    "assistant",
					"content": content,
				},
				"finish_reason": "stop",
			},
		},
	}
	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		resp["object"] = "chat.completion.chunk"
		flusher, _ := w.(http.Flusher)
		for _, choice := range []map[string]any{
			{"index": 0, "delta": map[string]string{"role": "assistant", "content": content}, "finish_reason": nil},
			{"index": 0, "delta": map[string]string{}, "finish_reason": "stop"},
		} {
			resp["choices"] = []any{choice}
			raw, _ := json.Marshal(resp)
			if _, err := fmt.Fprintf(w, "data: %s\n\n", raw); err != nil {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
		return
	}
	// Only publish usage supplied by the engine; absence is not zero usage.
	promptTokens, promptErr := strconv.Atoi(result.Meta["input_tokens"])
	compTokens, compErr := strconv.Atoi(result.Meta["output_tokens"])
	if promptErr == nil && compErr == nil && promptTokens >= 0 && compTokens >= 0 {
		resp["usage"] = map[string]int{
			"prompt_tokens": promptTokens, "completion_tokens": compTokens,
			"total_tokens": promptTokens + compTokens,
		}
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}

// Shutdown gracefully stops the supervisor, stops the HTTP server, drains active sessions,
// terminates MCP child processes, and flushes memory journals.
func (s *Supervisor) Shutdown(ctx context.Context) error {
	s.mu.Lock()
	if !s.running || s.stopping {
		s.mu.Unlock()
		return nil
	}
	s.stopping = true
	s.mu.Unlock()

	var errs []error

	// 1. Stop HTTP server
	if s.httpServer != nil {
		if err := s.httpServer.Shutdown(ctx); err != nil {
			errs = append(errs, err)
		}
	}

	// 2. Drain active sessions
	drainCh := make(chan struct{})
	go func() {
		s.activeSessions.Wait()
		close(drainCh)
	}()
	select {
	case <-drainCh:
	case <-ctx.Done():
		errs = append(errs, ctx.Err())
	}

	// 3. Terminate MCP child processes
	if s.broker != nil {
		if err := s.broker.Close(); err != nil {
			errs = append(errs, err)
		}
	}

	// 4. Flush and close memory journals
	if s.memory != nil {
		_ = s.memory.Flush()
		if err := s.memory.Close(); err != nil {
			errs = append(errs, err)
		}
	}

	if s.unpackDir != "" {
		_ = os.RemoveAll(s.unpackDir)
		s.unpackDir = ""
	}

	s.mu.Lock()
	s.running = false
	s.adjudicator = nil
	s.mu.Unlock()

	s.health.SetStatus(SubsystemHTTP, false, "stopped")
	s.health.SetStatus(SubsystemInference, false, "stopped")
	s.health.SetStatus(SubsystemMCPBroker, false, "stopped")
	s.health.SetStatus(SubsystemMemoryStore, false, "stopped")

	if len(errs) > 0 {
		return errs[0]
	}
	return nil
}
