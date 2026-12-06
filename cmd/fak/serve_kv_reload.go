package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/journal"
)

type kvSessionRestorer interface {
	RestorePriorSessions(ctx context.Context, opts agent.PriorSessionReloadOptions) (agent.PriorSessionReloadReport, error)
}

type kvConversationDrainer interface {
	DrainConversationState(timeout time.Duration) (published, cancelled int)
}

type kvReloadConfig struct {
	ReloadSessions    bool
	ReloadSessionsMax int
	PromptSetPath     string
	Workspace         string
	HotReload         bool
	HotReloadInterval time.Duration
	DefaultTenant     string
}

type kvReloadController struct {
	warmer   agent.WarmPromptSetWarmer
	restorer kvSessionRestorer
	cfg      kvReloadConfig
	log      io.Writer

	reloadMu sync.Mutex
	logMu    sync.Mutex

	mu             sync.Mutex
	activeSeq      uint64
	activeCancel   context.CancelFunc
	lastSig        string
	lastAgentsHash string
	prevIdentities map[string]string
	status         gateway.KVReloadStatus
	onEvent        func(gateway.WatcherEvent)
}

func (c *kvReloadController) SetEventSink(fn func(gateway.WatcherEvent)) {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.onEvent = fn
	c.mu.Unlock()
}

func (c *kvReloadController) emitEvent(ev gateway.WatcherEvent) {
	if c == nil {
		return
	}
	c.mu.Lock()
	fn := c.onEvent
	c.mu.Unlock()
	if fn != nil {
		fn(ev)
	}
}

func resolveKVReloadConfig(sf *serveFlags, getenv func(string) string) kvReloadConfig {
	cfg := kvReloadConfig{
		ReloadSessions:    true,
		ReloadSessionsMax: 4,
		HotReload:         true,
		HotReloadInterval: 5 * time.Second,
		DefaultTenant:     serveAgentWarmWorkspaceTenant,
	}
	if sf == nil {
		return cfg
	}
	if sf.kvReloadSessions != nil {
		cfg.ReloadSessions = *sf.kvReloadSessions
	}
	if !sf.isExplicitFlag("kv-reload-sessions") {
		if v := strings.TrimSpace(getenv("FAK_KV_RELOAD_SESSIONS")); v != "" {
			cfg.ReloadSessions = parseBoolEnvDefault(v, cfg.ReloadSessions)
		}
	}
	if sf.kvReloadSessionsMax != nil && *sf.kvReloadSessionsMax > 0 {
		cfg.ReloadSessionsMax = *sf.kvReloadSessionsMax
	}
	if sf.kvPromptSet != nil {
		cfg.PromptSetPath = strings.TrimSpace(*sf.kvPromptSet)
	}
	if cfg.PromptSetPath == "" {
		cfg.PromptSetPath = strings.TrimSpace(getenv("FAK_KV_PROMPT_SET"))
	}
	if sf.nativeCodeWorkspace != nil {
		cfg.Workspace = strings.TrimSpace(*sf.nativeCodeWorkspace)
	}
	if sf.kvHotReload != nil {
		cfg.HotReload = *sf.kvHotReload
	}
	if !sf.isExplicitFlag("kv-hot-reload") {
		if v := strings.TrimSpace(getenv("FAK_KV_HOT_RELOAD")); v != "" {
			cfg.HotReload = parseBoolEnvDefault(v, cfg.HotReload)
		}
	}
	if sf.kvHotReloadInterval != nil && *sf.kvHotReloadInterval > 0 {
		cfg.HotReloadInterval = *sf.kvHotReloadInterval
	}
	return cfg
}

func parseBoolEnvDefault(raw string, def bool) bool {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "1", "true", "yes", "on", "enabled":
		return true
	case "0", "false", "no", "off", "disabled":
		return false
	default:
		return def
	}
}

func newKVReloadController(planner any, cfg kvReloadConfig, log io.Writer) *kvReloadController {
	warmer, _ := planner.(agent.WarmPromptSetWarmer)
	restorer, _ := planner.(kvSessionRestorer)
	if cfg.HotReloadInterval <= 0 {
		cfg.HotReloadInterval = 5 * time.Second
	}
	if cfg.ReloadSessionsMax <= 0 {
		cfg.ReloadSessionsMax = 4
	}
	if strings.TrimSpace(cfg.DefaultTenant) == "" {
		cfg.DefaultTenant = serveAgentWarmWorkspaceTenant
	}
	configured := warmer != nil || restorer != nil
	return &kvReloadController{
		warmer:         warmer,
		restorer:       restorer,
		cfg:            cfg,
		log:            log,
		prevIdentities: make(map[string]string),
		status: gateway.KVReloadStatus{
			Configured:    configured,
			PromptSetPath: cfg.PromptSetPath,
		},
	}
}

func (c *kvReloadController) Status() gateway.KVReloadStatus {
	if c == nil {
		return gateway.KVReloadStatus{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.status
}

func (c *kvReloadController) RunStartup(ctx context.Context) {
	if c == nil || (!c.cfg.ReloadSessions && c.cfg.PromptSetPath == "") {
		return
	}
	mode := "all"
	if !c.cfg.ReloadSessions {
		mode = "prompt_set"
	} else if c.cfg.PromptSetPath == "" {
		mode = "sessions"
	}
	_, _ = c.Reload(ctx, gateway.KVReloadRequest{Mode: mode})
}

func (c *kvReloadController) RunWatcher(ctx context.Context) {
	if c == nil || !c.cfg.HotReload {
		return
	}
	t := time.NewTicker(c.cfg.HotReloadInterval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			c.pollOnce(ctx)
		}
	}
}

func (c *kvReloadController) pollOnce(ctx context.Context) {
	c.mu.Lock()
	promptPath := c.cfg.PromptSetPath
	workspace := c.cfg.Workspace
	lastSig := c.lastSig
	lastAgents := c.lastAgentsHash
	c.mu.Unlock()

	if promptPath != "" {
		set, err := agent.LoadKVPromptSet(promptPath)
		if err != nil {
			c.recordReject(promptPath, err)
			return
		}
		if set.Signature != lastSig {
			_, _ = c.Reload(ctx, gateway.KVReloadRequest{Mode: "prompt_set", PromptSetPath: promptPath})
		}
	}
	if workspace != "" {
		agentsPath := filepath.Join(workspace, "AGENTS.md")
		if b, err := os.ReadFile(agentsPath); err == nil && len(b) > 0 {
			h := kvReloadSHA256Hex(b)
			if lastAgents == "" {
				c.mu.Lock()
				if c.lastAgentsHash == "" {
					c.lastAgentsHash = h
				}
				c.mu.Unlock()
				return
			}
			if h != lastAgents {
				entry := gateway.KVReloadEntry{
					ID:                  "workspace-agents",
					Tenant:              c.cfg.DefaultTenant,
					Instructions:        string(b),
					IncludeDefaultTools: true,
				}
				if _, err := c.Reload(ctx, gateway.KVReloadRequest{Mode: "prompt_set", Entries: []gateway.KVReloadEntry{entry}}); err == nil {
					c.mu.Lock()
					c.lastAgentsHash = h
					c.mu.Unlock()
				}
			}
		}
	}
}

func (c *kvReloadController) logf(format string, args ...any) {
	if c == nil || c.log == nil {
		return
	}
	c.logMu.Lock()
	fmt.Fprintf(c.log, format, args...)
	c.logMu.Unlock()
}

func (c *kvReloadController) isSuperseded(seq uint64) bool {
	c.mu.Lock()
	superseded := seq != c.activeSeq
	c.mu.Unlock()
	return superseded
}

func (c *kvReloadController) failReload(seq uint64, promptPath string, err error) (gateway.KVReloadStatus, error) {
	if !c.isSuperseded(seq) {
		c.recordReject(promptPath, err)
	}
	return c.Status(), err
}

func (c *kvReloadController) Reload(ctx context.Context, req gateway.KVReloadRequest) (gateway.KVReloadStatus, error) {
	if c == nil {
		return gateway.KVReloadStatus{}, errors.New("kv reload: controller unavailable")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	mode := strings.ToLower(strings.TrimSpace(req.Mode))
	if mode == "" {
		mode = "all"
	}
	if mode != "all" && mode != "sessions" && mode != "prompt_set" {
		err := fmt.Errorf("kv reload: unsupported mode %q", req.Mode)
		c.recordReject(req.PromptSetPath, err)
		return c.Status(), err
	}

	c.mu.Lock()
	c.activeSeq++
	mySeq := c.activeSeq
	if c.activeCancel != nil {
		c.activeCancel()
	}
	runCtx, cancel := context.WithCancel(ctx)
	c.activeCancel = cancel
	c.mu.Unlock()
	defer func() {
		cancel()
		c.mu.Lock()
		if c.activeSeq == mySeq {
			c.activeCancel = nil
		}
		c.mu.Unlock()
	}()

	c.reloadMu.Lock()
	defer c.reloadMu.Unlock()

	c.mu.Lock()
	superseded := mySeq != c.activeSeq
	promptPath := strings.TrimSpace(req.PromptSetPath)
	if promptPath == "" {
		promptPath = c.cfg.PromptSetPath
	}
	prevIDs := make(map[string]string, len(c.prevIdentities))
	for k, v := range c.prevIdentities {
		prevIDs[k] = v
	}
	c.mu.Unlock()

	if superseded {
		return c.Status(), context.Canceled
	}
	if err := runCtx.Err(); err != nil {
		return c.failReload(mySeq, promptPath, err)
	}

	var sessionsRep *agent.PriorSessionReloadReport
	var promptRep *agent.KVPromptSetReport
	var newIDs map[string]string
	var nextSig string

	if (mode == "all" || mode == "sessions") && c.restorer != nil && (c.cfg.ReloadSessions || mode == "sessions") {
		rep, err := c.restorer.RestorePriorSessions(runCtx, agent.PriorSessionReloadOptions{
			MaxEntries: c.cfg.ReloadSessionsMax,
		})
		if err != nil {
			return c.failReload(mySeq, promptPath, err)
		}
		sessionsRep = &rep
		if rep.Scanned > 0 {
			c.logf("fak serve: kv prior-session reload scanned=%d restored=%d skipped=%d faulted=%d tokens=%d\n",
				rep.Scanned, rep.Restored, rep.Skipped, rep.Faulted, rep.RestoredTokens)
		}
	}

	if (mode == "all" || mode == "prompt_set") && c.warmer != nil && (len(req.Entries) > 0 || promptPath != "") {
		var set agent.KVPromptSet
		var err error
		if len(req.Entries) > 0 {
			entries := make([]agent.KVPromptSetEntry, len(req.Entries))
			for i, e := range req.Entries {
				tenant := strings.TrimSpace(e.Tenant)
				if tenant == "" {
					tenant = c.cfg.DefaultTenant
				}
				entries[i] = agent.KVPromptSetEntry{
					ID:                  e.ID,
					Tenant:              tenant,
					Agent:               e.Agent,
					Instructions:        e.Instructions,
					InstructionsFile:    e.InstructionsFile,
					SystemBlocks:        e.SystemBlocks,
					IncludeDefaultTools: e.IncludeDefaultTools,
					Priority:            e.Priority,
					Fresh:               e.Fresh,
				}
			}
			set, err = agent.ComputeKVPromptSetSignature(entries)
		} else {
			set, err = agent.LoadKVPromptSet(promptPath)
		}
		if err != nil {
			return c.failReload(mySeq, promptPath, err)
		}
		nextSig = set.Signature
		rep, updatedIDs, err := agent.WarmPromptSet(runCtx, c.warmer, set, prevIDs)
		if err != nil {
			return c.failReload(mySeq, promptPath, err)
		}
		if c.isSuperseded(mySeq) && runCtx.Err() != nil && rep.Failed > 0 {
			return c.Status(), runCtx.Err()
		}
		promptRep = &rep
		newIDs = updatedIDs
		c.logf("fak serve: kv prompt-set reload sig=%s total=%d warmed=%d restored=%d fresh=%d unchanged=%d failed=%d\n",
			rep.Signature, rep.Total, rep.Warmed, rep.RestoredFromDisk, rep.PrefilledFresh, rep.Unchanged, rep.Failed)
	}

	now := time.Now().UTC().Format(time.RFC3339)
	c.mu.Lock()
	c.status.Generation++
	c.status.Reloads++
	c.status.LastReloadAt = now
	c.status.LastError = ""
	if promptPath != "" {
		c.status.PromptSetPath = promptPath
	}
	if nextSig != "" {
		c.lastSig = nextSig
		c.status.LastSignature = nextSig
	}
	if newIDs != nil {
		for k, v := range newIDs {
			c.prevIdentities[k] = v
		}
	}
	if sessionsRep != nil {
		c.status.Sessions = sessionsRep
	}
	if promptRep != nil {
		c.status.PromptSet = promptRep
	}
	out := c.status
	c.mu.Unlock()

	digest := ""
	if promptPath != "" {
		digest = configFileDigest(promptPath)
		journal.Active().AppendConfigSwap(journal.ConfigSwapRoute, promptPath, digest, journal.ConfigSwapOK, "")
	}
	c.emitEvent(gateway.WatcherEvent{
		Subsystem:         "kv",
		Status:            "reloaded",
		Path:              promptPath,
		Digest:            digest,
		LastGoodPreserved: true,
		Reloads:           out.Reloads,
		Rejects:           out.Rejects,
	})
	return out, nil
}

func (c *kvReloadController) recordReject(path string, err error) {
	if c == nil || err == nil {
		return
	}
	c.mu.Lock()
	c.status.Rejects++
	c.status.LastError = err.Error()
	reloads, rejects := c.status.Reloads, c.status.Rejects
	c.mu.Unlock()
	c.logf("fak serve: kv reload REJECTED: %v\n", err)
	digest := ""
	if path != "" {
		digest = configFileDigest(path)
		journal.Active().AppendConfigSwap(journal.ConfigSwapRoute, path, digest, journal.ConfigSwapRejected, err.Error())
	}
	c.emitEvent(gateway.WatcherEvent{
		Subsystem:         "kv",
		Status:            "rejected",
		Path:              path,
		Digest:            digest,
		Error:             err.Error(),
		LastGoodPreserved: true,
		Reloads:           reloads,
		Rejects:           rejects,
	})
}

func kvReloadSHA256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func drainServeConversationState(planner any, log io.Writer) {
	drainer, ok := planner.(kvConversationDrainer)
	if !ok || drainer == nil {
		return
	}
	published, cancelled := drainer.DrainConversationState(agent.ConversationStateStopDrain)
	if log != nil && (published > 0 || cancelled > 0) {
		fmt.Fprintf(log, "fak serve: drained conversation-state saves published=%d cancelled=%d\n", published, cancelled)
	}
}
