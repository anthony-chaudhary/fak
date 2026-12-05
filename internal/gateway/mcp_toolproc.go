package gateway

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/toolproc"
	"github.com/anthony-chaudhary/fak/internal/toolprocgate"
)

const (
	mcpToolprocEnvJournal = "FAK_TOOLPROC_JOURNAL"

	mcpToolprocJournalRel = ".fak/toolproc/journal.jsonl"

	mcpToolprocKillReason = "MCP_CANCELLED"

	mcpToolprocMaxLive = 4096
)

type mcpRequestIDKey struct{}

func mcpWithRequestID(ctx context.Context, id json.RawMessage) context.Context {
	rid := mcpCompactID(id)
	if rid == "" {
		return ctx
	}
	return context.WithValue(ctx, mcpRequestIDKey{}, rid)
}

// mcpCompactID renders a JSON-RPC id (string or number) as a stable key.
func mcpCompactID(id json.RawMessage) string {
	s := strings.TrimSpace(string(id))
	s = strings.Trim(s, `"`)
	return s
}

type mcpToolprocState struct {
	mu        sync.Mutex
	byRPC     map[string]string
	rpcFIFO   []string
	spawned   map[string]int
	spawnFIFO []string // insertion order of live spawned keys, for the cap eviction
}

var mcpTP = &mcpToolprocState{byRPC: map[string]string{}, spawned: map[string]int{}}

// mcpToolprocReset clears the correlation state (tests only).
func mcpToolprocReset() {
	mcpTP.mu.Lock()
	defer mcpTP.mu.Unlock()
	mcpTP.byRPC = map[string]string{}
	mcpTP.rpcFIFO = nil
	mcpTP.spawned = map[string]int{}
	mcpTP.spawnFIFO = nil
}

func mcpToolprocSpawn(ctx context.Context, traceID, tool string) string {
	if traceID == "" || tool == "" {
		return ""
	}
	mcpTP.mu.Lock()
	if _, live := mcpTP.spawned[traceID]; !live {
		if len(mcpTP.spawnFIFO) >= mcpToolprocMaxLive {
			delete(mcpTP.spawned, mcpTP.spawnFIFO[0])
			mcpTP.spawnFIFO = mcpTP.spawnFIFO[1:]
		}
		mcpTP.spawnFIFO = append(mcpTP.spawnFIFO, traceID)
	}
	mcpTP.spawned[traceID]++
	n := mcpTP.spawned[traceID]
	callID := traceID
	if n > 1 {
		callID = traceID + "@" + strconv.Itoa(n)
	}
	if rid, ok := ctx.Value(mcpRequestIDKey{}).(string); ok && rid != "" {
		if len(mcpTP.rpcFIFO) >= mcpToolprocMaxLive {
			delete(mcpTP.byRPC, mcpTP.rpcFIFO[0])
			mcpTP.rpcFIFO = mcpTP.rpcFIFO[1:]
		}
		mcpTP.byRPC[rid] = callID
		mcpTP.rpcFIFO = append(mcpTP.rpcFIFO, rid)
	}
	mcpTP.mu.Unlock()
	mcpToolprocAppend(toolproc.Event{
		Kind: toolproc.EvSpawn, CallID: callID, Tool: tool,
		Session: mcpToolprocSession(), AtMS: time.Now().UnixMilli(),
		Coverage: mcpToolprocCoverage(),
	})
	return callID
}

func mcpToolprocSession() string {
	if run := strings.TrimSpace(os.Getenv(toolprocgate.EnvAgentRunID)); run != "" {
		return run
	}
	return "mcp"
}

func mcpToolprocCoverage() string {
	return toolproc.CoverageAdviceOnly
}

func mcpToolprocExit(callID string, callErr error) {
	if callID == "" {
		return
	}
	status := "ok"
	if callErr != nil {
		status = "error"
	}
	mcpToolprocAppend(toolproc.Event{
		Kind: toolproc.EvExit, CallID: callID, AtMS: time.Now().UnixMilli(), Status: status,
	})
}

func (s *Server) mcpToolprocNotify(method string, params json.RawMessage) {
	switch method {
	case "notifications/cancelled":
		var p struct {
			RequestID json.RawMessage `json:"requestId"`
		}
		if json.Unmarshal(params, &p) != nil {
			return
		}
		rid := mcpCompactID(p.RequestID)
		if rid == "" {
			return
		}
		mcpTP.mu.Lock()
		callID, ok := mcpTP.byRPC[rid]
		mcpTP.mu.Unlock()
		if !ok {
			return
		}
		toolprocgate.Kill(callID, mcpToolprocKillReason)
		mcpToolprocAppend(toolproc.Event{
			Kind: toolproc.EvKill, CallID: callID, AtMS: time.Now().UnixMilli(),
			Reason: mcpToolprocKillReason,
		})
	case "notifications/progress":
		var p struct {
			ProgressToken json.RawMessage `json:"progressToken"`
			Progress      float64         `json:"progress"`
			Total         float64         `json:"total"`
		}
		if json.Unmarshal(params, &p) != nil {
			return
		}
		token := mcpCompactID(p.ProgressToken)
		if token == "" {
			return
		}
		mcpTP.mu.Lock()
		callID, ok := mcpTP.byRPC[token]
		if !ok {
			if _, seen := mcpTP.spawned[token]; seen {
				callID, ok = token, true
			}
		}
		mcpTP.mu.Unlock()
		if !ok {
			return
		}
		mcpToolprocAppend(toolproc.Event{
			Kind: toolproc.EvPulse, CallID: callID, AtMS: time.Now().UnixMilli(),
			Done: p.Progress, Total: p.Total, Via: "mcp-progress",
		})
	}
}

func mcpToolprocAppend(ev toolproc.Event) {
	path := strings.TrimSpace(os.Getenv(mcpToolprocEnvJournal))
	switch strings.ToLower(path) {
	case "off", "0", "none":
		return
	case "":
		path = mcpToolprocJournalRel
	}
	if toolproc.ValidateEvent(ev) != nil {
		return
	}
	line, err := json.Marshal(ev)
	if err != nil {
		return
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if os.MkdirAll(dir, 0o755) != nil {
			return
		}
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = f.Write(append(line, '\n'))
}
