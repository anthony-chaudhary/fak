package gateway

import (
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const estBytesPerToken = 4

type ctxFootprintBytes struct {
	systemBytes  int
	builtinBytes int // tool schemas whose name has NO mcp__ prefix (built-in system tools)
	mcpBytes     int // tool schemas named mcp__<server>__<tool>
	builtinCount int
	mcpCount     int
	historyBytes int
	tailBytes    int
}

type CtxValueFootprint struct {
	Provenance       string `json:"provenance"` // ESTIMATED
	FloorTokens      int    `json:"floor_tokens"`
	FloorBytes       int    `json:"floor_bytes"`
	SystemBytes      int    `json:"system_bytes"`
	ToolsBytes       int    `json:"tools_bytes"`
	BuiltinToolBytes int    `json:"builtin_tool_bytes"`
	MCPToolBytes     int    `json:"mcp_tool_bytes"`
	BuiltinToolCount int    `json:"builtin_tool_count"`
	MCPToolCount     int    `json:"mcp_tool_count"`
	HistoryBytes     int    `json:"history_bytes"`
	TailBytes        int    `json:"tail_bytes"`
	TotalBytes       int    `json:"total_bytes"`
}

func (cf *ctxFootprintBytes) report() *CtxValueFootprint {
	if cf == nil {
		return nil
	}
	toolsBytes := cf.builtinBytes + cf.mcpBytes
	floorBytes := cf.systemBytes + toolsBytes
	return &CtxValueFootprint{
		Provenance:       agent.FootprintProvenance,
		FloorTokens:      floorBytes / estBytesPerToken,
		FloorBytes:       floorBytes,
		SystemBytes:      cf.systemBytes,
		ToolsBytes:       toolsBytes,
		BuiltinToolBytes: cf.builtinBytes,
		MCPToolBytes:     cf.mcpBytes,
		BuiltinToolCount: cf.builtinCount,
		MCPToolCount:     cf.mcpCount,
		HistoryBytes:     cf.historyBytes,
		TailBytes:        cf.tailBytes,
		TotalBytes:       floorBytes + cf.historyBytes + cf.tailBytes,
	}
}

func deFoldSystemReq(req *agent.AnthropicMessagesRequest) *agent.AnthropicMessagesRequest {
	return agent.DeFoldSystemRequest(req)
}

func (s *Server) observeCtxFootprint(trace string, req *agent.AnthropicMessagesRequest) {
	if s == nil || strings.TrimSpace(trace) == "" || req == nil {
		return
	}
	fp := agent.RequestFootprint(deFoldSystemReq(req))
	cf := &ctxFootprintBytes{
		systemBytes:  fp.System.Bytes,
		historyBytes: fp.History.Bytes,
		tailBytes:    fp.Tail.Bytes,
	}
	for _, pt := range fp.PerTool {
		if strings.HasPrefix(pt.Name, "mcp__") {
			cf.mcpBytes += pt.Bytes
			cf.mcpCount++
		} else {
			cf.builtinBytes += pt.Bytes
			cf.builtinCount++
		}
	}

	s.ctxValueMu.Lock()
	defer s.ctxValueMu.Unlock()
	v := s.ctxValueForLocked(trace)
	if v == nil {
		return
	}
	v.footprint = cf
}
