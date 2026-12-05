package gateway

import (
	"encoding/json"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/selfquery"
)

const DefaultMCPToolAdvertisementCeiling = 10

const MaxMCPToolAdvertisementCeiling = 40

var curatedPriorityToolNames = []string{
	"fak_adjudicate",
	"fak_syscall",
	"fak_read",
	"fak_tools_search",
	"fak_context_change",
	"fak_context_restore",
	"fak_feature_query",
	"fak_trajquery",
	"fak_memory_drivers",
	"fak_memory_explain",
}

var bootstrapToolNames = map[string]bool{
	"fak_syscall":      true,
	"fak_read":         true,
	"fak_adjudicate":   true,
	"fak_tools_search": true,
}

type MCPToolFilterStatus struct {
	Mode                  string `json:"mode"`
	Reason                string `json:"reason"`
	ToolsBefore           int    `json:"tools_before"`
	ToolsAfter            int    `json:"tools_after"`
	DescriptorBytesBefore int    `json:"descriptor_bytes_before"`
	DescriptorBytesAfter  int    `json:"descriptor_bytes_after"`
	SavedBytes            int    `json:"saved_bytes"`
}

func (s *Server) toolsListView() ([]map[string]any, MCPToolFilterStatus) {
	return s.toolsListViewWithAblation(s.disableMCPDefer || envEnabled("FAK_ABLATE_MCP_TOOL_FILTER"))
}

func (s *Server) toolsListViewWithAblation(ablate bool) ([]map[string]any, MCPToolFilterStatus) {
	full := s.exposedToolDescriptors()
	resident := full
	status := MCPToolFilterStatus{Mode: "bypass", Reason: "ablation"}

	if !ablate {
		hasRecovery := false
		for _, td := range full {
			if td["name"] == "fak_tools_search" {
				hasRecovery = true
				break
			}
		}
		if !hasRecovery {
			status.Reason = "recovery_tool_hidden"
		} else if bootstrap := s.bootstrapToolDescriptors(); len(bootstrap) >= len(full) {
			status.Reason = "no_cold_tools"
		} else {
			resident = bootstrap
			status.Mode = "active"
			status.Reason = "default_on"
		}
	} else if s != nil && s.mcpToolCeiling > 0 {
		if len(full) > s.mcpToolCeiling {
			resident = s.curatedCeilingToolDescriptors(full, s.mcpToolCeiling)
		}
		status.Mode = "ceiling"
		status.Reason = "advertisement_ceiling"
	} else if s != nil && s.mcpToolCeiling == 0 && len(full) > MaxMCPToolAdvertisementCeiling {
		resident = s.curatedCeilingToolDescriptors(full, MaxMCPToolAdvertisementCeiling)
		status.Mode = "ceiling"
		status.Reason = "advertisement_ceiling_capped"
	}

	before, _ := json.Marshal(full)
	after, _ := json.Marshal(resident)
	status.ToolsBefore = len(full)
	status.ToolsAfter = len(resident)
	status.DescriptorBytesBefore = len(before)
	status.DescriptorBytesAfter = len(after)
	status.SavedBytes = len(before) - len(after)
	return resident, status
}

func (s *Server) MCPToolListSnapshot(fullListControl bool) ([]map[string]any, MCPToolFilterStatus) {
	return s.toolsListViewWithAblation(fullListControl)
}

func (s *Server) MCPToolFilterStatusSnapshot() MCPToolFilterStatus {
	_, status := s.toolsListView()
	return status
}

func (s *Server) MCPToolSearchSnapshot(query, detail string) (ToolsSearchResponse, error) {
	return s.toolsSearch(ToolsSearchRequest{Query: query, DetailLevel: detail})
}

type NativeMCPFilterProof struct {
	Schema                  string                     `json:"schema"`
	Verdict                 string                     `json:"verdict"`
	Active                  MCPToolFilterStatus        `json:"active"`
	Control                 MCPToolFilterStatus        `json:"control"`
	Tasks                   []NativeMCPFilterProofTask `json:"tasks"`
	TaskSuccessRate         float64                    `json:"task_success_rate"`
	SearchRecall            float64                    `json:"search_recall"`
	FirstCallRouteSuccess   float64                    `json:"first_call_route_success"`
	SecurityParityConfirmed bool                       `json:"security_parity_confirmed"`
}

type NativeMCPFilterProofTask struct {
	ID           string `json:"id"`
	Query        string `json:"query"`
	RequiredTool string `json:"required_tool"`
	SearchHit    bool   `json:"search_hit"`
	RouteExists  bool   `json:"route_exists"`
	Success      bool   `json:"success"`
}

func (s *Server) NativeMCPFilterProof() NativeMCPFilterProof {
	_, active := s.toolsListView()
	full := s.exposedToolDescriptors()
	control := active
	control.Mode, control.Reason = "bypass", "full_list_control"
	control.ToolsAfter = len(full)
	control.DescriptorBytesAfter = control.DescriptorBytesBefore
	control.SavedBytes = 0
	cases := []struct{ id, query, tool string }{
		{"memory", "memory drivers", "fak_memory_drivers"},
		{"context", "change context budget", "fak_context_change"},
		{"features", "query available features", "fak_feature_query"},
		{"restore", "restore dropped context", "fak_context_restore"},
		{"trajectory", "trajectory SQL scoped view", "fak_trajquery"},
	}
	routes := make(map[string]bool, len(full))
	for _, td := range full {
		if n, _ := td["name"].(string); n != "" {
			routes[n] = true
		}
	}
	p := NativeMCPFilterProof{Schema: "fak-native-mcp-filter-proof/1", Active: active, Control: control}
	for _, tc := range cases {
		names := s.rankToolNamesByIntent(tc.query)
		hit := len(names) > 0 && names[0] == tc.tool
		route := routes[tc.tool]
		p.Tasks = append(p.Tasks, NativeMCPFilterProofTask{ID: tc.id, Query: tc.query, RequiredTool: tc.tool, SearchHit: hit, RouteExists: route, Success: hit && route})
		if hit {
			p.SearchRecall++
		}
		if route {
			p.FirstCallRouteSuccess++
		}
		if hit && route {
			p.TaskSuccessRate++
		}
	}
	n := float64(len(p.Tasks))
	p.SearchRecall /= n
	p.FirstCallRouteSuccess /= n
	p.TaskSuccessRate /= n
	oldExpose := s.exposeAllow
	s.exposeAllow = func(name string) bool { return name != "fak_memory_run" }
	hiddenNames := s.rankToolNamesByIntent("run memory compaction")
	hiddenRoute := false
	for _, td := range s.exposedToolDescriptors() {
		if td["name"] == "fak_memory_run" {
			hiddenRoute = true
		}
	}
	s.exposeAllow = oldExpose
	p.SecurityParityConfirmed = !hiddenRoute
	for _, name := range hiddenNames {
		if name == "fak_memory_run" {
			p.SecurityParityConfirmed = false
		}
	}
	if active.Mode == "active" && active.SavedBytes > 0 && p.TaskSuccessRate == 1 && p.SecurityParityConfirmed {
		p.Verdict = "PASS"
	} else {
		p.Verdict = "NOT_YET"
	}
	return p
}

func (s *Server) toolsListDescriptors() []map[string]any {
	tools, _ := s.toolsListView()
	return tools
}

func (s *Server) bootstrapToolDescriptors() []map[string]any {
	full := s.exposedToolDescriptors()
	out := make([]map[string]any, 0, len(bootstrapToolNames))
	for _, td := range full {
		if n, _ := td["name"].(string); bootstrapToolNames[n] {
			out = append(out, td)
		}
	}
	return out
}

func (s *Server) curatedCeilingToolDescriptors(full []map[string]any, ceiling int) []map[string]any {
	if ceiling <= 0 || len(full) <= ceiling {
		return full
	}
	out := make([]map[string]any, 0, ceiling)
	byName := make(map[string]map[string]any, len(full))
	for _, td := range full {
		if n, _ := td["name"].(string); n != "" {
			byName[n] = td
		}
	}
	seen := make(map[string]bool, ceiling)
	for _, name := range curatedPriorityToolNames {
		if td, ok := byName[name]; ok && !seen[name] {
			out = append(out, td)
			seen[name] = true
			if len(out) == ceiling {
				return out
			}
		}
	}
	for _, td := range full {
		n, _ := td["name"].(string)
		if bootstrapToolNames[n] && !seen[n] {
			out = append(out, td)
			seen[n] = true
			if len(out) == ceiling {
				return out
			}
		}
	}
	for _, td := range full {
		n, _ := td["name"].(string)
		if !seen[n] {
			out = append(out, td)
			seen[n] = true
			if len(out) == ceiling {
				return out
			}
		}
	}
	return out
}

func (s *Server) rankToolNamesByIntent(query string) []string {
	return rankToolNamesByIntentFromDescriptors(s.exposedToolDescriptors(), query)
}

func rankToolNamesByIntentFromDescriptors(full []map[string]any, query string) []string {
	names := make([]string, 0, len(full))
	known := make(map[string]bool, len(full))
	for _, td := range full {
		if n, _ := td["name"].(string); n != "" {
			names = append(names, n)
			known[n] = true
		}
	}
	if strings.TrimSpace(query) == "" {
		return names
	}

	cat, err := selfquery.Load("", selfquery.Options{Tools: selfquery.ToolDescriptorsFromMaps(full)})
	if err != nil {
		return substringToolFilter(full, query)
	}
	resp, err := cat.Query(selfquery.Request{Query: query, Plane: selfquery.PlaneLive, All: true})
	if err != nil {
		return substringToolFilter(full, query)
	}
	ranked := make([]string, 0, len(resp.Cards))
	seen := make(map[string]bool, len(resp.Cards))
	for _, c := range resp.Cards {
		if known[c.Name] && !seen[c.Name] {
			ranked = append(ranked, c.Name)
			seen[c.Name] = true
		}
	}
	return ranked
}

func substringToolFilter(full []map[string]any, query string) []string {
	q := strings.ToLower(strings.TrimSpace(query))
	var out []string
	for _, td := range full {
		name, _ := td["name"].(string)
		desc, _ := td["description"].(string)
		if q == "" || strings.Contains(strings.ToLower(name), q) || strings.Contains(strings.ToLower(desc), q) {
			out = append(out, name)
		}
	}
	sort.Strings(out)
	return out
}
