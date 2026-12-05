package gateway

import (
	"bytes"
	"encoding/json"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type HeldAccuracyTask struct {
	Name     string `json:"name"`
	Tool     string `json:"required_tool"`
	Category string `json:"category"` // fak_self_query | dos_verdict | cold_builtin
}

// HeldAccuracyResult is one task's armed-vs-ablated outcome.
type HeldAccuracyResult struct {
	Task        HeldAccuracyTask `json:"task"`
	AblatedPass bool             `json:"ablated_pass"`
	ArmedPass   bool             `json:"armed_pass"`
	Reason      string           `json:"reason,omitempty"` // why armed failed, naming the failing step
}

type HeldAccuracyReport struct {
	Mode                     string               `json:"mode"`       // deterministic-faultin-sim
	Provenance               string               `json:"provenance"` // WITNESSED (mechanical fault-in recall)
	LiveAccuracyClaimAllowed bool                 `json:"live_accuracy_claim_allowed"`
	Results                  []HeldAccuracyResult `json:"results"`
	AblatedPass              int                  `json:"ablated_pass"`
	ArmedPass                int                  `json:"armed_pass"`
	Total                    int                  `json:"total"`
	GateHolds                bool                 `json:"gate_holds"` // armed_pass >= ablated_pass
	Offenders                []string             `json:"offenders,omitempty"`
}

var defaultHeldAccuracyTasks = []HeldAccuracyTask{
	{Name: "fak self-query fault-in", Tool: "mcp__fak__fak_index_docs", Category: "fak_self_query"},
	{Name: "dos verdict fault-in", Tool: "mcp__dos__dos_verify", Category: "dos_verdict"},
	{Name: "cold built-in fault-in", Tool: "BashOutput", Category: "cold_builtin"},
}

// DeferHeldAccuracyReport runs the fixed eval set and returns the #3533 held-accuracy pair.
func DeferHeldAccuracyReport() HeldAccuracyReport { return heldAccuracy(defaultHeldAccuracyTasks) }

func heldAccuracy(tasks []HeldAccuracyTask) HeldAccuracyReport {
	results := make([]HeldAccuracyResult, 0, len(tasks))
	for _, task := range tasks {
		results = append(results, scoreHeldAccuracyTask(task))
	}
	return foldHeldAccuracyResults(results)
}

func foldHeldAccuracyResults(results []HeldAccuracyResult) HeldAccuracyReport {
	rep := HeldAccuracyReport{
		Mode:                     "deterministic-faultin-sim",
		Provenance:               "WITNESSED (mechanical fault-in recall; live task-completion accuracy is #3536)",
		LiveAccuracyClaimAllowed: false,
		Results:                  results,
		Total:                    len(results),
	}
	for _, res := range results {
		if res.AblatedPass {
			rep.AblatedPass++
		}
		if res.ArmedPass {
			rep.ArmedPass++
		}
		if res.AblatedPass && !res.ArmedPass {
			rep.Offenders = append(rep.Offenders, res.Task.Tool)
		}
	}
	rep.GateHolds = rep.ArmedPass >= rep.AblatedPass
	return rep
}

func scoreHeldAccuracyTask(task HeldAccuracyTask) HeldAccuracyResult {
	body := heldAccuracyBody(task.Tool)
	r := HeldAccuracyResult{Task: task}

	origSchema, present := toolInputSchema(body, task.Tool)
	r.AblatedPass = present // eager: the tool is directly available.

	res := deferColdToolsInBody(body, defaultHotToolSet, func(b []byte) error {
		_, err := agent.DecodeAnthropicMessagesRequest(b)
		return err
	})
	armed := body
	if res.Changed {
		armed = res.Body
	}
	ok, reason := toolFaultableIn(armed, task.Tool, origSchema)
	r.ArmedPass = ok
	if !ok {
		r.Reason = reason
	}
	return r
}

func heldAccuracyBody(requiredTool string) []byte {
	tools := []map[string]any{
		{"name": "Read", "description": "read a file", "input_schema": map[string]any{"type": "object"}},
		{"name": requiredTool, "description": "the task-required cold tool", "input_schema": map[string]any{
			"type": "object", "properties": map[string]any{"query": map[string]any{"type": "string"}}, "required": []any{"query"},
		}},
		{"name": "mcp__filler__other", "description": "another cold tool", "input_schema": map[string]any{"type": "object"}},
	}
	raw, _ := json.Marshal(map[string]any{
		"model": "claude-x", "max_tokens": 64,
		"messages": []map[string]any{{"role": "user", "content": "complete the task"}},
		"tools":    tools,
	})
	return raw
}

func toolInputSchema(body []byte, tool string) (schema []byte, present bool) {
	for _, m := range decodeToolElems(body) {
		if rawStringField(m, "name") == tool {
			return append([]byte(nil), m["input_schema"]...), true
		}
	}
	return nil, false
}

func toolFaultableIn(armed []byte, tool string, eagerSchema []byte) (bool, string) {
	elems := decodeToolElems(armed)
	var def map[string]json.RawMessage
	searchInjected := false
	for _, m := range elems {
		name := rawStringField(m, "name")
		if name == tool {
			def = m
		}
		if name == toolSearchToolName || rawStringField(m, "type") == toolSearchToolType {
			searchInjected = true
		}
	}
	if def == nil {
		return false, "dropped from tools[] under deferral — silent capability loss"
	}
	deferred := string(bytes.TrimSpace(def["defer_loading"])) == "true"
	if deferred && !searchInjected {
		return false, "deferred but no tool_search_tool injected — unsearchable, cannot fault in"
	}
	if !deferred && !defaultHotToolSet[tool] {
		return false, "a cold tool left neither deferred nor eager — unreachable"
	}
	if !bytes.Equal(bytes.TrimSpace(def["input_schema"]), bytes.TrimSpace(eagerSchema)) {
		return false, "input_schema mangled under deferral — a faulted-in tool would differ from the eager one"
	}
	return true, ""
}

// decodeToolElems decodes body's tools[] into per-element objects; nil on any parse error.
func decodeToolElems(body []byte) []map[string]json.RawMessage {
	var obj map[string]json.RawMessage
	if json.Unmarshal(body, &obj) != nil {
		return nil
	}
	var raws []json.RawMessage
	if json.Unmarshal(obj["tools"], &raws) != nil {
		return nil
	}
	out := make([]map[string]json.RawMessage, 0, len(raws))
	for _, r := range raws {
		var m map[string]json.RawMessage
		if json.Unmarshal(r, &m) == nil {
			out = append(out, m)
		}
	}
	return out
}
