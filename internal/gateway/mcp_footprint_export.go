package gateway

import (
	"encoding/json"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func MCPFloorToolDefs() []agent.ToolDef {
	descs := toolDescriptors()
	out := make([]agent.ToolDef, 0, len(descs))
	for _, d := range descs {
		name, _ := d["name"].(string)
		desc, _ := d["description"].(string)
		var params json.RawMessage
		switch s := d["inputSchema"].(type) {
		case json.RawMessage:
			params = s
		case []byte:
			params = s
		case nil:
			// tool with no declared inputSchema — priced as zero parameter bytes
		default:
			if b, err := json.Marshal(s); err == nil {
				params = b
			}
		}
		out = append(out, agent.ToolDef{
			Type: "function",
			Function: agent.ToolDefFunction{
				Name:        name,
				Description: desc,
				Parameters:  params,
			},
		})
	}
	return out
}
