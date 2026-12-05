package gateway

import "github.com/anthony-chaudhary/fak/internal/negframe"

// fak-authored and therefore safe to route through the positive-voice seam.
var errorAffordances = map[string]string{
	"OFF_TRUNK":                "commit on main with fak commit --path <owned-path> -m <message>",
	"OUT_OF_TREE_WRITE":        "write inside the workspace or place scratch data in the OS temp directory",
	"POLICY_BLOCK":             "choose a tool and arguments admitted by the active policy",
	"SELF_MODIFY":              "route an authorized core-lock edit through fak commit --core-lock-maintenance-witness, or send an outward message with fak slack send",
	"OVERHEAD_BUDGET_EXCEEDED": "measure against the declared budget, then reduce the overhead or update the witnessed envelope",
	"INVALID_TOOL_ARGUMENTS":   "correct the tool arguments to match the declared schema and retry",
	"TRUST_VIOLATION":          "Action violates trust or Information Flow Control (IFC) boundary. Check taint source, avoid outbound egress of untrusted data, or request policy authorization.",
}

func errorAffordance(reason string) string {
	action, ok := errorAffordances[reason]
	if !ok {
		return reason
	}
	return negframe.Reframe(action)
}
