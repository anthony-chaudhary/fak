package gateway

import (
	"encoding/json"
	"fmt"
	"net/http"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const (
	nativeReasonToolNameMissing        = "NATIVE_TOOL_NAME_MISSING"
	nativeReasonToolNameDuplicate      = "NATIVE_TOOL_NAME_DUPLICATE"
	nativeReasonToolSchemaInvalid      = "NATIVE_TOOL_SCHEMA_INVALID"
	nativeReasonMessageRoleUnsupported = "NATIVE_MESSAGE_ROLE_UNSUPPORTED"
)

const nativeEmptyToolSchema = `{"type":"object","properties":{}}`

type nativeWireError struct {
	Reason string
	Detail string
}

func (e *nativeWireError) Error() string { return e.Reason + ": " + e.Detail }

func writeNativeWireErr(w http.ResponseWriter, err *nativeWireError) {
	writeErrCode(w, http.StatusBadRequest, err.Reason, err.Detail)
}

// nativeWireSeed is one served request, converted for the owned loop.
type nativeWireSeed struct {
	Conversation []agent.Message
	Tools        []agent.ToolDef
	Task         string
}

func newNativeWireSeed(req *agent.AnthropicMessagesRequest) (nativeWireSeed, *nativeWireError) {
	if req == nil {
		return nativeWireSeed{}, nil
	}
	seed := nativeWireSeed{Task: lastUserText(req.Messages)}
	conv, err := nativeConversation(req.Messages)
	if err != nil {
		return nativeWireSeed{}, err
	}
	seed.Conversation = conv
	tools, err := nativeRequestTools(req.Tools)
	if err != nil {
		return nativeWireSeed{}, err
	}
	seed.Tools = tools
	return seed, nil
}

func nativeConversation(messages []agent.Message) ([]agent.Message, *nativeWireError) {
	if len(messages) == 0 {
		return nil, nil
	}
	out := make([]agent.Message, 0, len(messages))
	for i, m := range messages {
		switch m.Role {
		case agent.RoleSystem, agent.RoleUser, agent.RoleAssistant, agent.RoleTool:
		default:
			return nil, &nativeWireError{
				Reason: nativeReasonMessageRoleUnsupported,
				Detail: fmt.Sprintf("messages[%d] has role %q; supported roles are system, user, assistant, tool", i, m.Role),
			}
		}
		out = append(out, m)
	}
	return out, nil
}

func nativeRequestTools(tools []agent.ToolDef) ([]agent.ToolDef, *nativeWireError) {
	if len(tools) == 0 {
		return nil, nil
	}
	seen := make(map[string]struct{}, len(tools))
	out := make([]agent.ToolDef, 0, len(tools))
	for i, td := range tools {
		name := td.Function.Name
		if name == "" {
			return nil, &nativeWireError{
				Reason: nativeReasonToolNameMissing,
				Detail: fmt.Sprintf("tools[%d] declares no name", i),
			}
		}
		if _, dup := seen[name]; dup {
			return nil, &nativeWireError{
				Reason: nativeReasonToolNameDuplicate,
				Detail: fmt.Sprintf("tools[%d] re-declares the name %q; a tool call naming it could not be resolved", i, name),
			}
		}
		seen[name] = struct{}{}

		schema := td.Function.Parameters
		if len(schema) == 0 {
			schema = json.RawMessage(nativeEmptyToolSchema)
		} else {
			var probe map[string]json.RawMessage
			if err := json.Unmarshal(schema, &probe); err != nil {
				return nil, &nativeWireError{
					Reason: nativeReasonToolSchemaInvalid,
					Detail: fmt.Sprintf("tools[%d] (%q) input_schema is not a JSON object: %v", i, name, err),
				}
			}
		}
		out = append(out, agent.ToolDef{
			Type: "function",
			Function: agent.ToolDefFunction{
				Name:        name,
				Description: td.Function.Description,
				Parameters:  schema,
			},
		})
	}
	return out, nil
}
