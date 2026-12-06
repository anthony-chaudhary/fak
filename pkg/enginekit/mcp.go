package enginekit

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
)

const mcpProtocolVersion = "2024-11-05"

type mcpRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type mcpResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  any             `json:"result,omitempty"`
	Error   *mcpRPCError    `json:"error,omitempty"`
}

type mcpRPCError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type mcpToolDefinition struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

type mcpTextContent struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type mcpToolResult struct {
	Content           []mcpTextContent `json:"content"`
	StructuredContent any              `json:"structuredContent,omitempty"`
	IsError           bool             `json:"isError"`
}

func NewMCPHandler(r *Runner) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeHTTPError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "method not allowed")
			return
		}
		if r == nil {
			writeHTTPError(w, http.StatusServiceUnavailable, "server_error", "runner_unavailable", "engine runner is nil")
			return
		}

		body := http.MaxBytesReader(w, req.Body, maxChatRequestBytes)
		defer body.Close()

		var rpcReq mcpRequest
		if err := decodeStrictJSON(body, &rpcReq); err != nil {
			writeMCPResultHeaders(w, r)
			writeJSON(w, http.StatusOK, mcpResponse{
				JSONRPC: "2.0",
				ID:      json.RawMessage("null"),
				Error:   &mcpRPCError{Code: -32700, Message: err.Error()},
			})
			return
		}

		if rpcReq.JSONRPC != "2.0" || strings.TrimSpace(rpcReq.Method) == "" {
			id := rpcReq.ID
			if len(id) == 0 {
				id = json.RawMessage("null")
			}
			writeMCPResultHeaders(w, r)
			writeJSON(w, http.StatusOK, mcpResponse{
				JSONRPC: "2.0",
				ID:      id,
				Error:   &mcpRPCError{Code: -32600, Message: "invalid JSON-RPC 2.0 request"},
			})
			return
		}

		if len(rpcReq.ID) == 0 {
			writeMCPResultHeaders(w, r)
			w.WriteHeader(http.StatusAccepted)
			return
		}

		var (
			result any
			rpcErr *mcpRPCError
		)

		switch rpcReq.Method {
		case "initialize":
			result = map[string]any{
				"protocolVersion": mcpProtocolVersion,
				"capabilities": map[string]any{
					"tools": map[string]any{},
				},
				"serverInfo": map[string]any{
					"name":    "fak-enginekit",
					"version": ContractVersion,
				},
			}
		case "ping":
			result = map[string]any{}
		case "tools/list":
			result = map[string]any{
				"tools": mcpToolDefinitions(),
			}
		case "tools/call":
			result, rpcErr = handleMCPToolCall(req, r, rpcReq.Params)
		default:
			rpcErr = &mcpRPCError{
				Code:    -32601,
				Message: fmt.Sprintf("method not found: %s", rpcReq.Method),
			}
		}

		writeMCPResultHeaders(w, r)
		writeJSON(w, http.StatusOK, mcpResponse{
			JSONRPC: "2.0",
			ID:      rpcReq.ID,
			Result:  result,
			Error:   rpcErr,
		})
	})
}

func writeMCPResultHeaders(w http.ResponseWriter, r *Runner) {
	eng := r.Engine()
	setEngineHeaders(w, eng.Spec().ID, eng.SpecDigest(), r.Generation())
}

func mcpToolDefinitions() []mcpToolDefinition {
	return []mcpToolDefinition{
		{
			Name:        "engine_components",
			Description: "List live engine components, active generation, and hot-reload history.",
			InputSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
				"required":   []string{},
			},
		},
		{
			Name:        "engine_reload",
			Description: "Hot-reload an engine component or compiled kernel with optional parity and regression gates.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"component_id": map[string]any{
						"type":        "string",
						"description": "Target component identifier.",
					},
					"plane": map[string]any{
						"type":        "string",
						"description": "Engine plane for the component (e.g. decoding, hardware, scheduler).",
					},
					"source_path": map[string]any{
						"type":        "string",
						"description": "Path to a Go kernel source file to compile and load.",
					},
					"artifact_path": map[string]any{
						"type":        "string",
						"description": "Path to a prebuilt kernel binary artifact.",
					},
					"toolchain": map[string]any{
						"type":        "string",
						"description": "Compiler toolchain identifier.",
					},
					"build_cmd": map[string]any{
						"type":        "array",
						"description": "Custom build command arguments.",
						"items": map[string]any{
							"type": "string",
						},
					},
					"require_parity": map[string]any{
						"type":        "boolean",
						"description": "Reject reload if candidate probe outputs diverge from baseline.",
					},
					"rollback_on_regression": map[string]any{
						"type":        "boolean",
						"description": "Automatically roll back if candidate latency regresses.",
					},
					"dry_run": map[string]any{
						"type":        "boolean",
						"description": "Evaluate probes without committing the new generation.",
					},
				},
				"required": []string{"component_id"},
			},
		},
		{
			Name:        "engine_reload_batch",
			Description: "Compile and evaluate a batch of candidate component hot-reloads in a tournament, optionally committing the best passing candidate.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"candidates": map[string]any{
						"type":        "array",
						"description": "Candidate hot-reload requests to compile and evaluate.",
						"items": map[string]any{
							"type": "object",
						},
					},
					"max_concurrency": map[string]any{
						"type":        "integer",
						"description": "Maximum concurrent candidate compilations.",
					},
					"continue_on_error": map[string]any{
						"type":        "boolean",
						"description": "Record compile or load errors per candidate instead of aborting the batch.",
					},
					"select_best": map[string]any{
						"type":        "boolean",
						"description": "Select and atomically commit only the best passing candidate.",
					},
				},
				"required": []string{"candidates"},
			},
		},
		{
			Name:        "engine_rollback",
			Description: "Roll back the engine runner to a prior generation snapshot.",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"generation": map[string]any{
						"type":        "integer",
						"description": "Target generation to roll back to; defaults to the previous generation when omitted.",
					},
				},
				"required": []string{},
			},
		},
	}
}

func handleMCPToolCall(req *http.Request, r *Runner, rawParams json.RawMessage) (any, *mcpRPCError) {
	var params struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments,omitempty"`
	}
	if len(rawParams) == 0 {
		return nil, &mcpRPCError{Code: -32602, Message: "missing params"}
	}
	if err := json.Unmarshal(rawParams, &params); err != nil {
		return nil, &mcpRPCError{Code: -32602, Message: fmt.Sprintf("invalid params: %v", err)}
	}

	switch params.Name {
	case "engine_components":
		inv := r.Components()
		return buildMCPToolResult(inv, false), nil

	case "engine_reload":
		var reloadReq HotReloadRequest
		if len(params.Arguments) > 0 && string(params.Arguments) != "null" {
			if err := json.Unmarshal(params.Arguments, &reloadReq); err != nil {
				return buildMCPToolResult(map[string]any{"error": fmt.Sprintf("invalid arguments: %v", err)}, true), nil
			}
		}
		receipt, err := r.HotReload(req.Context(), reloadReq)
		if err != nil {
			if receipt.Status != "" {
				return buildMCPToolResult(receipt, true), nil
			}
			return buildMCPToolResult(map[string]any{"error": err.Error()}, true), nil
		}
		isErr := receipt.Status == HotReloadRejected || receipt.Status == HotReloadRolledBack
		return buildMCPToolResult(receipt, isErr), nil

	case "engine_reload_batch":
		var batchReq HotReloadBatchRequest
		if len(params.Arguments) > 0 && string(params.Arguments) != "null" {
			if err := json.Unmarshal(params.Arguments, &batchReq); err != nil {
				return buildMCPToolResult(map[string]any{"error": fmt.Sprintf("invalid arguments: %v", err)}, true), nil
			}
		}
		report, err := r.HotReloadBatch(req.Context(), batchReq)
		if err != nil {
			return buildMCPToolResult(map[string]any{"error": err.Error()}, true), nil
		}
		return buildMCPToolResult(report, false), nil

	case "engine_rollback":
		var args struct {
			Generation int `json:"generation"`
		}
		if len(params.Arguments) > 0 && string(params.Arguments) != "null" {
			if err := json.Unmarshal(params.Arguments, &args); err != nil {
				return buildMCPToolResult(map[string]any{"error": fmt.Sprintf("invalid arguments: %v", err)}, true), nil
			}
		}
		receipt, err := r.Rollback(req.Context(), args.Generation)
		if err != nil {
			return buildMCPToolResult(map[string]any{"error": err.Error()}, true), nil
		}
		return buildMCPToolResult(receipt, false), nil

	default:
		return nil, &mcpRPCError{Code: -32602, Message: fmt.Sprintf("unknown tool: %s", params.Name)}
	}
}

func buildMCPToolResult(payload any, isErr bool) mcpToolResult {
	raw, err := json.Marshal(payload)
	if err != nil {
		raw, _ = json.Marshal(map[string]any{"error": err.Error()})
		isErr = true
	}
	return mcpToolResult{
		Content: []mcpTextContent{
			{
				Type: "text",
				Text: string(raw),
			},
		},
		StructuredContent: payload,
		IsError:           isErr,
	}
}
