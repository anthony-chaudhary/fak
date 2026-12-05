package enginekit

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

const maxChatRequestBytes = 1 << 20

type chatCompletionRequest struct {
	Model     string        `json:"model"`
	Messages  []chatMessage `json:"messages"`
	MaxTokens int           `json:"max_tokens,omitempty"`
	User      string        `json:"user,omitempty"`
	SessionID string        `json:"session_id,omitempty"`
	TenantID  string        `json:"tenant_id,omitempty"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatCompletionResponse struct {
	ID         string                 `json:"id"`
	Object     string                 `json:"object"`
	Created    int64                  `json:"created"`
	Model      string                 `json:"model"`
	Choices    []chatCompletionChoice `json:"choices"`
	Usage      chatCompletionUsage    `json:"usage"`
	FakReceipt TurnReceipt            `json:"fak_receipt"`
}

type chatCompletionChoice struct {
	Index        int         `json:"index"`
	Message      chatMessage `json:"message"`
	FinishReason string      `json:"finish_reason"`
}

type chatCompletionUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type httpErrorResponse struct {
	Error httpErrorDetail `json:"error"`
}

type httpErrorDetail struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    string `json:"code,omitempty"`
}

func NewHTTPHandler(r *Runner) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeHTTPError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "method not allowed")
			return
		}
		if r == nil {
			writeHTTPError(w, http.StatusServiceUnavailable, "server_error", "runner_unavailable", "engine runner is nil")
			return
		}
		eng := r.Engine()
		spec := eng.Spec()
		setEngineHeaders(w, spec.ID, eng.SpecDigest(), r.Generation())
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":               true,
			"contract_version": spec.ContractVersion,
			"engine_id":        spec.ID,
			"spec_digest":      eng.SpecDigest(),
			"generation":       r.Generation(),
			"posture":          spec.Cyber.Posture,
		})
	})

	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeHTTPError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "method not allowed")
			return
		}
		if r == nil {
			writeHTTPError(w, http.StatusServiceUnavailable, "server_error", "runner_unavailable", "engine runner is nil")
			return
		}
		eng := r.Engine()
		spec := eng.Spec()
		setEngineHeaders(w, spec.ID, eng.SpecDigest(), r.Generation())
		writeJSON(w, http.StatusOK, map[string]any{
			"object": "list",
			"data": []map[string]any{
				{
					"id":       spec.Model.ID,
					"object":   "model",
					"created":  0,
					"owned_by": spec.ID,
				},
			},
		})
	})

	mux.HandleFunc("/v1/engine/spec", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeHTTPError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "method not allowed")
			return
		}
		if r == nil {
			writeHTTPError(w, http.StatusServiceUnavailable, "server_error", "runner_unavailable", "engine runner is nil")
			return
		}
		eng := r.Engine()
		spec := eng.Spec()
		setEngineHeaders(w, spec.ID, eng.SpecDigest(), r.Generation())
		writeJSON(w, http.StatusOK, map[string]any{
			"contract_version": spec.ContractVersion,
			"spec_digest":      eng.SpecDigest(),
			"generation":       r.Generation(),
			"spec":             spec,
			"control_state":    r.State(),
		})
	})

	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodPost {
			writeHTTPError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "method not allowed")
			return
		}
		if r == nil {
			writeHTTPError(w, http.StatusServiceUnavailable, "server_error", "runner_unavailable", "engine runner is nil")
			return
		}
		eng := r.Engine()
		spec := eng.Spec()
		digest := eng.SpecDigest()
		setEngineHeaders(w, spec.ID, digest, r.Generation())

		body := http.MaxBytesReader(w, req.Body, maxChatRequestBytes)
		defer body.Close()
		var payload chatCompletionRequest
		dec := json.NewDecoder(body)
		if err := dec.Decode(&payload); err != nil {
			writeHTTPError(w, http.StatusBadRequest, "invalid_request_error", "invalid_json", fmt.Sprintf("invalid request JSON: %v", err))
			return
		}
		var trailing any
		if err := dec.Decode(&trailing); !errors.Is(err, io.EOF) {
			writeHTTPError(w, http.StatusBadRequest, "invalid_request_error", "invalid_json", "unexpected trailing JSON data")
			return
		}
		prompt := extractPrompt(payload.Messages)
		if prompt == "" {
			writeHTTPError(w, http.StatusBadRequest, "invalid_request_error", "empty_messages", "messages must include at least one non-empty content")
			return
		}

		tenantID := firstNonEmpty(payload.TenantID, req.Header.Get("X-Fak-Tenant-ID"), payload.User)
		sessionID := firstNonEmpty(payload.SessionID, req.Header.Get("X-Fak-Session-ID"))
		if sessionID == "" {
			sessionID = fmt.Sprintf("http-%d", time.Now().UTC().UnixNano())
		}

		turnReq := TurnRequest{
			SessionID: sessionID,
			TenantID:  tenantID,
			Prompt:    prompt,
			MaxTokens: payload.MaxTokens,
		}
		receipt, err := r.ExecuteTurn(req.Context(), turnReq)
		if err != nil {
			var kerr *Error
			if errors.As(err, &kerr) {
				switch kerr.Code {
				case CodePolicyViolation, CodeUnauthorized:
					w.Header().Set("X-Fak-Cyber-Decision", "deny")
					writeHTTPError(w, http.StatusForbidden, "policy_error", string(kerr.Code), kerr.Error())
					return
				case CodeConflict:
					writeHTTPError(w, http.StatusTooManyRequests, "rate_limit_error", string(kerr.Code), kerr.Error())
					return
				case CodeInvalid, CodeUnsupported:
					writeHTTPError(w, http.StatusBadRequest, "invalid_request_error", string(kerr.Code), kerr.Error())
					return
				}
			}
			writeHTTPError(w, http.StatusInternalServerError, "server_error", "turn_failed", err.Error())
			return
		}
		if !receipt.Cyber.Allowed {
			w.Header().Set("X-Fak-Cyber-Decision", "deny")
			writeHTTPError(w, http.StatusForbidden, "policy_error", string(CodePolicyViolation), receipt.Cyber.Reason)
			return
		}
		if !receipt.Schedule.Admitted {
			writeHTTPError(w, http.StatusTooManyRequests, "rate_limit_error", string(CodeConflict), receipt.Schedule.Reason)
			return
		}

		w.Header().Set("X-Fak-Cyber-Decision", "allow")
		if receipt.Generation > 0 {
			w.Header().Set("X-Fak-Engine-Generation", strconv.Itoa(receipt.Generation))
		}
		if receipt.SpecDigest != "" {
			w.Header().Set("X-Fak-Spec-Digest", receipt.SpecDigest)
		}
		if receipt.ReceiptDigest != "" {
			w.Header().Set("X-Fak-Receipt-Digest", receipt.ReceiptDigest)
		}
		modelID := firstNonEmpty(payload.Model, spec.Model.ID)
		promptTokens := len(strings.Fields(prompt))
		completionTokens := receipt.Decode.Tokens
		resp := chatCompletionResponse{
			ID:      fmt.Sprintf("chatcmpl-%s", receipt.SessionID),
			Object:  "chat.completion",
			Created: time.Now().UTC().Unix(),
			Model:   modelID,
			Choices: []chatCompletionChoice{
				{
					Index: 0,
					Message: chatMessage{
						Role:    "assistant",
						Content: receipt.Decode.Text,
					},
					FinishReason: "stop",
				},
			},
			Usage: chatCompletionUsage{
				PromptTokens:     promptTokens,
				CompletionTokens: completionTokens,
				TotalTokens:      promptTokens + completionTokens,
			},
			FakReceipt: receipt,
		}
		writeJSON(w, http.StatusOK, resp)
	})

	mux.HandleFunc("/v1/engine/components", func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet {
			writeHTTPError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "method not allowed")
			return
		}
		if r == nil {
			writeHTTPError(w, http.StatusServiceUnavailable, "server_error", "runner_unavailable", "engine runner is nil")
			return
		}
		inv := r.Components()
		setEngineHeaders(w, inv.EngineID, inv.SpecDigest, inv.Generation)
		writeJSON(w, http.StatusOK, inv)
	})

	mux.HandleFunc("/v1/engine/components/reload", func(w http.ResponseWriter, req *http.Request) {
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
		var payload HotReloadRequest
		if err := decodeStrictJSON(body, &payload); err != nil {
			writeHTTPError(w, http.StatusBadRequest, "invalid_request_error", "invalid_json", err.Error())
			return
		}

		receipt, err := r.HotReload(req.Context(), payload)
		eng := r.Engine()
		setEngineHeaders(w, eng.Spec().ID, eng.SpecDigest(), r.Generation())

		if err != nil {
			var kerr *Error
			if errors.As(err, &kerr) {
				switch kerr.Code {
				case CodePolicyViolation, CodeUnauthorized:
					writeHTTPError(w, http.StatusForbidden, "policy_error", string(kerr.Code), kerr.Error())
					return
				case CodeConflict:
					if receipt.Status != "" {
						writeJSON(w, http.StatusConflict, receipt)
						return
					}
					writeHTTPError(w, http.StatusConflict, "conflict_error", string(kerr.Code), kerr.Error())
					return
				case CodeInvalid, CodeUnsupported:
					writeHTTPError(w, http.StatusBadRequest, "invalid_request_error", string(kerr.Code), kerr.Error())
					return
				}
			}
			writeHTTPError(w, http.StatusInternalServerError, "server_error", "reload_failed", err.Error())
			return
		}

		if receipt.Status == HotReloadRejected || receipt.Status == HotReloadRolledBack {
			writeJSON(w, http.StatusConflict, receipt)
			return
		}
		writeJSON(w, http.StatusOK, receipt)
	})

	mux.HandleFunc("/v1/engine/components/rollback", func(w http.ResponseWriter, req *http.Request) {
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
		var payload struct {
			Generation int `json:"generation"`
		}
		raw, err := io.ReadAll(body)
		if err != nil {
			writeHTTPError(w, http.StatusBadRequest, "invalid_request_error", "invalid_json", fmt.Sprintf("read request body: %v", err))
			return
		}
		if len(strings.TrimSpace(string(raw))) > 0 {
			if err := json.Unmarshal(raw, &payload); err != nil {
				writeHTTPError(w, http.StatusBadRequest, "invalid_request_error", "invalid_json", fmt.Sprintf("invalid request JSON: %v", err))
				return
			}
		}

		receipt, err := r.Rollback(req.Context(), payload.Generation)
		eng := r.Engine()
		setEngineHeaders(w, eng.Spec().ID, eng.SpecDigest(), r.Generation())
		if err != nil {
			var kerr *Error
			if errors.As(err, &kerr) && (kerr.Code == CodeInvalid || kerr.Code == CodeUnsupported) {
				writeHTTPError(w, http.StatusBadRequest, "invalid_request_error", string(kerr.Code), kerr.Error())
				return
			}
			writeHTTPError(w, http.StatusInternalServerError, "server_error", "rollback_failed", err.Error())
			return
		}
		writeJSON(w, http.StatusOK, receipt)
	})

	return mux
}

func decodeStrictJSON(r io.Reader, dst any) error {
	dec := json.NewDecoder(r)
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("invalid request JSON: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); !errors.Is(err, io.EOF) {
		return errors.New("unexpected trailing JSON data")
	}
	return nil
}

func extractPrompt(messages []chatMessage) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if strings.EqualFold(strings.TrimSpace(messages[i].Role), "user") {
			if c := strings.TrimSpace(messages[i].Content); c != "" {
				return c
			}
		}
	}
	parts := make([]string, 0, len(messages))
	for _, m := range messages {
		if c := strings.TrimSpace(m.Content); c != "" {
			parts = append(parts, c)
		}
	}
	return strings.Join(parts, "\n")
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if s := strings.TrimSpace(v); s != "" {
			return s
		}
	}
	return ""
}

func setEngineHeaders(w http.ResponseWriter, engineID, specDigest string, generation int) {
	w.Header().Set("X-Fak-Engine-ID", engineID)
	w.Header().Set("X-Fak-Spec-Digest", specDigest)
	if generation > 0 {
		w.Header().Set("X-Fak-Engine-Generation", strconv.Itoa(generation))
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeHTTPError(w http.ResponseWriter, status int, errType, code, msg string) {
	writeJSON(w, status, httpErrorResponse{
		Error: httpErrorDetail{
			Message: msg,
			Type:    errType,
			Code:    code,
		},
	})
}
