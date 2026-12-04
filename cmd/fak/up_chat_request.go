package main

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

// turnkeyChatRequest is a decoded, validated chat-completions request whose
// model is already resolved against the server's planned tier.
type turnkeyChatRequest struct {
	Req     gateway.ChatRequest
	ModelID string
}

// turnkeyHTTPError is a rejection not yet written, so decoding stays pure and
// the handler alone owns the response writer.
type turnkeyHTTPError struct {
	Status  int
	Message string
}

func (e *turnkeyHTTPError) write(w http.ResponseWriter) {
	http.Error(w, e.Message, e.Status)
}

func turnkeyBadRequest(msg string) *turnkeyHTTPError {
	return &turnkeyHTTPError{Status: http.StatusBadRequest, Message: msg}
}

func validateTurnkeyMinP(minP *float64) *turnkeyHTTPError {
	if minP != nil && !(*minP >= 0 && *minP <= 1) {
		return turnkeyBadRequest("min_p: must be between 0 and 1")
	}
	return nil
}

// decodeTurnkeyChatRequest rejects option combinations fak up cannot honor
// before any inference work starts, and fills the model default.
func decodeTurnkeyChatRequest(body io.Reader, defaultModel string) (turnkeyChatRequest, *turnkeyHTTPError) {
	var req gateway.ChatRequest
	if err := json.NewDecoder(body).Decode(&req); err != nil {
		return turnkeyChatRequest{}, turnkeyBadRequest("bad request: " + err.Error())
	}
	if err := validateTurnkeyMinP(req.MinP); err != nil {
		return turnkeyChatRequest{}, err
	}
	if err := gateway.ValidateStopLimits(req.DeclaredStop()); err != nil {
		return turnkeyChatRequest{}, turnkeyBadRequest(err.Error())
	}
	if req.Fak != nil && req.Fak.BeamSearch != nil {
		return turnkeyChatRequest{}, turnkeyBadRequest("native beam search is not supported by fak up; use the native fak serve chat route")
	}
	if req.Stream && req.Fak != nil && req.Fak.NativeInferenceReceipt {
		return turnkeyChatRequest{}, turnkeyBadRequest("native inference receipt requires a buffered response")
	}
	modelID := defaultModel
	if req.Model != "" {
		modelID = req.Model
	}
	return turnkeyChatRequest{Req: req, ModelID: modelID}, nil
}

// turnkeyCompletionRequest is the LEGACY OpenAI text-completion wire for the
// turnkey server (POST /v1/completions). It mirrors gateway.CompletionRequest but is
// local to keep this file's wire surface explicit; `prompt` is raw because the wire
// allows a bare string or an array of strings.
type turnkeyCompletionRequest struct {
	Model                 string          `json:"model"`
	Prompt                json.RawMessage `json:"prompt"`
	MaxTokens             int             `json:"max_tokens,omitempty"`
	Temperature           *float64        `json:"temperature,omitempty"`
	TopP                  *float64        `json:"top_p,omitempty"`
	MinP                  *float64        `json:"min_p,omitempty"`
	Stop                  json.RawMessage `json:"stop,omitempty"`
	Stream                bool            `json:"stream,omitempty"`
	ResponseFormat        json.RawMessage `json:"response_format,omitempty"`
	GuidedJSON            json.RawMessage `json:"guided_json,omitempty"`
	GuidedRegex           json.RawMessage `json:"guided_regex,omitempty"`
	GuidedChoice          json.RawMessage `json:"guided_choice,omitempty"`
	GuidedGrammar         json.RawMessage `json:"guided_grammar,omitempty"`
	GuidedDecodingBackend json.RawMessage `json:"guided_decoding_backend,omitempty"`
	JSONSchema            json.RawMessage `json:"json_schema,omitempty"`
	Regex                 json.RawMessage `json:"regex,omitempty"`
	EBNF                  json.RawMessage `json:"ebnf,omitempty"`
	StructuredOutputs     json.RawMessage `json:"structured_outputs,omitempty"`
}

// turnkeyNormalizePrompt folds the legacy `prompt` field (bare string, or array of
// strings joined with newlines) into one prompt string.
func turnkeyNormalizePrompt(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var one string
	if err := json.Unmarshal(raw, &one); err == nil {
		return one
	}
	var many []string
	if err := json.Unmarshal(raw, &many); err == nil {
		return strings.Join(many, "\n")
	}
	return ""
}
