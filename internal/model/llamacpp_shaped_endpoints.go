package model

import (
	"context"
	"encoding/json"
	"net/http"
)

// LlamaCppGenSettings describes default generation parameters for GET /props.
type LlamaCppGenSettings struct {
	NCtx        int     `json:"n_ctx"`
	NPredict    int     `json:"n_predict"`
	Temperature float64 `json:"temperature"`
}

// LlamaCppProps is the wire contract for GET /props.
type LlamaCppProps struct {
	TotalSlots                int                 `json:"total_slots"`
	ModelPath                 string              `json:"model_path"`
	ChatTemplate              string              `json:"chat_template,omitempty"`
	BuildInfo                 string              `json:"build_info,omitempty"`
	DefaultGenerationSettings LlamaCppGenSettings `json:"default_generation_settings"`
}

// LlamaCppSlot is the wire contract for one entry in GET /slots.
type LlamaCppSlot struct {
	ID                     int    `json:"id"`
	NCtx                   int    `json:"n_ctx"`
	IsProcessing           bool   `json:"is_processing"`
	NPromptTokens          uint64 `json:"n_prompt_tokens"`
	NPromptTokensProcessed uint64 `json:"n_prompt_tokens_processed"`
	NPromptTokensCache     uint64 `json:"n_prompt_tokens_cache"`
}

// TokenizeRequest is the wire contract for POST /tokenize.
type TokenizeRequest struct {
	Content    string `json:"content"`
	AddSpecial bool   `json:"add_special,omitempty"`
	WithPieces bool   `json:"with_pieces,omitempty"`
}

// TokenizeResponse is the wire contract for POST /tokenize.
type TokenizeResponse struct {
	Tokens []int32 `json:"tokens"`
}

// DetokenizeRequest is the wire contract for POST /detokenize.
type DetokenizeRequest struct {
	Tokens []int32 `json:"tokens"`
}

// DetokenizeResponse is the wire contract for POST /detokenize.
type DetokenizeResponse struct {
	Content string `json:"content"`
}

// LlamaCppBackend provides the backing state and tokenizer for the
// llama.cpp-shaped HTTP endpoints (/props, /slots, /tokenize, /detokenize).
type LlamaCppBackend interface {
	Props(ctx context.Context) (LlamaCppProps, error)
	Slots(ctx context.Context) ([]LlamaCppSlot, error)
	Tokenize(ctx context.Context, req TokenizeRequest) (TokenizeResponse, error)
	Detokenize(ctx context.Context, req DetokenizeRequest) (DetokenizeResponse, error)
}

// NewLlamaCppRouter returns an http.Handler serving /props, /slots, /tokenize,
// and /detokenize against backend.
func NewLlamaCppRouter(backend LlamaCppBackend) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/props", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		props, err := backend.Props(r.Context())
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeEndpointJSON(w, http.StatusOK, props)
	})
	mux.HandleFunc("/slots", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		slots, err := backend.Slots(r.Context())
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if slots == nil {
			slots = []LlamaCppSlot{}
		}
		writeEndpointJSON(w, http.StatusOK, slots)
	})
	mux.HandleFunc("/tokenize", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req TokenizeRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "invalid json", http.StatusBadRequest)
			return
		}
		resp, err := backend.Tokenize(r.Context(), req)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if resp.Tokens == nil {
			resp.Tokens = []int32{}
		}
		writeEndpointJSON(w, http.StatusOK, resp)
	})
	mux.HandleFunc("/detokenize", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req DetokenizeRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "invalid json", http.StatusBadRequest)
			return
		}
		resp, err := backend.Detokenize(r.Context(), req)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeEndpointJSON(w, http.StatusOK, resp)
	})
	return mux
}

func writeEndpointJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
