package gateway

import (
	"net/http"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type AnthropicMessagesAdapter struct {
	server *Server
}

// NewAnthropicMessagesAdapter constructs an adapter wired to the provided Server.
func NewAnthropicMessagesAdapter(s *Server) *AnthropicMessagesAdapter {
	return &AnthropicMessagesAdapter{server: s}
}

func (a *AnthropicMessagesAdapter) RegisterRoutes(mux *http.ServeMux) {
	mux.HandleFunc("/v1/messages", a.HandleMessages)
	mux.HandleFunc("/v1/messages/count_tokens", a.HandleCountTokens)
}

// Handler returns an http.Handler that routes Anthropic Messages requests.
func (a *AnthropicMessagesAdapter) Handler() http.Handler {
	mux := http.NewServeMux()
	a.RegisterRoutes(mux)
	return mux
}

func frontDoorToolCalls(calls []agent.ToolCall, transcript []agent.Message) ([]agent.ToolCall, int) {
	return agent.UniqueToolCallIDs(calls, transcript, "toolu_")
}

func (a *AnthropicMessagesAdapter) HandleMessages(w http.ResponseWriter, r *http.Request) {
	if a == nil || a.server == nil {
		http.Error(w, "no server configured on adapter", http.StatusInternalServerError)
		return
	}
	a.server.withMetrics(a.server.withAuth(http.HandlerFunc(a.server.handleAnthropicMessages))).ServeHTTP(w, r)
}

func (a *AnthropicMessagesAdapter) HandleCountTokens(w http.ResponseWriter, r *http.Request) {
	if a == nil || a.server == nil {
		http.Error(w, "no server configured on adapter", http.StatusInternalServerError)
		return
	}
	a.server.withMetrics(a.server.withAuth(http.HandlerFunc(a.server.handleAnthropicCountTokens))).ServeHTTP(w, r)
}
