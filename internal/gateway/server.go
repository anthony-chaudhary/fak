package gateway

import (
	"net/http"
)

func (s *Server) AnthropicMessagesAdapter() *AnthropicMessagesAdapter {
	return NewAnthropicMessagesAdapter(s)
}

func (s *Server) RegisterAnthropicMessagesRoutes(mux *http.ServeMux) {
	s.AnthropicMessagesAdapter().RegisterRoutes(mux)
}

// HandleAnthropicMessages handles an Anthropic Messages request using the native adapter.
func (s *Server) HandleAnthropicMessages(w http.ResponseWriter, r *http.Request) {
	s.AnthropicMessagesAdapter().HandleMessages(w, r)
}

// HandleAnthropicCountTokens handles an Anthropic count_tokens request using the native adapter.
func (s *Server) HandleAnthropicCountTokens(w http.ResponseWriter, r *http.Request) {
	s.AnthropicMessagesAdapter().HandleCountTokens(w, r)
}

func (s *Server) AnthropicMessagesHandler() http.Handler {
	mux := http.NewServeMux()
	s.RegisterAnthropicMessagesRoutes(mux)
	return mux
}
