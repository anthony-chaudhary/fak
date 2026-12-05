package gateway

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"strings"
)

func (s *Server) bindUnkeyedWireConversation(w http.ResponseWriter, r *http.Request, wire, model string, raw []byte) {
	if s == nil || r == nil || s.DefaultTraceID() != UnkeyedPerConnectionTraceID ||
		r.Context().Value(unkeyedTraceGeneratedKey{}) != true {
		return
	}
	var request struct {
		System            any              `json:"system"`
		SystemInstruction any              `json:"systemInstruction"`
		Tools             any              `json:"tools"`
		Messages          []map[string]any `json:"messages"`
		Contents          []map[string]any `json:"contents"`
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	if decoder.Decode(&request) != nil {
		return // the existing adapter remains the sole validation/error owner
	}
	var system any
	var messages []map[string]any
	switch wire {
	case "anthropic":
		system, messages = request.System, request.Messages
	case "gemini":
		system, messages = request.SystemInstruction, request.Contents
	default:
		return
	}
	end := 0
	for i, message := range messages {
		role, _ := message["role"].(string)
		payload := message["content"]
		if wire == "gemini" {
			payload = message["parts"]
		}
		nonempty := false
		switch content := payload.(type) {
		case string:
			nonempty = strings.TrimSpace(content) != ""
		case []any:
			nonempty = len(content) > 0
		}
		if nonempty && (role == "user" || wire == "gemini" && (role == "" || strings.EqualFold(role, "user"))) {
			end = i + 1
			break
		}
	}
	if end == 0 {
		return
	}
	if model == "" {
		model = s.model
	}
	identity := struct {
		Version   string           `json:"version"`
		Wire      string           `json:"wire"`
		Principal string           `json:"principal"`
		Model     string           `json:"model"`
		System    any              `json:"system"`
		Tools     any              `json:"tools"`
		Root      []map[string]any `json:"root"`
	}{"unkeyed-wire-v1", wire, principalFromContext(r.Context()), model, system, request.Tools, messages[:end]}
	encoded, err := json.Marshal(identity)
	if err != nil {
		return
	}
	sum := sha256.Sum256(encoded)
	s.useHTTPTrace(w, r, UnkeyedTracePrefix+wire+"-"+hex.EncodeToString(sum[:]))
}
