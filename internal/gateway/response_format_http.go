package gateway

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"sync"
)

var (
	grammarMaskByteTrieOnce sync.Once
	grammarMaskByteTrie     *TokenTrie
)

func defaultGrammarMaskByteTrie() *TokenTrie {
	grammarMaskByteTrieOnce.Do(func() {
		pieces := make([][]byte, 257)
		for i := 0; i < 256; i++ {
			pieces[i] = []byte{byte(i)}
		}
		pieces[256] = []byte{}
		grammarMaskByteTrie, _ = NewTokenTrieFromPieces(pieces, 256)
	})
	return grammarMaskByteTrie
}

// rejectInvalidResponseFormatCarrier applies the shared ingress validator before
// dispatch, preserving the closed 422 envelope and deployment cap overrides.
func rejectInvalidResponseFormatCarrier(w http.ResponseWriter, raw json.RawMessage) bool {
	maxBytes := jsonSchemaCap(os.Getenv("FAK_GATEWAY_JSON_SCHEMA_MAX_BYTES"), defaultJSONSchemaMaxBytes)
	maxDepth := jsonSchemaCap(os.Getenv("FAK_GATEWAY_JSON_SCHEMA_MAX_DEPTH"), defaultJSONSchemaMaxDepth)
	refusal := validateResponseFormatCarrier(raw, maxBytes, maxDepth)
	if refusal == nil && envEnabled("FAK_GATEWAY_GRAMMAR_MASKS") {
		refusal = validateResponseFormatGrammarMask(raw)
	}
	if refusal == nil {
		return false
	}
	var fields map[string]any
	if refusal.path != "" {
		fields = map[string]any{"schema_path": refusal.path}
	}
	writeErrCodeFields(w, http.StatusUnprocessableEntity, refusal.code, refusal.message, fields)
	return true
}

func validateResponseFormatGrammarMask(raw json.RawMessage) *responseFormatError {
	format, ok := responseFormatMembers(bytes.TrimSpace(raw), "type", "json_schema")
	if !ok {
		return nil
	}
	var typ string
	if value, ok := format["type"]; !ok || json.Unmarshal(value, &typ) != nil || typ != "json_schema" {
		return nil
	}
	inner, ok := responseFormatMembers(bytes.TrimSpace(format["json_schema"]), "schema")
	if !ok {
		return nil
	}
	schemaRaw := bytes.TrimSpace(inner["schema"])
	if len(schemaRaw) == 0 {
		return nil
	}
	g, err := CompileJSONSchemaGrammar(schemaRaw, GrammarOptions{})
	if err != nil {
		return &responseFormatError{code: "invalid_json_schema", message: err.Error()}
	}
	if _, err := NewGrammarMaskEngine(defaultGrammarMaskByteTrie(), g); err != nil {
		return &responseFormatError{code: "invalid_json_schema", message: err.Error()}
	}
	return nil
}
