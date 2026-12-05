package gateway

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"os"
	"strconv"
	"strings"
)

const (
	embedDefaultDim     = 256
	embedMaxDim         = 3072
	embedMaxItems       = 2048
	embedHashModelLabel = "fak-hash-embed"
	embedHashModeValue  = "hash"
)

type EmbeddingsRequest struct {
	Model          string          `json:"model"`
	Input          json.RawMessage `json:"input"`
	EncodingFormat string          `json:"encoding_format,omitempty"`
	Dimensions     int             `json:"dimensions,omitempty"`
	User           string          `json:"user,omitempty"`
}

type EmbeddingsResponse struct {
	Object string          `json:"object"` // always "list"
	Data   []EmbeddingData `json:"data"`
	Model  string          `json:"model"`
	Usage  EmbeddingUsage  `json:"usage"`
}

type EmbeddingData struct {
	Object    string `json:"object"` // always "embedding"
	Index     int    `json:"index"`
	Embedding any    `json:"embedding"`
}

// EmbeddingUsage is the embeddings token accounting (no completion side).
type EmbeddingUsage struct {
	PromptTokens int `json:"prompt_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

func (s *Server) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	var req EmbeddingsRequest
	if !decodeRequestBody(w, r, &req) {
		return
	}
	if wk := GetEmbeddingEncoderWorker(); wk != nil {
		s.handleEncoderEmbeddings(w, r, req, wk)
		return
	}
	if os.Getenv("FAK_GATEWAY_ENCODER_EMBEDDING") == "1" {
		if wk, err := newDefaultEncoderWorker(req.Model, embedDim(req.Dimensions)); err == nil {
			s.handleEncoderEmbeddings(w, r, req, wk)
			return
		}
	}
	if s.causalEmbeddings != nil {
		s.handleCausalEmbeddings(w, r, req)
		return
	}
	if s.embeddingsUpstream != nil {
		s.handleUpstreamEmbeddings(w, r, req)
		return
	}
	items, ok := normalizeTextInput(req.Input)
	if !ok || len(items) == 0 {
		writeErr(w, http.StatusBadRequest, "embeddings requires a non-empty `input` (string, array of strings, or token-id array)")
		return
	}
	if len(items) > embedMaxItems {
		writeErr(w, http.StatusBadRequest, "embeddings `input` exceeds the per-request batch limit")
		return
	}
	encodeBase64, ok := embeddingEncoding(req.EncodingFormat)
	if !ok {
		writeErr(w, http.StatusBadRequest, "unsupported encoding_format (want float or base64)")
		return
	}
	dim := embedDim(req.Dimensions)

	data := make([]EmbeddingData, len(items))
	totalTokens := 0
	for i, item := range items {
		vec, tokens := embedText(item, dim)
		totalTokens += tokens
		data[i] = EmbeddingData{Object: "embedding", Index: i, Embedding: encodeEmbedding(vec, encodeBase64)}
	}

	model := s.model
	if s.embeddingsHashOptIn {
		model = embedHashModelLabel
		w.Header().Set("X-Fak-Embedding-Mode", embedHashModeValue)
	}
	writeJSON(w, http.StatusOK, EmbeddingsResponse{
		Object: "list",
		Data:   data,
		Model:  model,
		Usage:  EmbeddingUsage{PromptTokens: totalTokens, TotalTokens: totalTokens},
	})
}

type embeddingsUpstream struct {
	baseURL      string            // dial URL of the primary upstream (name= stripped)
	apiKey       string            // static credential (may be empty)
	apiKeyFunc   func() string     // fresh-credential resolver (may be nil)
	extraHeaders map[string]string // trusted host headers (may be nil)
	client       *http.Client      // bounded client for the forward hop
}

func (s *Server) handleUpstreamEmbeddings(w http.ResponseWriter, r *http.Request, req EmbeddingsRequest) {
	up := s.embeddingsUpstream
	body, err := json.Marshal(req)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, "embeddings: encode forward body: "+err.Error())
		return
	}
	url := strings.TrimRight(up.baseURL, "/") + "/embeddings"
	hdr := http.Header{}
	hdr.Set("Content-Type", "application/json")
	key := up.apiKey
	if up.apiKeyFunc != nil {
		if k := up.apiKeyFunc(); k != "" {
			key = k
		}
	}
	if key != "" {
		hdr.Set("Authorization", "Bearer "+key)
	}
	for k, v := range up.extraHeaders {
		hdr.Set(k, v)
	}
	fwd, err := http.NewRequestWithContext(r.Context(), http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		writeErrCode(w, http.StatusNotImplemented, "embeddings_backend_unwired", "upstream /embeddings unavailable: "+err.Error())
		return
	}
	fwd.Header = hdr
	out, err := up.client.Do(fwd)
	if err != nil {
		writeErrCode(w, http.StatusNotImplemented, "embeddings_backend_unwired", "upstream /embeddings unavailable (transport failure); arm --embeddings-backend=hash for the deterministic local hashing backend")
		return
	}
	defer out.Body.Close()
	if out.StatusCode < 200 || out.StatusCode > 299 {
		_, _ = io.Copy(io.Discard, out.Body)
		writeErrCode(w, http.StatusNotImplemented, "embeddings_backend_unwired", "upstream /embeddings answered "+strconv.Itoa(out.StatusCode)+"; arm --embeddings-backend=hash for the deterministic local hashing backend")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = io.Copy(w, out.Body)
}

func embedDim(requested int) int {
	if requested <= 0 {
		return embedDefaultDim
	}
	if requested > embedMaxDim {
		return embedMaxDim
	}
	return requested
}

func embeddingEncoding(format string) (base64Encoded bool, ok bool) {
	switch strings.ToLower(strings.TrimSpace(format)) {
	case "", "float":
		return false, true
	case "base64":
		return true, true
	default:
		return false, false
	}
}

func encodeEmbedding(vec []float64, base64Encoded bool) any {
	if !base64Encoded {
		return vec
	}
	buf := make([]byte, 4*len(vec))
	for i, v := range vec {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(float32(v)))
	}
	return base64.StdEncoding.EncodeToString(buf)
}

func embedText(text string, dim int) (vec []float64, tokens int) {
	vec = make([]float64, dim)
	toks := tokenizeForEmbedding(text)
	for _, tok := range toks {
		bucket := int(fnv1a(tok) % uint64(dim))
		if fnv1aSalted(tok)&1 == 0 {
			vec[bucket] += 1
		} else {
			vec[bucket] -= 1
		}
	}
	l2Normalize(vec)
	return vec, len(toks)
}

func l2Normalize(vec []float64) {
	var norm float64
	for _, v := range vec {
		norm += v * v
	}
	if norm == 0 {
		return
	}
	inv := 1 / math.Sqrt(norm)
	for i := range vec {
		vec[i] *= inv
	}
}

func tokenizeForEmbedding(text string) []string {
	return strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !(r >= 'a' && r <= 'z' || r >= '0' && r <= '9')
	})
}

const (
	fnvOffset64 = 14695981039346656037
	fnvPrime64  = 1099511628211
)

func fnv1a(s string) uint64 {
	h := uint64(fnvOffset64)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= fnvPrime64
	}
	return h
}

func fnv1aSalted(s string) uint64 {
	h := uint64(fnvOffset64)
	h ^= 0x73 // salt
	h *= fnvPrime64
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= fnvPrime64
	}
	return h
}

func normalizeTextInput(raw json.RawMessage) (items []string, ok bool) {
	b := []byte(raw)
	i := 0
	for i < len(b) && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' || b[i] == '\r') {
		i++
	}
	if i >= len(b) {
		return nil, false
	}
	switch b[i] {
	case '"':
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			return []string{s}, true
		}
	case '[':
		// Try the three array shapes in turn: []string, [][]int, []int.
		var strs []string
		if err := json.Unmarshal(raw, &strs); err == nil {
			return strs, true
		}
		var tokBatch [][]int
		if err := json.Unmarshal(raw, &tokBatch); err == nil {
			out := make([]string, len(tokBatch))
			for j, toks := range tokBatch {
				out[j] = joinTokenIDs(toks)
			}
			return out, true
		}
		var toks []int
		if err := json.Unmarshal(raw, &toks); err == nil {
			return []string{joinTokenIDs(toks)}, true
		}
	}
	return nil, false
}

func joinTokenIDs(toks []int) string {
	var b strings.Builder
	for i, t := range toks {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString("tok:")
		b.WriteString(strconv.Itoa(t))
	}
	return b.String()
}
