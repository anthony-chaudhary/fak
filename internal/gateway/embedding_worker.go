package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/model"
)

const (
	embedWorkerMaxInputs      = 8
	embedWorkerMaxTextBytes   = 4096
	embedWorkerMaxBatchTokens = 1024
	embedWorkerMaxInputBytes  = 65536
)

type EmbeddingFinish int

const (
	EmbeddingFinishLength   EmbeddingFinish = iota // clean stop at the admitted length
	EmbeddingFinishEOS                             // terminal end-of-sequence
	EmbeddingFinishCanceled                        // engine canceled before completion
	EmbeddingFinishError                           // engine failure
)

var ErrEmbeddingWorker = errors.New("gateway embedding encoder worker refused")

var (
	ErrEmbeddingWorkerModel      = errors.New("embedding model differs from the configured encoder worker")
	ErrEmbeddingWorkerDimensions = errors.New("embedding dimensions differ from the worker's declared hidden dimension")
	ErrEmbeddingWorkerFormat     = errors.New("embedding encoding format is not declared by the worker")
	ErrEmbeddingWorkerInput      = errors.New("embedding input violates the admitted batch shape")
	ErrEmbeddingWorkerVocab      = errors.New("embedding token ID outside the worker vocabulary")
	ErrEmbeddingWorkerCompletion = errors.New("embedding worker did not reach a clean terminal completion")
	ErrEmbeddingWorkerUnwritten  = errors.New("embedding worker left a vector row unwritten")
	ErrEmbeddingWorkerNonFinite  = errors.New("embedding worker vector is non-finite in the requested encoding")
)

type embeddingRefusal struct{ cause error }

func (e *embeddingRefusal) Error() string { return e.cause.Error() }

func (e *embeddingRefusal) Unwrap() []error {
	return []error{e.cause, ErrEmbeddingWorker}
}

func refuseEmbedding(cause error) error { return &embeddingRefusal{cause: cause} }

type EmbeddingEncoderConfig struct {
	ModelName string
	Pooling   string
	HiddenDim int
	Formats   []string
	VocabSize int
	Encode    func(ctx context.Context, rows [][]int, out []float64) (finish EmbeddingFinish, generated bool)
}

type EmbeddingEncoderWorker struct {
	ModelName string
	Pooling   string
	HiddenDim int
	VocabSize int

	formats map[string]bool
	Encode  func(ctx context.Context, rows [][]int, out []float64) (finish EmbeddingFinish, generated bool)

	pool embeddingVectorPool
}

func NewEmbeddingEncoderWorker(cfg EmbeddingEncoderConfig) (*EmbeddingEncoderWorker, error) {
	if cfg.ModelName == "" {
		return nil, fmt.Errorf("gateway: encoder worker requires a served model name")
	}
	if cfg.Pooling != "mean" && cfg.Pooling != "last" {
		return nil, fmt.Errorf("gateway: encoder worker pooling must be mean or last")
	}
	if cfg.HiddenDim < 1 || cfg.VocabSize < 1 {
		return nil, fmt.Errorf("gateway: encoder worker requires positive hidden dimension and vocabulary")
	}
	formats := make(map[string]bool, len(cfg.Formats))
	for _, f := range cfg.Formats {
		if f != "float" && f != "base64" {
			return nil, fmt.Errorf("gateway: encoder worker encoding format must be float or base64")
		}
		formats[f] = true
	}
	if len(formats) == 0 {
		return nil, fmt.Errorf("gateway: encoder worker declares no encoding format")
	}
	if cfg.Encode == nil {
		return nil, fmt.Errorf("gateway: encoder worker requires an Encode seam")
	}
	return &EmbeddingEncoderWorker{
		ModelName: cfg.ModelName,
		Pooling:   cfg.Pooling,
		HiddenDim: cfg.HiddenDim,
		VocabSize: cfg.VocabSize,
		formats:   formats,
		Encode:    cfg.Encode,
		pool:      newEmbeddingVectorPool(embedWorkerMaxInputs),
	}, nil
}

// declares reports whether the worker declares the requested encoding form.
func (wk *EmbeddingEncoderWorker) declares(base64Encoded bool) bool {
	if base64Encoded {
		return wk.formats["base64"]
	}
	return wk.formats["float"]
}

// embeddingAdmission is the validated bounded batch an encoder worker consumes.
type embeddingAdmission struct {
	rows   [][]int
	b64    bool
	tokens int
}

func (wk *EmbeddingEncoderWorker) admit(req EmbeddingsRequest) (*embeddingAdmission, error) {
	if req.Model != "" && req.Model != wk.ModelName {
		return nil, refuseEmbedding(ErrEmbeddingWorkerModel)
	}
	if req.Dimensions != 0 && req.Dimensions != wk.HiddenDim {
		return nil, refuseEmbedding(ErrEmbeddingWorkerDimensions)
	}
	b64, ok := embeddingEncoding(req.EncodingFormat)
	if !ok || !wk.declares(b64) {
		return nil, refuseEmbedding(ErrEmbeddingWorkerFormat)
	}
	texts, ids, err := workerSequences(req.Input)
	if err != nil {
		return nil, err
	}
	rows := make([][]int, 0, len(texts)+len(ids))
	for _, s := range texts {
		row := wk.encodeText(s)
		if len(row) == 0 {
			return nil, refuseEmbedding(ErrEmbeddingWorkerInput)
		}
		rows = append(rows, row)
	}
	rows = append(rows, ids...)
	total := 0
	for _, row := range rows {
		if len(row) == 0 || len(row) > model.CausalEmbeddingMaxTokens {
			return nil, refuseEmbedding(ErrEmbeddingWorkerInput)
		}
		for _, id := range row {
			if id < 0 || id >= wk.VocabSize {
				return nil, refuseEmbedding(ErrEmbeddingWorkerVocab)
			}
		}
		total += len(row)
	}
	if len(rows) == 0 || len(rows) > embedWorkerMaxInputs || total > embedWorkerMaxBatchTokens {
		return nil, refuseEmbedding(ErrEmbeddingWorkerInput)
	}
	return &embeddingAdmission{rows: rows, b64: b64, tokens: total}, nil
}

func workerSequences(raw json.RawMessage) (texts []string, ids [][]int, err error) {
	if len(raw) == 0 || len(raw) > embedWorkerMaxInputBytes {
		return nil, nil, refuseEmbedding(ErrEmbeddingWorkerInput)
	}
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 {
		return nil, nil, refuseEmbedding(ErrEmbeddingWorkerInput)
	}
	if raw[0] == '"' {
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			return nil, nil, refuseEmbedding(ErrEmbeddingWorkerInput)
		}
		return []string{s}, nil, nil
	}
	var items []json.RawMessage
	if err := json.Unmarshal(raw, &items); err != nil || len(items) == 0 {
		return nil, nil, refuseEmbedding(ErrEmbeddingWorkerInput)
	}
	first := bytes.TrimSpace(items[0])
	if len(first) == 0 {
		return nil, nil, refuseEmbedding(ErrEmbeddingWorkerInput)
	}
	switch first[0] {
	case '"':
		if len(items) > embedWorkerMaxInputs {
			return nil, nil, refuseEmbedding(ErrEmbeddingWorkerInput)
		}
		texts = make([]string, len(items))
		for i, item := range items {
			if err := json.Unmarshal(item, &texts[i]); err != nil {
				return nil, nil, refuseEmbedding(ErrEmbeddingWorkerInput)
			}
		}
	case '[':
		if len(items) > embedWorkerMaxInputs {
			return nil, nil, refuseEmbedding(ErrEmbeddingWorkerInput)
		}
		ids = make([][]int, len(items))
		for i, item := range items {
			row, err := embeddingIDRow(item)
			if err != nil {
				return nil, nil, refuseEmbedding(ErrEmbeddingWorkerInput)
			}
			ids[i] = row
		}
	default:
		row, err := embeddingIDRow(raw)
		if err != nil {
			return nil, nil, refuseEmbedding(ErrEmbeddingWorkerInput)
		}
		ids = [][]int{row}
	}
	for _, s := range texts {
		if len(s) == 0 || len(s) > embedWorkerMaxTextBytes {
			return nil, nil, refuseEmbedding(ErrEmbeddingWorkerInput)
		}
	}
	return texts, ids, nil
}

func (wk *EmbeddingEncoderWorker) encodeText(s string) []int {
	toks := tokenizeForEmbedding(s)
	ids := make([]int, len(toks))
	for i, tok := range toks {
		ids[i] = int(fnv1a(tok) % uint64(wk.VocabSize))
	}
	return ids
}

func completionRefusal(finish EmbeddingFinish, generated bool) error {
	if generated || (finish != EmbeddingFinishLength && finish != EmbeddingFinishEOS) {
		return refuseEmbedding(ErrEmbeddingWorkerCompletion)
	}
	return nil
}

func firstUnwrittenRow(out []float64, inputs, dim int) int {
	for i := 0; i < inputs; i++ {
		for j := 0; j < dim; j++ {
			if math.IsNaN(out[i*dim+j]) {
				return i
			}
		}
	}
	return -1
}

type embeddingVectorPool struct {
	mu      sync.Mutex
	free    [][]float64
	out     int
	maxFree int
}

func newEmbeddingVectorPool(maxFree int) embeddingVectorPool {
	return embeddingVectorPool{maxFree: maxFree}
}

func (p *embeddingVectorPool) take(size int) []float64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	for i, v := range p.free {
		if len(v) == size {
			p.free = append(p.free[:i], p.free[i+1:]...)
			for j := range v {
				v[j] = math.NaN()
			}
			p.out++
			return v
		}
	}
	v := make([]float64, size)
	for j := range v {
		v[j] = math.NaN()
	}
	p.out++
	return v
}

func (p *embeddingVectorPool) put(vec []float64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.out--
	if len(p.free) < p.maxFree {
		p.free = append(p.free, vec)
	}
}

// outstanding reports how many borrowed buffers have not yet returned.
func (p *embeddingVectorPool) outstanding() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.out
}

func (wk *EmbeddingEncoderWorker) borrowVectors(inputs int) []float64 {
	return wk.pool.take(inputs * wk.HiddenDim)
}

// releaseVectors returns a borrowed buffer to the pool exactly once.
func (wk *EmbeddingEncoderWorker) releaseVectors(vec []float64) {
	wk.pool.put(vec)
}

// outstandingVectors reports how many borrowed buffers are still out.
func (wk *EmbeddingEncoderWorker) outstandingVectors() int {
	return wk.pool.outstanding()
}

var (
	embeddingEncoderMu sync.RWMutex
	embeddingEncoder   *EmbeddingEncoderWorker
)

func SetEmbeddingEncoderWorker(wk *EmbeddingEncoderWorker) {
	embeddingEncoderMu.Lock()
	embeddingEncoder = wk
	embeddingEncoderMu.Unlock()
}

func GetEmbeddingEncoderWorker() *EmbeddingEncoderWorker {
	embeddingEncoderMu.RLock()
	defer embeddingEncoderMu.RUnlock()
	return embeddingEncoder
}

func (s *Server) handleEncoderEmbeddings(w http.ResponseWriter, r *http.Request, req EmbeddingsRequest, wk *EmbeddingEncoderWorker) {
	admitted, err := wk.admit(req)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	out := wk.borrowVectors(len(admitted.rows))
	defer wk.releaseVectors(out)
	finish, generated := wk.Encode(r.Context(), admitted.rows, out)
	if r.Context().Err() != nil {
		writeErr(w, http.StatusRequestTimeout, "embedding request canceled")
		return
	}
	if err := completionRefusal(finish, generated); err != nil {
		writeErr(w, http.StatusUnprocessableEntity, err.Error())
		return
	}
	if row := firstUnwrittenRow(out, len(admitted.rows), wk.HiddenDim); row >= 0 {
		writeErr(w, http.StatusUnprocessableEntity, refuseEmbedding(ErrEmbeddingWorkerUnwritten).Error())
		return
	}
	for _, value := range out {
		if math.IsInf(value, 0) || (admitted.b64 && math.IsInf(float64(float32(value)), 0)) {
			writeErr(w, http.StatusUnprocessableEntity, refuseEmbedding(ErrEmbeddingWorkerNonFinite).Error())
			return
		}
	}
	data := make([]EmbeddingData, len(admitted.rows))
	for i := range admitted.rows {
		vec := make([]float64, wk.HiddenDim)
		copy(vec, out[i*wk.HiddenDim:(i+1)*wk.HiddenDim])
		data[i] = EmbeddingData{Object: "embedding", Index: i, Embedding: encodeEmbedding(vec, admitted.b64)}
	}
	w.Header().Set("X-Fak-Embedding-Mode", "encoder-"+wk.Pooling)
	writeJSON(w, http.StatusOK, EmbeddingsResponse{
		Object: "list",
		Data:   data,
		Model:  wk.ModelName,
		Usage:  EmbeddingUsage{PromptTokens: admitted.tokens, TotalTokens: admitted.tokens},
	})
}

func newDefaultEncoderWorker(modelName string, dim int) (*EmbeddingEncoderWorker, error) {
	if strings.TrimSpace(modelName) == "" {
		modelName = embedHashModelLabel
	}
	if dim <= 0 {
		dim = embedDefaultDim
	}
	return NewEmbeddingEncoderWorker(EmbeddingEncoderConfig{
		ModelName: modelName,
		Pooling:   "mean",
		HiddenDim: dim,
		Formats:   []string{"float", "base64"},
		VocabSize: 1 << 20,
		Encode: func(_ context.Context, rows [][]int, out []float64) (EmbeddingFinish, bool) {
			for i, row := range rows {
				base := i * dim
				clear(out[base : base+dim])
				for _, tok := range row {
					idx := tok % dim
					if idx < 0 {
						idx += dim
					}
					out[base+idx] += 1.0
				}
				var norm float64
				for j := 0; j < dim; j++ {
					v := out[base+j]
					norm += v * v
				}
				if norm > 0 {
					inv := 1.0 / math.Sqrt(norm)
					for j := 0; j < dim; j++ {
						out[base+j] *= inv
					}
				}
			}
			return EmbeddingFinishLength, false
		},
	})
}
