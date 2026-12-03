package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"strings"
	"time"
)

// Bounded selected-token semantic reads (GH #13432).
//
// A semantic read asks a typed question over a shared state and answers it from
// the native prompt-final logits restricted to caller-declared single-token
// candidate labels. No answer token is generated or parsed.

// SemanticReadKind is the question shape.
type SemanticReadKind string

const (
	SemanticReadChoice  SemanticReadKind = "choice"
	SemanticReadBinary  SemanticReadKind = "binary"
	SemanticReadOrdinal SemanticReadKind = "ordinal"
)

const (
	// SemanticReadMaxCandidates bounds the declared candidate set per question.
	SemanticReadMaxCandidates = 16
	// SemanticReadMaxQuestions bounds questions per request.
	SemanticReadMaxQuestions = 8
	// SemanticReadSumTolerance is the declared tolerance for sum(p) == 1.
	SemanticReadSumTolerance = 1e-9
)

// SemanticReadReason is a typed fail-closed reason.
type SemanticReadReason string

const (
	SemanticReadBadRequest         SemanticReadReason = "bad_request"
	SemanticReadMissingProvenance  SemanticReadReason = "missing_provenance"
	SemanticReadUnsupportedBackend SemanticReadReason = "unsupported_backend"
	SemanticReadMultiTokenLabel    SemanticReadReason = "multi_token_label"
	SemanticReadDuplicateEncoding  SemanticReadReason = "duplicate_encoding"
	SemanticReadNonFiniteLogit     SemanticReadReason = "non_finite_logit"
	SemanticReadCancelled          SemanticReadReason = "cancelled"
)

// SemanticReadError carries the typed reason.
type SemanticReadError struct {
	Reason SemanticReadReason
	Detail string
	Err    error
}

func (e *SemanticReadError) Error() string {
	s := "semantic read: " + string(e.Reason)
	if e.Detail != "" {
		s += ": " + e.Detail
	}
	if e.Err != nil {
		s += ": " + e.Err.Error()
	}
	return s
}

func (e *SemanticReadError) Unwrap() error { return e.Err }

func semErr(r SemanticReadReason, format string, a ...any) *SemanticReadError {
	return &SemanticReadError{Reason: r, Detail: fmt.Sprintf(format, a...)}
}

// SemanticReadCandidate is one declared answer. Label is the text whose single
// token is read; ID is what the result reports.
type SemanticReadCandidate struct {
	ID    string
	Label string
}

// SemanticReadQuestion is one atomic question over the shared state.
type SemanticReadQuestion struct {
	ID   string
	Kind SemanticReadKind
	Text string
	// Candidates are required for choice and ordinal (ordinal: low to high).
	// Binary defaults to yes/no when empty and must otherwise have exactly two.
	Candidates []SemanticReadCandidate
}

// SemanticReadProvenance is bound into the receipt.
type SemanticReadProvenance struct {
	Tokenizer      string
	SourceRevision string
}

// SemanticReadRequest is a shared state plus bounded questions.
type SemanticReadRequest struct {
	State      string
	Questions  []SemanticReadQuestion
	Provenance SemanticReadProvenance
}

// SemanticReadProbability is a normalized candidate probability.
type SemanticReadProbability struct {
	ID    string
	Token int
	P     float64
}

// SemanticReadAnswer is the declared-candidate distribution for one question.
type SemanticReadAnswer struct {
	QuestionID    string
	Kind          SemanticReadKind
	Candidates    []SemanticReadProbability // declaration order
	Best          string                    // argmax candidate ID (first wins ties)
	OrdinalExpect float64                   // expected 0-based rank; ordinal only
	PromptDigest  string
	PromptTokens  int
	// DeclaredMass is the raw softmax mass of the declared candidates over the
	// full vocabulary, before renormalizing.
	DeclaredMass float64
}

// SemanticReadReceipt binds the read to its model and cost.
type SemanticReadReceipt struct {
	ModelID         string
	Tokenizer       string
	SourceRevision  string
	StateDigest     string
	Questions       int
	GeneratedTokens int
	Latency         time.Duration
}

// SemanticReadResult is the full response.
type SemanticReadResult struct {
	Answers []SemanticReadAnswer
	Receipt SemanticReadReceipt
}

// semanticReadEncoder is the tokenizer seam.
type semanticReadEncoder interface {
	Encode(string) ([]int, error)
}

// SemanticRead answers req from the planner's native prompt-final logits.
func (p *InKernelPlanner) SemanticRead(ctx context.Context, req SemanticReadRequest) (*SemanticReadResult, error) {
	if p == nil || p.m == nil || p.tok == nil {
		return nil, semErr(SemanticReadUnsupportedBackend, "planner has no native model/tokenizer")
	}
	return p.semanticReadWith(ctx, p.tok, req)
}

func (p *InKernelPlanner) semanticReadWith(ctx context.Context, enc semanticReadEncoder, req SemanticReadRequest) (*SemanticReadResult, error) {
	start := time.Now()
	if p == nil || p.m == nil || enc == nil {
		return nil, semErr(SemanticReadUnsupportedBackend, "planner has no native model")
	}
	plan, err := planSemanticRead(enc, req)
	if err != nil {
		return nil, err
	}
	res := &SemanticReadResult{}
	for _, q := range plan {
		if err := ctx.Err(); err != nil {
			return nil, &SemanticReadError{Reason: SemanticReadCancelled, Err: err}
		}
		sess := p.m.NewSession()
		sess.Quant, sess.Q4K = p.quant, p.q4k
		sess.Q4KGateUpOutputSlab = p.q4kGateUpOutputSlab
		logits, perr := prefillSessionContext(ctx, sess, q.promptIDs, true)
		sess.Close()
		if perr != nil {
			if ctx.Err() != nil {
				return nil, &SemanticReadError{Reason: SemanticReadCancelled, Err: perr}
			}
			return nil, &SemanticReadError{Reason: SemanticReadUnsupportedBackend, Detail: "prefill", Err: perr}
		}
		ans, aerr := q.answer(logits)
		if aerr != nil {
			return nil, aerr
		}
		res.Answers = append(res.Answers, *ans)
	}
	res.Receipt = SemanticReadReceipt{
		ModelID:         p.modelID,
		Tokenizer:       req.Provenance.Tokenizer,
		SourceRevision:  req.Provenance.SourceRevision,
		StateDigest:     semanticDigest(req.State),
		Questions:       len(plan),
		GeneratedTokens: 0,
		Latency:         time.Since(start),
	}
	return res, nil
}

type plannedSemanticQuestion struct {
	q         SemanticReadQuestion
	promptIDs []int
	digest    string
	tokens    []int
}

func planSemanticRead(enc semanticReadEncoder, req SemanticReadRequest) ([]plannedSemanticQuestion, error) {
	if strings.TrimSpace(req.Provenance.Tokenizer) == "" || strings.TrimSpace(req.Provenance.SourceRevision) == "" {
		return nil, semErr(SemanticReadMissingProvenance, "tokenizer and source revision are required")
	}
	if n := len(req.Questions); n == 0 || n > SemanticReadMaxQuestions {
		return nil, semErr(SemanticReadBadRequest, "%d questions, want 1..%d", n, SemanticReadMaxQuestions)
	}
	seenQ := map[string]bool{}
	out := make([]plannedSemanticQuestion, 0, len(req.Questions))
	for _, q := range req.Questions {
		if q.ID == "" || seenQ[q.ID] {
			return nil, semErr(SemanticReadBadRequest, "question id %q empty or duplicated", q.ID)
		}
		seenQ[q.ID] = true
		switch q.Kind {
		case SemanticReadBinary:
			if len(q.Candidates) == 0 {
				q.Candidates = []SemanticReadCandidate{{ID: "yes", Label: "yes"}, {ID: "no", Label: "no"}}
			}
			if len(q.Candidates) != 2 {
				return nil, semErr(SemanticReadBadRequest, "binary question %q needs exactly 2 candidates", q.ID)
			}
		case SemanticReadChoice, SemanticReadOrdinal:
			if len(q.Candidates) < 2 {
				return nil, semErr(SemanticReadBadRequest, "question %q needs at least 2 candidates", q.ID)
			}
		default:
			return nil, semErr(SemanticReadBadRequest, "question %q has unknown kind %q", q.ID, q.Kind)
		}
		if len(q.Candidates) > SemanticReadMaxCandidates {
			return nil, semErr(SemanticReadBadRequest, "question %q has %d candidates, max %d", q.ID, len(q.Candidates), SemanticReadMaxCandidates)
		}
		toks := make([]int, len(q.Candidates))
		seenID, seenTok := map[string]bool{}, map[int]string{}
		for i, c := range q.Candidates {
			if c.ID == "" || c.Label == "" || seenID[c.ID] {
				return nil, semErr(SemanticReadBadRequest, "question %q candidate %d id/label empty or duplicated", q.ID, i)
			}
			seenID[c.ID] = true
			ids, err := enc.Encode(c.Label)
			if err != nil {
				return nil, &SemanticReadError{Reason: SemanticReadBadRequest, Detail: "encode label " + c.ID, Err: err}
			}
			if len(ids) != 1 {
				return nil, semErr(SemanticReadMultiTokenLabel, "question %q label %q encodes to %d tokens", q.ID, c.Label, len(ids))
			}
			if prev, dup := seenTok[ids[0]]; dup {
				return nil, semErr(SemanticReadDuplicateEncoding, "question %q candidates %q and %q share token %d", q.ID, prev, c.ID, ids[0])
			}
			seenTok[ids[0]] = c.ID
			toks[i] = ids[0]
		}
		prompt := req.State + "\n\n" + q.Text + "\nAnswer:"
		pids, err := enc.Encode(prompt)
		if err != nil {
			return nil, &SemanticReadError{Reason: SemanticReadBadRequest, Detail: "encode prompt", Err: err}
		}
		if len(pids) == 0 {
			return nil, semErr(SemanticReadBadRequest, "question %q prompt encodes to zero tokens", q.ID)
		}
		out = append(out, plannedSemanticQuestion{q: q, promptIDs: pids, digest: semanticDigest(prompt), tokens: toks})
	}
	return out, nil
}

func semanticDigest(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

// answer normalizes the declared candidates' logits with a max-shifted softmax.
// Declared mass is measured against the full-vocabulary partition function.
func (q plannedSemanticQuestion) answer(logits []float32) (*SemanticReadAnswer, error) {
	if len(logits) == 0 {
		return nil, semErr(SemanticReadUnsupportedBackend, "backend returned no prompt-final logits")
	}
	maxAll := math.Inf(-1)
	for _, l := range logits {
		if v := float64(l); !math.IsNaN(v) && !math.IsInf(v, 1) && v > maxAll {
			maxAll = v
		}
	}
	for i, id := range q.tokens {
		if id < 0 || id >= len(logits) {
			return nil, semErr(SemanticReadUnsupportedBackend, "candidate token %d outside logits width %d", id, len(logits))
		}
		if v := float64(logits[id]); math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, semErr(SemanticReadNonFiniteLogit, "candidate %q logit is %v", q.q.Candidates[i].ID, v)
		}
	}
	var full float64
	for _, l := range logits {
		if v := float64(l); !math.IsNaN(v) && !math.IsInf(v, 0) {
			full += math.Exp(v - maxAll)
		}
	}
	maxC := math.Inf(-1)
	for _, id := range q.tokens {
		if v := float64(logits[id]); v > maxC {
			maxC = v
		}
	}
	exps := make([]float64, len(q.tokens))
	var z float64
	for i, id := range q.tokens {
		exps[i] = math.Exp(float64(logits[id]) - maxC)
		z += exps[i]
	}
	ans := &SemanticReadAnswer{
		QuestionID:   q.q.ID,
		Kind:         q.q.Kind,
		PromptDigest: q.digest,
		PromptTokens: len(q.promptIDs),
		DeclaredMass: z * math.Exp(maxC-maxAll) / full,
	}
	best, bestP := 0, -1.0
	var sum float64
	for i, id := range q.tokens {
		pr := exps[i] / z
		sum += pr
		if pr > bestP {
			best, bestP = i, pr
		}
		if q.q.Kind == SemanticReadOrdinal {
			ans.OrdinalExpect += float64(i) * pr
		}
		ans.Candidates = append(ans.Candidates, SemanticReadProbability{ID: q.q.Candidates[i].ID, Token: id, P: pr})
	}
	if math.Abs(sum-1) > SemanticReadSumTolerance {
		return nil, semErr(SemanticReadNonFiniteLogit, "normalized mass %v outside tolerance", sum)
	}
	ans.Best = q.q.Candidates[best].ID
	return ans, nil
}
