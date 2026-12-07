package engine

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/model"
)

var (
	ErrServerPaused         = errors.New("engine: serving control plane is paused")
	ErrWeightsRevMismatch   = errors.New("engine: weights_rev CAS mismatch")
	ErrUnsafePickleRejected = errors.New("engine: unsafe pickle deserialization is forbidden")
	ErrInvalidSampleRequest = errors.New("engine: invalid sample request")
	ErrInvalidAdapterSwap   = errors.New("engine: invalid adapter swap request")
)

type SampleToken struct {
	TokenID int     `json:"token_id"`
	Text    string  `json:"text,omitempty"`
	Logprob float64 `json:"logprob"`
}

type SampleRequest struct {
	Prompt             string  `json:"prompt,omitempty"`
	PromptTokens       []int   `json:"prompt_tokens,omitempty"`
	MaxTokens          int     `json:"max_tokens,omitempty"`
	Temperature        float64 `json:"temperature,omitempty"`
	Seed               int64   `json:"seed,omitempty"`
	ExpectedWeightsRev string  `json:"expected_weights_rev,omitempty"`
}

type SampleResponse struct {
	Tokens       []int         `json:"tokens"`
	Text         string        `json:"text,omitempty"`
	Logprobs     []SampleToken `json:"logprobs"`
	WeightsRev   string        `json:"weights_rev"`
	AdapterID    string        `json:"adapter_id,omitempty"`
	Epoch        uint64        `json:"epoch"`
	FinishReason string        `json:"finish_reason"`
}

type AdapterSwapRequest struct {
	ExpectedWeightsRev string               `json:"expected_weights_rev"`
	AdapterID          string               `json:"adapter_id"`
	AdapterPath        string               `json:"adapter_path,omitempty"`
	KVCompat           string               `json:"kv_compat,omitempty"`
	Payload            []byte               `json:"payload,omitempty"`
	Adapters           []*model.LoRAAdapter `json:"-"`
}

type AdapterSwapReceipt struct {
	Swapped        bool   `json:"swapped"`
	PrevWeightsRev string `json:"prev_weights_rev"`
	WeightsRev     string `json:"weights_rev"`
	AdapterID      string `json:"adapter_id"`
	Epoch          uint64 `json:"epoch"`
	KVCompat       string `json:"kv_compat"`
}

type PauseState struct {
	Paused     bool   `json:"paused"`
	InFlight   int64  `json:"in_flight"`
	WeightsRev string `json:"weights_rev"`
	AdapterID  string `json:"adapter_id,omitempty"`
	Epoch      uint64 `json:"epoch"`
}

type SampleFunc func(ctx context.Context, req SampleRequest, weightsRev string) (SampleResponse, error)

type LoopsControlPlane struct {
	mu         sync.Mutex
	wds        *model.WeightDeltaSource
	weightsRev string
	adapterID  string
	epoch      uint64
	paused     atomic.Bool
	inflight   atomic.Int64
	sampleFn   SampleFunc
}

func NewLoopsControlPlane(initialWeightsRev string, wds *model.WeightDeltaSource, sampleFn SampleFunc) *LoopsControlPlane {
	rev := strings.TrimSpace(initialWeightsRev)
	var epoch uint64
	if wds != nil {
		epoch = wds.Epoch()
		if rev == "" {
			rev = wds.Digest()
		}
	}
	if rev == "" {
		rev = "rev-0"
	}
	return &LoopsControlPlane{
		wds:        wds,
		weightsRev: rev,
		epoch:      epoch,
		sampleFn:   sampleFn,
	}
}

func (cp *LoopsControlPlane) WeightsRev() string {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	return cp.weightsRev
}

func (cp *LoopsControlPlane) IsPaused() bool {
	return cp.paused.Load()
}

func (cp *LoopsControlPlane) InFlight() int64 {
	return cp.inflight.Load()
}

func (cp *LoopsControlPlane) BeginRequest() error {
	if cp.paused.Load() {
		return ErrServerPaused
	}
	cp.inflight.Add(1)
	if cp.paused.Load() {
		cp.inflight.Add(-1)
		return ErrServerPaused
	}
	return nil
}

func (cp *LoopsControlPlane) EndRequest() {
	cp.inflight.Add(-1)
}

func (cp *LoopsControlPlane) Pause() PauseState {
	cp.paused.Store(true)
	cp.mu.Lock()
	defer cp.mu.Unlock()
	return PauseState{
		Paused:     true,
		InFlight:   cp.inflight.Load(),
		WeightsRev: cp.weightsRev,
		AdapterID:  cp.adapterID,
		Epoch:      cp.epoch,
	}
}

func (cp *LoopsControlPlane) Resume() PauseState {
	cp.paused.Store(false)
	cp.mu.Lock()
	defer cp.mu.Unlock()
	return PauseState{
		Paused:     false,
		InFlight:   cp.inflight.Load(),
		WeightsRev: cp.weightsRev,
		AdapterID:  cp.adapterID,
		Epoch:      cp.epoch,
	}
}

func (cp *LoopsControlPlane) Status() PauseState {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	return PauseState{
		Paused:     cp.paused.Load(),
		InFlight:   cp.inflight.Load(),
		WeightsRev: cp.weightsRev,
		AdapterID:  cp.adapterID,
		Epoch:      cp.epoch,
	}
}

func (cp *LoopsControlPlane) Sample(ctx context.Context, req SampleRequest) (SampleResponse, error) {
	if err := cp.BeginRequest(); err != nil {
		return SampleResponse{}, err
	}
	defer cp.EndRequest()

	if len(req.PromptTokens) == 0 && strings.TrimSpace(req.Prompt) == "" {
		return SampleResponse{}, fmt.Errorf("%w: prompt or prompt_tokens required", ErrInvalidSampleRequest)
	}

	cp.mu.Lock()
	rev := cp.weightsRev
	adapterID := cp.adapterID
	epoch := cp.epoch
	fn := cp.sampleFn
	cp.mu.Unlock()

	if req.ExpectedWeightsRev != "" && req.ExpectedWeightsRev != rev {
		return SampleResponse{}, fmt.Errorf("%w: expected %q, live %q", ErrWeightsRevMismatch, req.ExpectedWeightsRev, rev)
	}

	if fn != nil {
		resp, err := fn(ctx, req, rev)
		if err != nil {
			return SampleResponse{}, err
		}
		resp.WeightsRev = rev
		resp.AdapterID = adapterID
		resp.Epoch = epoch
		if resp.FinishReason == "" {
			resp.FinishReason = "length"
		}
		return resp, nil
	}

	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 1
	}
	tokens := make([]int, maxTokens)
	logprobs := make([]SampleToken, maxTokens)
	for i := 0; i < maxTokens; i++ {
		tokID := 1 + i
		if len(req.PromptTokens) > 0 {
			tokID = req.PromptTokens[len(req.PromptTokens)-1] + i + 1
		}
		lp := -math.Log(float64(i + 2))
		tokens[i] = tokID
		logprobs[i] = SampleToken{
			TokenID: tokID,
			Logprob: lp,
		}
	}
	return SampleResponse{
		Tokens:       tokens,
		Logprobs:     logprobs,
		WeightsRev:   rev,
		AdapterID:    adapterID,
		Epoch:        epoch,
		FinishReason: "length",
	}, nil
}

// ValidateSafeAdapterPayload rejects Python pickle / PyTorch checkpoint artifacts
// so adapter swaps never execute unsafe pickle deserialization.
func ValidateSafeAdapterPayload(adapterPath string, payload []byte) error {
	ext := strings.ToLower(strings.TrimSpace(filepath.Ext(adapterPath)))
	switch ext {
	case ".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".bin":
		return fmt.Errorf("%w: disallowed extension %q", ErrUnsafePickleRejected, ext)
	}
	if len(payload) >= 2 && payload[0] == 0x80 && payload[1] >= 2 && payload[1] <= 5 {
		return fmt.Errorf("%w: pickle protocol header detected", ErrUnsafePickleRejected)
	}
	if bytes.HasPrefix(payload, []byte("PK\x03\x04")) && ext != ".safetensors" && ext != ".gguf" {
		return fmt.Errorf("%w: zip-wrapped checkpoint archive rejected", ErrUnsafePickleRejected)
	}
	for _, marker := range [][]byte{[]byte("c__builtin__"), []byte("cbuiltins\n"), []byte("cos\n"), []byte("cposix\n")} {
		if bytes.Contains(payload, marker) {
			return fmt.Errorf("%w: pickle global opcode detected", ErrUnsafePickleRejected)
		}
	}
	return nil
}

func (cp *LoopsControlPlane) SwapAdapter(req AdapterSwapRequest) (AdapterSwapReceipt, error) {
	if strings.TrimSpace(req.ExpectedWeightsRev) == "" {
		return AdapterSwapReceipt{}, fmt.Errorf("%w: expected_weights_rev is required for CAS swap", ErrInvalidAdapterSwap)
	}
	if strings.TrimSpace(req.AdapterID) == "" {
		return AdapterSwapReceipt{}, fmt.Errorf("%w: adapter_id is required", ErrInvalidAdapterSwap)
	}
	if err := ValidateSafeAdapterPayload(req.AdapterPath, req.Payload); err != nil {
		return AdapterSwapReceipt{}, err
	}

	kvCompat := model.KVCompatEpochBump
	compatLabel := "epoch_bump"
	switch strings.TrimSpace(req.KVCompat) {
	case "", "epoch_bump":
	case "compatible":
		kvCompat = model.KVCompatCompatible
		compatLabel = "compatible"
	default:
		return AdapterSwapReceipt{}, fmt.Errorf("%w: invalid kv_compat %q", ErrInvalidAdapterSwap, req.KVCompat)
	}

	cp.mu.Lock()
	defer cp.mu.Unlock()

	if req.ExpectedWeightsRev != cp.weightsRev {
		return AdapterSwapReceipt{}, fmt.Errorf("%w: expected %q, live %q", ErrWeightsRevMismatch, req.ExpectedWeightsRev, cp.weightsRev)
	}

	prevRev := cp.weightsRev
	if cp.wds != nil && (len(req.Adapters) > 0 || strings.TrimSpace(req.AdapterPath) != "") {
		var delta model.WeightDelta
		var err error
		if len(req.Adapters) > 0 {
			delta = model.WeightDelta{
				Kind:       model.WeightDeltaLoRAAdapterAdd,
				BaseDigest: cp.wds.Digest(),
				KVCompat:   kvCompat,
				Adapters:   req.Adapters,
			}
		} else {
			delta, err = model.LoadLoRADelta(req.AdapterPath, cp.wds.Digest(), kvCompat)
			if err != nil {
				return AdapterSwapReceipt{}, err
			}
		}
		rec, err := cp.wds.Apply(delta)
		if err != nil {
			return AdapterSwapReceipt{}, err
		}
		cp.epoch = rec.EpochTo
		cp.weightsRev = rec.ResultDigest
		cp.adapterID = req.AdapterID
		return AdapterSwapReceipt{
			Swapped:        true,
			PrevWeightsRev: prevRev,
			WeightsRev:     cp.weightsRev,
			AdapterID:      cp.adapterID,
			Epoch:          cp.epoch,
			KVCompat:       compatLabel,
		}, nil
	}

	cp.epoch++
	h := sha256.New()
	_, _ = h.Write([]byte(prevRev))
	_, _ = h.Write([]byte("|"))
	_, _ = h.Write([]byte(req.AdapterID))
	_, _ = h.Write([]byte("|"))
	_, _ = h.Write([]byte(req.AdapterPath))
	_, _ = h.Write(req.Payload)
	cp.weightsRev = fmt.Sprintf("rev-%d-%s", cp.epoch, hex.EncodeToString(h.Sum(nil))[:12])
	cp.adapterID = req.AdapterID

	return AdapterSwapReceipt{
		Swapped:        true,
		PrevWeightsRev: prevRev,
		WeightsRev:     cp.weightsRev,
		AdapterID:      cp.adapterID,
		Epoch:          cp.epoch,
		KVCompat:       compatLabel,
	}, nil
}
