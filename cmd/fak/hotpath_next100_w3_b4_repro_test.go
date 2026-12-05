package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/ggufload"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelengine"
)

type pdCountingStreamShip struct {
	tokens      []int
	calls       int
	lastSinkErr error
}

func (s *pdCountingStreamShip) Ship(_ context.Context, _ modelengine.PDShipRequest) (modelengine.PDShipResult, error) {
	return modelengine.PDShipResult{Tokens: append([]int(nil), s.tokens...), DecodeWorker: "decode-0"}, nil
}

func (s *pdCountingStreamShip) ShipStream(_ context.Context, _ modelengine.PDShipRequest, sink modelengine.PDTokenSink) (modelengine.PDShipResult, error) {
	for _, tok := range s.tokens {
		s.calls++
		if err := sink(tok); err != nil {
			s.lastSinkErr = err
			return modelengine.PDShipResult{}, fmt.Errorf("%w: %v", modelengine.ErrPDStreamConsumerStopped, err)
		}
	}
	return modelengine.PDShipResult{Tokens: append([]int(nil), s.tokens...), DecodeWorker: "decode-0"}, nil
}

func openFDCountForRepro(t *testing.T) int {
	t.Helper()
	if runtime.GOOS != "linux" {
		return -1
	}
	entries, err := os.ReadDir("/proc/self/fd")
	if err != nil {
		t.Fatalf("ReadDir(/proc/self/fd): %v", err)
	}
	return len(entries)
}

func TestHotPathNext100Bug29_PostLoadRefusalClosesWeights(t *testing.T) {
	t.Run("metal_streamed_refuse_unsupported_quants", func(t *testing.T) {
		orig := serveMetalAvailable
		t.Cleanup(func() { serveMetalAvailable = orig })
		serveMetalAvailable = func() bool { return true }
		t.Setenv("FAK_Q4K", "")
		t.Setenv("FAK_STREAM_Q4K", "1")
		t.Setenv("FAK_METAL_STREAM_Q4K", "")

		warmPath := createMixedQuantGGUF(t, ggufload.TensorQ4_K)
		warmModel, _, _, _, _, err := loadServeInKernelModelPlacedErr(warmPath, nil, false, false, 2048, nil, 1, nil)
		if err != nil {
			t.Fatalf("warmup load failed: %v", err)
		}
		if err := warmModel.CloseWeights(); err != nil {
			t.Fatalf("warmup CloseWeights: %v", err)
		}
		if err := os.Remove(warmPath); err != nil {
			t.Fatalf("warmup os.Remove(%s): %v", warmPath, err)
		}

		baselineFDs := openFDCountForRepro(t)
		for i := 0; i < 4; i++ {
			path := createMixedQuantGGUF(t, ggufload.TensorIQ3_XXS)
			mm, _, _, _, _, err := loadServeInKernelModelPlacedErr(path, nil, false, false, 2048, nil, 1, nil)
			if err == nil {
				if mm != nil {
					_ = mm.CloseWeights()
				}
				t.Fatalf("iter %d: expected quant capability refusal, got nil", i)
			}
			var refusal *fakmodel.LoadQuantCapabilityRefusal
			if !errors.As(err, &refusal) {
				t.Fatalf("iter %d: error = %T (%v), want *model.LoadQuantCapabilityRefusal", i, err, err)
			}
			if mm != nil {
				_ = mm.CloseWeights()
				t.Fatalf("iter %d: expected nil model on refusal", i)
			}
			if err := os.Remove(path); err != nil {
				t.Fatalf("iter %d: os.Remove(%s) failed (leaked weight handle): %v", i, path, err)
			}
		}
		if runtime.GOOS == "linux" {
			afterFDs := openFDCountForRepro(t)
			if afterFDs > baselineFDs {
				t.Fatalf("FD leak detected: baseline=%d after=%d", baselineFDs, afterFDs)
			}
		}
	})

	t.Run("load_resident_q4k_device_err_refuse_unsupported_quants", func(t *testing.T) {
		baselineFDs := openFDCountForRepro(t)
		for i := 0; i < 4; i++ {
			path := createMixedQuantGGUF(t, ggufload.TensorIQ3_XXS)
			mm, _, _, _, _, err := loadResidentQ4KDeviceErr(path, time.Now(), nil, nil, nil, ggufload.WithStreamedDenseQ4K(true))
			if err == nil {
				if mm != nil {
					_ = mm.CloseWeights()
				}
				t.Fatalf("iter %d: expected quant capability refusal, got nil", i)
			}
			if mm != nil {
				_ = mm.CloseWeights()
				t.Fatalf("iter %d: expected nil model on refusal", i)
			}
			if err := os.Remove(path); err != nil {
				t.Fatalf("iter %d: os.Remove(%s) failed (leaked weight handle): %v", i, path, err)
			}
		}
		if runtime.GOOS == "linux" {
			afterFDs := openFDCountForRepro(t)
			if afterFDs > baselineFDs {
				t.Fatalf("FD leak detected: baseline=%d after=%d", baselineFDs, afterFDs)
			}
		}
	})

	t.Run("cpu_offload_moe_static_placement_failure", func(t *testing.T) {
		v41PackedTestEnv(t)
		t.Setenv(fakmodel.MoEStaticPlacementEnvVar, "1")
		t.Setenv("FAK_STREAM_Q4K", "1")
		be := newNonHaloCUDARingBackend(64<<20, 64<<20)
		fit := serveFitBudget{Base: 64 << 20, Headroom: serveGGUFDeviceHeadroom}
		baselineFDs := openFDCountForRepro(t)
		for i := 0; i < 4; i++ {
			path := filepath.Join(t.TempDir(), fmt.Sprintf("moe-static-%d.gguf", i))
			if err := os.WriteFile(path, nonHaloRingMixedMoEGGUF(t, 2, 256, 256), 0o600); err != nil {
				t.Fatal(err)
			}
			mm, _, _, _, _, err := loadServeInKernelModelPlacedErr(path, be, true, false, 64, nil, 1, &fit)
			if err == nil {
				if mm != nil {
					_ = mm.CloseWeights()
				}
				t.Fatalf("iter %d: expected MoE static placement error, got nil", i)
			}
			if mm != nil {
				_ = mm.CloseWeights()
				t.Fatalf("iter %d: expected nil model on static placement refusal", i)
			}
			if err := os.Remove(path); err != nil {
				t.Fatalf("iter %d: os.Remove(%s) failed (leaked weight handle): %v", i, path, err)
			}
		}
		if runtime.GOOS == "linux" {
			afterFDs := openFDCountForRepro(t)
			if afterFDs > baselineFDs {
				t.Fatalf("FD leak detected: baseline=%d after=%d", baselineFDs, afterFDs)
			}
		}
	})
}

func TestHotPathNext100Bug30_PDChatStreamStopsTransportOnProjectionStop(t *testing.T) {
	t.Run("max_tokens_1_halts_stream_early", func(t *testing.T) {
		ship := &pdCountingStreamShip{tokens: []int{'a', 'b', 'c', 'd', 'e'}}
		h, cleanup := newPDTestHandler(t, ship)
		defer cleanup()

		rec := postPDChat(t, h, `{"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":1}`)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200 (%s)", rec.Code, rec.Body.String())
		}
		if ship.calls != 2 {
			t.Fatalf("ShipStream emitted %d tokens before stopping, want 2 (stop on first rejected token)", ship.calls)
		}
		if !errors.Is(ship.lastSinkErr, modelengine.ErrPDStreamConsumerStopped) {
			t.Fatalf("sink error = %v, want errors.Is(_, ErrPDStreamConsumerStopped)", ship.lastSinkErr)
		}
		chunks, doneFlag, raws := parsePDSSEReplay(t, rec.Body.String())
		if len(raws) > 0 || !doneFlag {
			t.Fatalf("SSE replay malformed=%v done=%v:\n%s", raws, doneFlag, rec.Body.String())
		}
		if len(chunks) != 2 || chunks[0].Choices[0].Delta.Content != "a" {
			t.Fatalf("unexpected SSE chunks: %+v", chunks)
		}
		last := chunks[len(chunks)-1]
		if last.Choices[0].FinishReason == nil || *last.Choices[0].FinishReason != "length" {
			t.Fatalf("finish_reason = %v, want length", last.Choices[0].FinishReason)
		}
		if last.Usage == nil || last.Usage.CompletionTokens != 1 {
			t.Fatalf("usage = %+v, want completion_tokens 1", last.Usage)
		}
	})

	t.Run("eos_token_halts_stream_early", func(t *testing.T) {
		cfg := modelengine.SyntheticConfig()
		cfg.EOSTokenID = '!'
		cluster := modelengine.NewNativePDCluster(fakmodel.NewSynthetic(cfg), 1)
		defer cluster.Close()
		ship := &pdCountingStreamShip{tokens: []int{'x', '!', 'y', 'z'}}
		h := &servePDChatHandler{
			cluster:          cluster,
			ship:             ship,
			encode:           pdByteEncode,
			decode:           pdByteDecode,
			newStreamDecoder: func() pdStreamDecoder { return &pdByteStreamDecoder{} },
			modelLabel:       "pd-test",
		}

		rec := postPDChat(t, h, `{"messages":[{"role":"user","content":"hi"}],"stream":true}`)
		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200 (%s)", rec.Code, rec.Body.String())
		}
		if ship.calls != 2 {
			t.Fatalf("ShipStream emitted %d tokens before stopping, want 2 (stop on EOS)", ship.calls)
		}
		if !errors.Is(ship.lastSinkErr, modelengine.ErrPDStreamConsumerStopped) {
			t.Fatalf("sink error = %v, want errors.Is(_, ErrPDStreamConsumerStopped)", ship.lastSinkErr)
		}
		chunks, doneFlag, raws := parsePDSSEReplay(t, rec.Body.String())
		if len(raws) > 0 || !doneFlag {
			t.Fatalf("SSE replay malformed=%v done=%v:\n%s", raws, doneFlag, rec.Body.String())
		}
		var content strings.Builder
		for _, ch := range chunks[:len(chunks)-1] {
			content.WriteString(ch.Choices[0].Delta.Content)
		}
		if content.String() != "x" {
			t.Fatalf("content = %q, want x", content.String())
		}
		last := chunks[len(chunks)-1]
		if last.Choices[0].FinishReason == nil || *last.Choices[0].FinishReason != "stop" {
			t.Fatalf("finish_reason = %v, want stop", last.Choices[0].FinishReason)
		}
		if last.Usage == nil || last.Usage.CompletionTokens != 1 {
			t.Fatalf("usage = %+v, want completion_tokens 1", last.Usage)
		}
	})
}
