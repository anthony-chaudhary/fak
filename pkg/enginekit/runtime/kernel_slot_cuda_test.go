//go:build cuda && cgo

package runtime_test

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/runtime"
)

type liveCUDAHotSwapReceipt struct {
	Schema                    string                    `json:"schema"`
	Model                     string                    `json:"model"`
	Backend                   string                    `json:"backend"`
	KernelSlot                string                    `json:"kernel_slot"`
	MaxTokens                 int                       `json:"max_tokens"`
	BaseTokens                []int                     `json:"base_tokens"`
	AfterSwapTokens           []int                     `json:"after_swap_tokens"`
	PostRollbackTokens        []int                     `json:"post_rollback_tokens"`
	TokensMatched             int                       `json:"tokens_matched"`
	TokensTotal               int                       `json:"tokens_total"`
	PostRollbackTokensMatched int                       `json:"post_rollback_tokens_matched"`
	BaseDecodeTokPerSec       float64                   `json:"base_decode_tok_per_sec"`
	AfterSwapDecodeTokPerSec  float64                   `json:"after_swap_decode_tok_per_sec"`
	SlotLaunchesAfterSwap     uint64                    `json:"slot_launches_after_swap"`
	WeightAllocsBefore        int64                     `json:"weight_allocs_before"`
	WeightAllocsAfter         int64                     `json:"weight_allocs_after"`
	WeightLiveBytesBefore     int64                     `json:"weight_live_bytes_before"`
	WeightLiveBytesAfter      int64                     `json:"weight_live_bytes_after"`
	WeightReuploadBytes       int64                     `json:"weight_reupload_bytes"`
	GoodSwapParityProbes      int                       `json:"good_swap_parity_probes"`
	GoodSwapParityMatched     int                       `json:"good_swap_parity_matched"`
	GoodSwapGeneration        uint64                    `json:"good_swap_generation"`
	BadSwapStatus             enginekit.HotReloadStatus `json:"bad_swap_status"`
	BadSwapAutoRolledBack     bool                      `json:"bad_swap_auto_rolled_back"`
	BadSwapRollbackEventSeen  bool                      `json:"bad_swap_rollback_event_seen"`
	SlotRejectedCount         uint64                    `json:"slot_rejected_count"`
	SlotUnloadErrors          uint64                    `json:"slot_unload_errors"`
}

func TestLiveCUDAKernelHotSwap(t *testing.T) {
	ggufPath := os.Getenv("FAK_LIVE_CUDA_HOTSWAP_GGUF")
	if ggufPath == "" {
		t.Skip("set FAK_LIVE_CUDA_HOTSWAP_GGUF to run live CUDA kernel hot-swap witness")
	}

	ctx := context.Background()
	rt, err := runtime.Open(ctx, runtime.Config{
		Backend:       runtime.BackendCUDA,
		GGUFPath:      ggufPath,
		ContextWindow: 2048,
	})
	if err != nil {
		t.Fatalf("runtime.Open: %v", err)
	}
	defer func() {
		if err := rt.Close(); err != nil {
			t.Fatalf("runtime.Close: %v", err)
		}
	}()

	eng, err := enginekit.New("live-cuda-hotswap", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: string(rt.Backend()), Count: 1}).
		WithModel(enginekit.ModelTarget{ID: filepath.Base(ggufPath), Format: "gguf", ContextWindow: 2048}).
		WithUseCase(enginekit.UseCaseProfile{Audience: "local-dev", UseCase: "live-cuda-hotswap"}).
		WithComponent(enginekit.Component{ID: "decode-kernel", Plane: enginekit.PlaneDecoding}).
		WithCyber(enginekit.CyberPolicy{Posture: enginekit.CyberDefaultOpen, SignedReceipts: true}).
		Build()
	if err != nil {
		t.Fatalf("enginekit.Build: %v", err)
	}

	cacheDir := filepath.Join(t.TempDir(), "ptx-cache")
	runner := enginekit.NewRunner(eng, rt.Hooks())
	runner.RegisterLoader(enginekit.PlaneDecoding, enginekit.NewSourceKernelReloader(enginekit.SourceKernelOptions{
		CacheDir:  cacheDir,
		Toolchain: "nvcc-ptx",
		Timeout:   60 * time.Second,
	}))
	handler := enginekit.NewHTTPHandler(runner)

	const prompt = "<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n<|im_start|>user\nWrite a Go function ReverseInts that reverses an int slice in place, and show a main function calling it.<|im_end|>\n<|im_start|>assistant\nfunc ReverseInts"
	const maxTokens = 64

	if _, err := runner.ExecuteTurn(ctx, enginekit.TurnRequest{
		SessionID: "warmup",
		TenantID:  "witness",
		Prompt:    prompt,
		MaxTokens: 4,
	}); err != nil {
		t.Fatalf("warmup ExecuteTurn: %v", err)
	}

	weightsBefore, ok := rt.DeviceWeights()
	if !ok || weightsBefore.LiveBytes <= 0 {
		t.Fatalf("expected non-zero resident device weights before swap, ok=%t weights=%+v", ok, weightsBefore)
	}
	slotBefore, ok := rt.KernelSlot("argmax_f32")
	if !ok {
		t.Fatal("argmax_f32 kernel slot not registered")
	}
	if slotBefore.Armed || slotBefore.Launches != 0 {
		t.Fatalf("expected unarmed zero-launch baseline slot, got %+v", slotBefore)
	}

	if _, err := runner.ExecuteTurn(ctx, enginekit.TurnRequest{
		SessionID: "baseline",
		TenantID:  "witness",
		Prompt:    prompt,
		MaxTokens: maxTokens,
	}); err != nil {
		t.Fatalf("baseline ExecuteTurn: %v", err)
	}
	baseTurn, ok := rt.LastDeviceTurn()
	if !ok || len(baseTurn.Tokens) < 16 || baseTurn.DecodeTokPerSec <= 0 {
		t.Fatalf("expected multi-token baseline device turn (>=16 tokens), ok=%t turn=%+v", ok, baseTurn)
	}

	goodCU := filepath.Join(t.TempDir(), "good_argmax.cu")
	goodSrc := `extern "C" __global__ void fak_argmax_f32(const float *L, int n, int *outIdx) {
  __shared__ float wv[8];
  __shared__ int   wi[8];
  int tid = (int)threadIdx.x;
  bool has = (tid < n);
  float bv = has ? L[tid] : 0.0f;
  int bi = tid;
  for (int i = tid + (int)blockDim.x; i < n; i += (int)blockDim.x) {
    float v = L[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  int lane = tid & 31;
  int warp = tid >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, bv, offset);
    int oi = __shfl_down_sync(0xffffffffu, bi, offset);
    bool ohas = __shfl_down_sync(0xffffffffu, has ? 1 : 0, offset) != 0;
    if (ohas && (!has || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
      has = true;
    }
  }
  if (lane == 0) {
    wv[warp] = bv;
    wi[warp] = has ? bi : -1;
  }
  __syncthreads();
  if (warp == 0) {
    has = (tid < 8 && wi[tid] >= 0);
    bv = has ? wv[tid] : 0.0f;
    bi = has ? wi[tid] : 0;
    for (int offset = 4; offset > 0; offset >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, bv, offset);
      int oi = __shfl_down_sync(0xffffffffu, bi, offset);
      bool ohas = __shfl_down_sync(0xffffffffu, has ? 1 : 0, offset) != 0;
      if (ohas && (!has || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
        has = true;
      }
    }
    if (tid == 0) {
      *outIdx = has ? bi : 0;
    }
  }
}
`
	if err := os.WriteFile(goodCU, []byte(goodSrc), 0o644); err != nil {
		t.Fatalf("write good_argmax.cu: %v", err)
	}

	callMCPReload := func(sourcePath string) (enginekit.HotReloadReceipt, bool) {
		body, _ := json.Marshal(map[string]any{
			"jsonrpc": "2.0",
			"id":      1,
			"method":  "tools/call",
			"params": map[string]any{
				"name": "engine_reload",
				"arguments": map[string]any{
					"component_id":   "decode-kernel",
					"plane":          "decoding",
					"source_path":    sourcePath,
					"toolchain":      "nvcc-ptx",
					"require_parity": true,
					"probe_prompts":  []string{"hello"},
					"config": map[string]string{
						enginekit.ConfigKernelSlot: "argmax_f32",
					},
				},
			},
		})
		req := httptest.NewRequest(http.MethodPost, "/v1/engine/mcp", bytes.NewReader(body))
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("MCP HTTP status=%d body=%s", rec.Code, rec.Body.String())
		}
		var rpc struct {
			Result struct {
				Content []struct {
					Text string `json:"text"`
				} `json:"content"`
				IsError bool `json:"isError"`
			} `json:"result"`
			Error *struct {
				Code    int    `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &rpc); err != nil {
			t.Fatalf("decode MCP response: %v body=%s", err, rec.Body.String())
		}
		if rpc.Error != nil {
			t.Fatalf("MCP RPC error: %+v", rpc.Error)
		}
		var receipt enginekit.HotReloadReceipt
		if err := json.Unmarshal([]byte(rpc.Result.Content[0].Text), &receipt); err != nil {
			t.Fatalf("decode HotReloadReceipt: %v raw=%s", err, rpc.Result.Content[0].Text)
		}
		return receipt, rpc.Result.IsError
	}

	goodRec, goodErr := callMCPReload(goodCU)
	if goodErr || goodRec.Status != enginekit.HotReloadApplied || !goodRec.Parity.Passed || goodRec.Parity.KernelProbes == 0 || goodRec.Parity.KernelMatched != goodRec.Parity.KernelProbes {
		t.Fatalf("good PTX MCP reload failed: isErr=%t receipt=%+v", goodErr, goodRec)
	}
	slotAfterSwap, _ := rt.KernelSlot("argmax_f32")
	if !slotAfterSwap.Armed || slotAfterSwap.Generation != 1 {
		t.Fatalf("expected armed slot gen 1 after swap, got %+v", slotAfterSwap)
	}

	if _, err := runner.ExecuteTurn(ctx, enginekit.TurnRequest{
		SessionID: "after-swap",
		TenantID:  "witness",
		Prompt:    prompt,
		MaxTokens: maxTokens,
	}); err != nil {
		t.Fatalf("after-swap ExecuteTurn: %v", err)
	}
	afterTurn, _ := rt.LastDeviceTurn()
	weightsAfter, _ := rt.DeviceWeights()
	slotPostDecode, _ := rt.KernelSlot("argmax_f32")

	minExpectedLaunches := uint64(len(afterTurn.Tokens) - 1)
	if minExpectedLaunches < 15 || slotPostDecode.Launches < minExpectedLaunches {
		t.Fatalf("slot launches=%d < expected %d (PTX kernel did not execute multi-token decode)", slotPostDecode.Launches, minExpectedLaunches)
	}
	if afterTurn.DecodeTokPerSec <= 0 {
		t.Fatalf("expected positive post-swap decode tok/s, got %+v", afterTurn)
	}
	if !slices.Equal(afterTurn.Tokens, baseTurn.Tokens) {
		t.Fatalf("greedy token mismatch after PTX swap: got=%v want=%v", afterTurn.Tokens, baseTurn.Tokens)
	}
	if weightsAfter.Allocs != weightsBefore.Allocs || weightsAfter.LiveBytes != weightsBefore.LiveBytes {
		t.Fatalf("weights changed across live swap: before=%+v after=%+v", weightsBefore, weightsAfter)
	}

	badCU := filepath.Join(t.TempDir(), "bad_argmax.cu")
	badSrc := `extern "C" __global__ void fak_argmax_f32(const float *L, int n, int *outIdx) {
  if ((int)threadIdx.x == 0) {
    *outIdx = (n > 1 ? 1 : 0);
  }
}
`
	if err := os.WriteFile(badCU, []byte(badSrc), 0o644); err != nil {
		t.Fatalf("write bad_argmax.cu: %v", err)
	}
	badRec, badErr := callMCPReload(badCU)
	if !badErr || badRec.Status != enginekit.HotReloadRolledBack || !badRec.AutoRolledBack || badRec.Parity.Passed {
		t.Fatalf("expected parity rejection + auto-rollback for bad PTX, isErr=%t receipt=%+v", badErr, badRec)
	}

	rollbackSeen := false
	for _, h := range runner.Components().History {
		if h.Status == enginekit.HotReloadRolledBack && h.AutoRolledBack {
			rollbackSeen = true
			break
		}
	}
	if !rollbackSeen {
		t.Fatal("expected auto-rolled back receipt in runner history after broken PTX")
	}

	slotPostBad, _ := rt.KernelSlot("argmax_f32")
	if !slotPostBad.Armed || slotPostBad.Generation != 1 || slotPostBad.Rejected < 1 {
		t.Fatalf("unexpected slot state after bad PTX rejection: %+v", slotPostBad)
	}

	if _, err := runner.ExecuteTurn(ctx, enginekit.TurnRequest{
		SessionID: "post-rollback",
		TenantID:  "witness",
		Prompt:    prompt,
		MaxTokens: maxTokens,
	}); err != nil {
		t.Fatalf("post-rollback ExecuteTurn: %v", err)
	}
	postRollbackTurn, _ := rt.LastDeviceTurn()
	if !slices.Equal(postRollbackTurn.Tokens, baseTurn.Tokens) {
		t.Fatalf("post-rollback token mismatch: got=%v want=%v", postRollbackTurn.Tokens, baseTurn.Tokens)
	}

	if _, err := runner.Rollback(ctx, 0); err != nil {
		t.Fatalf("runner.Rollback: %v", err)
	}
	slotDisarmed, _ := rt.KernelSlot("argmax_f32")
	if slotDisarmed.Armed || slotDisarmed.UnloadErrors != 0 {
		t.Fatalf("expected clean disarm + 0 unload errors, got %+v", slotDisarmed)
	}

	if outPath := os.Getenv("FAK_LIVE_CUDA_HOTSWAP_RECEIPT_OUT"); outPath != "" {
		matched := 0
		for i := 0; i < len(baseTurn.Tokens) && i < len(afterTurn.Tokens); i++ {
			if baseTurn.Tokens[i] == afterTurn.Tokens[i] {
				matched++
			}
		}
		postMatched := 0
		for i := 0; i < len(baseTurn.Tokens) && i < len(postRollbackTurn.Tokens); i++ {
			if baseTurn.Tokens[i] == postRollbackTurn.Tokens[i] {
				postMatched++
			}
		}
		receipt := liveCUDAHotSwapReceipt{
			Schema:                    "fak.enginekit.live-cuda-hotswap/v1",
			Model:                     filepath.Base(ggufPath),
			Backend:                   string(rt.Backend()),
			KernelSlot:                "argmax_f32",
			MaxTokens:                 maxTokens,
			BaseTokens:                baseTurn.Tokens,
			AfterSwapTokens:           afterTurn.Tokens,
			PostRollbackTokens:        postRollbackTurn.Tokens,
			TokensMatched:             matched,
			TokensTotal:               len(baseTurn.Tokens),
			PostRollbackTokensMatched: postMatched,
			BaseDecodeTokPerSec:       baseTurn.DecodeTokPerSec,
			AfterSwapDecodeTokPerSec:  afterTurn.DecodeTokPerSec,
			SlotLaunchesAfterSwap:     slotPostDecode.Launches,
			WeightAllocsBefore:        weightsBefore.Allocs,
			WeightAllocsAfter:         weightsAfter.Allocs,
			WeightLiveBytesBefore:     weightsBefore.LiveBytes,
			WeightLiveBytesAfter:      weightsAfter.LiveBytes,
			WeightReuploadBytes:       weightsAfter.LiveBytes - weightsBefore.LiveBytes,
			GoodSwapParityProbes:      goodRec.Parity.KernelProbes,
			GoodSwapParityMatched:     goodRec.Parity.KernelMatched,
			GoodSwapGeneration:        slotAfterSwap.Generation,
			BadSwapStatus:             badRec.Status,
			BadSwapAutoRolledBack:     badRec.AutoRolledBack,
			BadSwapRollbackEventSeen:  rollbackSeen,
			SlotRejectedCount:         slotPostBad.Rejected,
			SlotUnloadErrors:          slotDisarmed.UnloadErrors,
		}
		raw, err := json.MarshalIndent(receipt, "", "  ")
		if err != nil {
			t.Fatalf("marshal receipt: %v", err)
		}
		if err := os.WriteFile(outPath, raw, 0o644); err != nil {
			t.Fatalf("write receipt %s: %v", outPath, err)
		}
	}
}
