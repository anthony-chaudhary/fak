package enginekit

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
)

type fakeKernelSlotStager struct {
	entry     string
	pass      bool
	activated atomic.Int32
	disarmed  atomic.Int32
	discarded atomic.Int32
}

type fakeStagedKernel struct {
	st     *fakeKernelSlotStager
	digest string
}

func (f *fakeStagedKernel) Parity() KernelSlotParity {
	matched := 14
	var mismatches []string
	if !f.st.pass {
		matched = 0
		mismatches = []string{"probe 0 n=1 candidate=1 incumbent=0"}
	}
	return KernelSlotParity{
		Probes:     14,
		Matched:    matched,
		Passed:     f.st.pass,
		Mode:       "bit-exact-index",
		Mismatches: mismatches,
	}
}

func (f *fakeStagedKernel) Digest() string { return f.digest }

func (f *fakeStagedKernel) Activate() (uint64, error) {
	f.st.activated.Add(1)
	return uint64(f.st.activated.Load()), nil
}

func (f *fakeStagedKernel) Discard() error {
	f.st.discarded.Add(1)
	return nil
}

func (f *fakeKernelSlotStager) DefaultEntry() string { return f.entry }

func (f *fakeKernelSlotStager) Disarm() error {
	f.disarmed.Add(1)
	return nil
}

func (f *fakeKernelSlotStager) StageKernel(_ context.Context, image []byte, _ string) (StagedKernel, error) {
	return &fakeStagedKernel{st: f, digest: "sha256:test-" + string(rune('0'+len(image)%10))}, nil
}

func TestKernelSlotHotReloadParityRollbackAndMCP(t *testing.T) {
	const slotName = "test_argmax_slot"
	st := &fakeKernelSlotStager{entry: "fak_argmax_f32", pass: true}
	RegisterKernelSlot(slotName, st)
	defer RegisterKernelSlot(slotName, nil)

	eng, err := New("kslot-test", "0.1.0").
		WithHardware(HardwareTarget{Backend: "cuda", Count: 1}).
		WithModel(ModelTarget{ID: "qwen3.8-8b", ContextWindow: 8192}).
		WithUseCase(UseCaseProfile{Audience: "local-dev", UseCase: "kslot-test"}).
		WithComponent(Component{ID: "decode-kernel", Plane: PlaneDecoding}).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	runner := NewRunner(eng, Hooks{})
	runner.RegisterLoader(PlaneDecoding, NewSourceKernelReloader(SourceKernelOptions{Toolchain: "nvcc-ptx"}))
	handler := NewHTTPHandler(runner)

	ptxGood := filepath.Join(t.TempDir(), "good.ptx")
	if err := os.WriteFile(ptxGood, []byte(".version 8.0\n"), 0o644); err != nil {
		t.Fatalf("write good ptx: %v", err)
	}

	callReload := func(path string) (HotReloadReceipt, bool) {
		body, _ := json.Marshal(map[string]any{
			"jsonrpc": "2.0",
			"id":      1,
			"method":  "tools/call",
			"params": map[string]any{
				"name": "engine_reload",
				"arguments": map[string]any{
					"component_id":   "decode-kernel",
					"plane":          "decoding",
					"artifact_path":  path,
					"toolchain":      "nvcc-ptx",
					"require_parity": true,
					"config": map[string]string{
						ConfigKernelSlot: slotName,
					},
				},
			},
		})
		req := httptest.NewRequest(http.MethodPost, "/v1/engine/mcp", bytes.NewReader(body))
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("mcp status = %d body=%s", rec.Code, rec.Body.String())
		}
		var rpc struct {
			Result struct {
				Content []struct {
					Text string `json:"text"`
				} `json:"content"`
				IsError bool `json:"isError"`
			} `json:"result"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &rpc); err != nil {
			t.Fatalf("decode rpc: %v", err)
		}
		var receipt HotReloadReceipt
		if err := json.Unmarshal([]byte(rpc.Result.Content[0].Text), &receipt); err != nil {
			t.Fatalf("decode receipt: %v", err)
		}
		return receipt, rpc.Result.IsError
	}

	recGood, isErr := callReload(ptxGood)
	if isErr || recGood.Status != HotReloadApplied || !recGood.Parity.Passed || recGood.Parity.KernelProbes != 14 || recGood.Parity.KernelMatched != 14 {
		t.Fatalf("good swap unexpected: isErr=%t receipt=%+v", isErr, recGood)
	}
	if st.activated.Load() != 1 {
		t.Fatalf("activated = %d want 1", st.activated.Load())
	}

	st.pass = false
	ptxBad := filepath.Join(t.TempDir(), "bad.ptx")
	if err := os.WriteFile(ptxBad, []byte(".version 8.0\n// bad\n"), 0o644); err != nil {
		t.Fatalf("write bad ptx: %v", err)
	}
	recBad, isErr := callReload(ptxBad)
	if !isErr || recBad.Status != HotReloadRolledBack || !recBad.AutoRolledBack || recBad.Parity.Passed {
		t.Fatalf("bad swap unexpected: isErr=%t receipt=%+v", isErr, recBad)
	}
	if st.activated.Load() != 1 || st.discarded.Load() != 1 {
		t.Fatalf("bad swap activated=%d discarded=%d", st.activated.Load(), st.discarded.Load())
	}

	rb, err := runner.Rollback(context.Background(), 0)
	if err != nil {
		t.Fatalf("Rollback: %v", err)
	}
	if rb.Generation != 1 || st.disarmed.Load() != 1 {
		t.Fatalf("rollback gen=%d disarmed=%d", rb.Generation, st.disarmed.Load())
	}
}

func TestSourceKernelReloaderBuildFlightReleasedOnFailure(t *testing.T) {
	dir := t.TempDir()
	srcPath := filepath.Join(dir, "cand.cu")
	if err := os.WriteFile(srcPath, []byte(`extern "C" __global__ void k_noop() {}`), 0o644); err != nil {
		t.Fatalf("write src: %v", err)
	}

	reloader := NewSourceKernelReloader(SourceKernelOptions{
		CacheDir:  filepath.Join(dir, "cache"),
		Toolchain: "nvcc-ptx",
		BuildCmd:  []string{"nonexistent-nvcc-binary-14717", "{source}", "-o", "{output}"},
	})
	req := HotReloadRequest{
		ComponentID: "decode-kernel",
		Plane:       PlaneHardware,
		SourcePath:  srcPath,
		Toolchain:   "nvcc-ptx",
	}

	if _, _, err := reloader.Precompile(context.Background(), req); err == nil {
		t.Fatal("expected build failure for nonexistent compiler")
	}

	reloader.mu.Lock()
	remaining := len(reloader.inFlight)
	reloader.mu.Unlock()
	if remaining != 0 {
		t.Fatalf("inFlight map leaked %d entries after failed build", remaining)
	}

	if _, _, err := reloader.Precompile(context.Background(), req); err == nil {
		t.Fatal("expected repeat build to fail cleanly rather than wedge")
	}
	reloader.mu.Lock()
	remaining = len(reloader.inFlight)
	reloader.mu.Unlock()
	if remaining != 0 {
		t.Fatalf("inFlight map leaked %d entries after retry", remaining)
	}
}
