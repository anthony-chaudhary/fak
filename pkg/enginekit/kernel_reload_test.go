package enginekit

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

func writeTestKernelSource(t *testing.T, dir, name, textPrefix string, tau float64) string {
	t.Helper()
	src := fmt.Sprintf(`package main

import (
	"encoding/json"
	"os"
)

type req struct {
	Prompt    string `+"`json:\"prompt\"`"+`
	MaxTokens int    `+"`json:\"max_tokens\"`"+`
}

type resp struct {
	Text        string  `+"`json:\"text\"`"+`
	Tokens      int     `+"`json:\"tokens\"`"+`
	TauMsPerTok float64 `+"`json:\"tau_ms_per_tok\"`"+`
	TTFTMs      float64 `+"`json:\"ttft_ms\"`"+`
	KVPressure  float64 `+"`json:\"kv_pressure\"`"+`
}

func main() {
	var r req
	if err := json.NewDecoder(os.Stdin).Decode(&r); err != nil {
		os.Exit(2)
	}
	toks := r.MaxTokens
	if toks <= 0 {
		toks = 4
	}
	out := resp{
		Text:        %q + r.Prompt,
		Tokens:      toks,
		TauMsPerTok: %v,
		TTFTMs:      10.0,
		KVPressure:  0.1,
	}
	_ = json.NewEncoder(os.Stdout).Encode(out)
}
`, textPrefix, tau)

	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
		t.Fatalf("write %s: %v", p, err)
	}
	return p
}

func TestSourceKernelReloaderE2EHTTP(t *testing.T) {
	srcDir := t.TempDir()
	cacheDir := filepath.Join(t.TempDir(), "kernel-cache")

	v1Path := writeTestKernelSource(t, srcDir, "kernel_v1.go", "same:", 10.0)
	v2Path := writeTestKernelSource(t, srcDir, "kernel_v2.go", "same:", 2.5)
	badPath := writeTestKernelSource(t, srcDir, "kernel_bad.go", "bad:", 1.0)

	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, Hooks{})
	r.RegisterLoader(PlaneDecoding, NewSourceKernelReloader(SourceKernelOptions{CacheDir: cacheDir}))
	h := NewHTTPHandler(r)

	postJSON := func(path string, body any) *httptest.ResponseRecorder {
		raw, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("marshal %s: %v", path, err)
		}
		req := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(raw))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}

	resV1 := postJSON("/v1/engine/components/reload", HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		SourcePath:  v1Path,
	})
	if resV1.Code != http.StatusOK {
		t.Fatalf("v1 reload status = %d, body = %s", resV1.Code, resV1.Body.String())
	}
	if resV1.Header().Get("X-Fak-Engine-Generation") != "2" {
		t.Fatalf("X-Fak-Engine-Generation = %q, want 2", resV1.Header().Get("X-Fak-Engine-Generation"))
	}

	resV2 := postJSON("/v1/engine/components/reload", HotReloadRequest{
		ComponentID:   "decode-v1",
		Plane:         PlaneDecoding,
		SourcePath:    v2Path,
		RequireParity: true,
	})
	if resV2.Code != http.StatusOK {
		t.Fatalf("v2 reload status = %d, body = %s", resV2.Code, resV2.Body.String())
	}
	var recV2 HotReloadReceipt
	if err := json.Unmarshal(resV2.Body.Bytes(), &recV2); err != nil {
		t.Fatalf("decode v2 receipt: %v", err)
	}
	if recV2.Status != HotReloadApplied || recV2.Delta.Verdict != VerdictImproved || recV2.Delta.SpeedupX < 3.5 {
		t.Fatalf("unexpected v2 receipt: %+v", recV2)
	}
	if !recV2.Parity.Checked || !recV2.Parity.Passed || recV2.ArtifactDigest == "" {
		t.Fatalf("unexpected v2 parity/digest: %+v", recV2)
	}

	resBad := postJSON("/v1/engine/components/reload", HotReloadRequest{
		ComponentID:   "decode-v1",
		Plane:         PlaneDecoding,
		SourcePath:    badPath,
		RequireParity: true,
	})
	if resBad.Code != http.StatusConflict {
		t.Fatalf("bad reload status = %d, want 409, body = %s", resBad.Code, resBad.Body.String())
	}
	var recBad HotReloadReceipt
	if err := json.Unmarshal(resBad.Body.Bytes(), &recBad); err != nil {
		t.Fatalf("decode bad receipt: %v", err)
	}
	if recBad.Status != HotReloadRejected || recBad.Parity.Passed {
		t.Fatalf("unexpected bad receipt: %+v", recBad)
	}
	if r.Generation() != 3 {
		t.Fatalf("Generation() = %d, want 3 after rejected reload", r.Generation())
	}

	resRB := postJSON("/v1/engine/components/rollback", map[string]any{"generation": 2})
	if resRB.Code != http.StatusOK {
		t.Fatalf("rollback status = %d, body = %s", resRB.Code, resRB.Body.String())
	}
	if resRB.Header().Get("X-Fak-Engine-Generation") != "2" {
		t.Fatalf("X-Fak-Engine-Generation = %q, want 2", resRB.Header().Get("X-Fak-Engine-Generation"))
	}

	chatReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{"messages":[{"role":"user","content":"ping"}],"max_tokens":4}`))
	chatRec := httptest.NewRecorder()
	h.ServeHTTP(chatRec, chatReq)
	if chatRec.Code != http.StatusOK {
		t.Fatalf("chat status = %d, body = %s", chatRec.Code, chatRec.Body.String())
	}
	var chatResp chatCompletionResponse
	if err := json.Unmarshal(chatRec.Body.Bytes(), &chatResp); err != nil {
		t.Fatalf("decode chat: %v", err)
	}
	if chatResp.Choices[0].Message.Content != "same:ping" || chatResp.FakReceipt.Generation != 2 {
		t.Fatalf("unexpected chat response after rollback: %+v", chatResp)
	}
}

func TestSourceKernelReloaderDefaultLoaderAndArtifact(t *testing.T) {
	srcDir := t.TempDir()
	v1Path := writeTestKernelSource(t, srcDir, "kernel_default.go", "def:", 5.0)

	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, Hooks{})

	rec, err := r.HotReload(context.Background(), HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneHardware,
		SourcePath:  v1Path,
	})
	if err != nil {
		t.Fatalf("HotReload default loader: %v", err)
	}
	if rec.Status != HotReloadApplied || rec.ArtifactDigest == "" {
		t.Fatalf("unexpected receipt: %+v", rec)
	}
}

func TestSourceKernelReloaderCustomBuildCmdAndToolchain(t *testing.T) {
	srcDir := t.TempDir()
	v1Path := writeTestKernelSource(t, srcDir, "kernel_custom.go", "custom:", 4.0)

	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, Hooks{})
	r.RegisterLoader(PlaneHardware, NewSourceKernelReloader(SourceKernelOptions{CacheDir: filepath.Join(srcDir, "cache")}))

	rec, err := r.HotReload(context.Background(), HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneHardware,
		SourcePath:  v1Path,
		Toolchain:   "custom",
		BuildCmd:    []string{"go", "build", "-o", "{output}", "{source}"},
	})
	if err != nil {
		t.Fatalf("HotReload custom BuildCmd: %v", err)
	}
	if rec.Status != HotReloadApplied || rec.ArtifactDigest == "" {
		t.Fatalf("unexpected custom build receipt: %+v", rec)
	}

	if _, err := r.HotReload(context.Background(), HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneHardware,
		SourcePath:  v1Path,
		Toolchain:   "unknown-tc",
	}); err == nil {
		t.Fatal("expected error for unsupported toolchain")
	}
}

func writePersistentTestKernelSource(t *testing.T, dir, name, textPrefix string, tau float64) string {
	t.Helper()
	src := fmt.Sprintf(`package main

import (
	"encoding/json"
	"os"
)

type req struct {
	Prompt    string `+"`json:\"prompt\"`"+`
	MaxTokens int    `+"`json:\"max_tokens\"`"+`
}

type resp struct {
	Text        string  `+"`json:\"text\"`"+`
	Tokens      int     `+"`json:\"tokens\"`"+`
	TauMsPerTok float64 `+"`json:\"tau_ms_per_tok\"`"+`
	TTFTMs      float64 `+"`json:\"ttft_ms\"`"+`
	KVPressure  float64 `+"`json:\"kv_pressure\"`"+`
}

func main() {
	dec := json.NewDecoder(os.Stdin)
	enc := json.NewEncoder(os.Stdout)
	for {
		var r req
		if err := dec.Decode(&r); err != nil {
			return
		}
		toks := r.MaxTokens
		if toks <= 0 {
			toks = 4
		}
		_ = enc.Encode(resp{
			Text:        %q + r.Prompt,
			Tokens:      toks,
			TauMsPerTok: %v,
			TTFTMs:      8.0,
			KVPressure:  0.1,
		})
	}
}
`, textPrefix, tau)

	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
		t.Fatalf("write %s: %v", p, err)
	}
	return p
}

func TestSourceKernelReloaderPersistentWorkerAndClose(t *testing.T) {
	srcDir := t.TempDir()
	cacheDir := filepath.Join(t.TempDir(), "kernel-cache")
	srcPath := writePersistentTestKernelSource(t, srcDir, "persist.go", "persist:", 3.0)

	reloader := NewSourceKernelReloader(SourceKernelOptions{
		CacheDir:         cacheDir,
		PersistentWorker: true,
	})
	loaded, err := reloader.Load(context.Background(), HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		SourcePath:  srcPath,
	}, EngineSpec{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if loaded.Close == nil {
		t.Fatal("expected non-nil Close for persistent worker")
	}

	for i := 0; i < 4; i++ {
		res, err := loaded.Hooks.DecodeStep(context.Background(), EngineSpec{}, TurnRequest{
			Prompt:    fmt.Sprintf("p%d", i),
			MaxTokens: 4,
		}, ScheduleDecision{BatchSize: 1}, ControlState{KVTier: "fp16"})
		if err != nil {
			t.Fatalf("turn %d failed: %v", i, err)
		}
		if res.Text != fmt.Sprintf("persist:p%d", i) {
			t.Fatalf("turn %d text = %q", i, res.Text)
		}
	}

	if err := loaded.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := loaded.Hooks.DecodeStep(context.Background(), EngineSpec{}, TurnRequest{
		Prompt:    "after-close",
		MaxTokens: 4,
	}, ScheduleDecision{BatchSize: 1}, ControlState{KVTier: "fp16"}); err == nil {
		t.Fatal("expected error after worker Close")
	}
}

func TestSourceKernelReloaderPersistentWorkerFallbackToOneShot(t *testing.T) {
	srcDir := t.TempDir()
	cacheDir := filepath.Join(t.TempDir(), "kernel-cache")
	srcPath := writeTestKernelSource(t, srcDir, "oneshot.go", "oneshot:", 4.0)

	reloader := NewSourceKernelReloader(SourceKernelOptions{
		CacheDir:         cacheDir,
		PersistentWorker: true,
	})
	loaded, err := reloader.Load(context.Background(), HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		SourcePath:  srcPath,
	}, EngineSpec{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer loaded.Close()

	for i := 0; i < 3; i++ {
		res, err := loaded.Hooks.DecodeStep(context.Background(), EngineSpec{}, TurnRequest{
			Prompt:    fmt.Sprintf("turn-%d", i),
			MaxTokens: 4,
		}, ScheduleDecision{BatchSize: 1}, ControlState{KVTier: "fp16"})
		if err != nil {
			t.Fatalf("turn %d failed with fallback: %v", i, err)
		}
		if res.Text != fmt.Sprintf("oneshot:turn-%d", i) {
			t.Fatalf("turn %d text = %q", i, res.Text)
		}
	}
}

func TestSourceKernelReloaderSingleflightPrecompile(t *testing.T) {
	srcDir := t.TempDir()
	cacheDir := filepath.Join(t.TempDir(), "kernel-cache")
	srcPath := writeTestKernelSource(t, srcDir, "sf.go", "sf:", 3.5)

	reloader := NewSourceKernelReloader(SourceKernelOptions{CacheDir: cacheDir})
	req := HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		SourcePath:  srcPath,
	}

	const workers = 4
	bins := make([]string, workers)
	digests := make([]string, workers)
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			bins[idx], digests[idx], errs[idx] = reloader.Precompile(context.Background(), req)
		}(i)
	}
	wg.Wait()

	for i := 0; i < workers; i++ {
		if errs[i] != nil {
			t.Fatalf("worker %d precompile err: %v", i, errs[i])
		}
		if bins[i] == "" || bins[i] != bins[0] || digests[i] == "" || digests[i] != digests[0] {
			t.Fatalf("worker %d mismatch: bin=%q digest=%q vs (%q, %q)", i, bins[i], digests[i], bins[0], digests[0])
		}
	}
}

func TestResolveBuildCommandNVCCPTXIncludesPTXFlag(t *testing.T) {
	reloader := NewSourceKernelReloader(SourceKernelOptions{CacheDir: t.TempDir()})
	args, _, err := reloader.resolveBuildCommand(HotReloadRequest{Toolchain: "nvcc-ptx"}, "kernel.cu", "kernel.ptx", false)
	if err != nil {
		t.Fatalf("resolveBuildCommand: %v", err)
	}
	if !slices.Contains(args, "-ptx") {
		t.Fatalf("expected -ptx in nvcc-ptx build args, got %v", args)
	}
}

func TestPersistentWorkerRestartBoundStderrCapAndCancel(t *testing.T) {
	var cb cappedBuffer
	chunk := bytes.Repeat([]byte("x"), 4096)
	for i := 0; i < 32; i++ {
		if _, err := cb.Write(chunk); err != nil {
			t.Fatalf("cappedBuffer.Write: %v", err)
		}
	}
	if len(cb.String()) != maxWorkerStderrBytes {
		t.Fatalf("cappedBuffer len = %d, want %d", len(cb.String()), maxWorkerStderrBytes)
	}

	srcDir := t.TempDir()
	cacheDir := filepath.Join(t.TempDir(), "kernel-cache")
	oneShotPath := writeTestKernelSource(t, srcDir, "oneshot_restart.go", "r:", 3.0)
	reloader := NewSourceKernelReloader(SourceKernelOptions{
		CacheDir:         cacheDir,
		PersistentWorker: true,
	})
	binPath, _, err := reloader.Precompile(context.Background(), HotReloadRequest{SourcePath: oneShotPath})
	if err != nil {
		t.Fatalf("Precompile: %v", err)
	}
	pw := &persistentWorker{binPath: binPath}
	defer pw.close()

	payload := []byte(`{"prompt":"hi","max_tokens":4}`)
	for i := 0; i < 5; i++ {
		out, err := pw.eval(context.Background(), payload)
		if err != nil {
			t.Fatalf("eval %d: %v", i, err)
		}
		if !strings.Contains(string(out), `"r:hi"`) {
			t.Fatalf("eval %d unexpected out: %s", i, string(out))
		}
	}
	pw.mu.Lock()
	restarts := pw.restarts
	fallback := pw.fallbackOnly
	pw.mu.Unlock()
	if restarts != maxPersistentWorkerRestarts || !fallback {
		t.Fatalf("expected restarts=%d fallback=true, got restarts=%d fallback=%v", maxPersistentWorkerRestarts, restarts, fallback)
	}

	sleepSrc := filepath.Join(srcDir, "sleep_worker.go")
	sleepCode := `package main
import (
	"bufio"
	"os"
	"time"
)
func main() {
	s := bufio.NewScanner(os.Stdin)
	if s.Scan() {
		time.Sleep(10 * time.Second)
	}
}
`
	if err := os.WriteFile(sleepSrc, []byte(sleepCode), 0o644); err != nil {
		t.Fatalf("write sleep worker: %v", err)
	}
	sleepBin, _, err := reloader.Precompile(context.Background(), HotReloadRequest{SourcePath: sleepSrc})
	if err != nil {
		t.Fatalf("Precompile sleep worker: %v", err)
	}
	spw := &persistentWorker{binPath: sleepBin}
	defer spw.close()

	cancelCtx, cancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, err = spw.eval(cancelCtx, payload)
	if err == nil {
		t.Fatal("expected context deadline error")
	}
	if time.Since(start) > 2*time.Second {
		t.Fatalf("cancel took too long: %v", time.Since(start))
	}
}

func TestSourceKernelReloaderPersistentWorkerDefaultOnAndOptOut(t *testing.T) {
	srcDir := t.TempDir()
	cacheDir := filepath.Join(t.TempDir(), "kernel-cache")
	srcPath := writePersistentTestKernelSource(t, srcDir, "persist_default.go", "defpw:", 2.5)

	defaultReloader := NewSourceKernelReloader(SourceKernelOptions{CacheDir: cacheDir})
	loaded, err := defaultReloader.Load(context.Background(), HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		SourcePath:  srcPath,
	}, EngineSpec{})
	if err != nil {
		t.Fatalf("Load default: %v", err)
	}
	if loaded.Close == nil {
		t.Fatal("expected non-nil Close when PersistentWorker is default-on")
	}
	for i := 0; i < 3; i++ {
		res, err := loaded.Hooks.DecodeStep(context.Background(), EngineSpec{}, TurnRequest{
			Prompt:    fmt.Sprintf("d%d", i),
			MaxTokens: 2,
		}, ScheduleDecision{BatchSize: 1}, ControlState{KVTier: "fp16"})
		if err != nil {
			t.Fatalf("default turn %d: %v", i, err)
		}
		if res.Text != fmt.Sprintf("defpw:d%d", i) {
			t.Fatalf("default turn %d text = %q", i, res.Text)
		}
	}
	if err := loaded.Close(); err != nil {
		t.Fatalf("Close default: %v", err)
	}

	oneShotSrc := writeTestKernelSource(t, srcDir, "oneshot_optout.go", "optout:", 4.0)
	optOutReloader := NewSourceKernelReloader(SourceKernelOptions{
		CacheDir:                cacheDir,
		DisablePersistentWorker: true,
	})
	optOutLoaded, err := optOutReloader.Load(context.Background(), HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		SourcePath:  oneShotSrc,
	}, EngineSpec{})
	if err != nil {
		t.Fatalf("Load opt-out: %v", err)
	}
	if optOutLoaded.Close != nil {
		t.Fatal("expected nil Close when DisablePersistentWorker is true")
	}
	res, err := optOutLoaded.Hooks.DecodeStep(context.Background(), EngineSpec{}, TurnRequest{
		Prompt:    "p0",
		MaxTokens: 2,
	}, ScheduleDecision{BatchSize: 1}, ControlState{KVTier: "fp16"})
	if err != nil {
		t.Fatalf("opt-out turn: %v", err)
	}
	if res.Text != "optout:p0" {
		t.Fatalf("opt-out text = %q", res.Text)
	}
}

func TestSourceKernelReloaderFailedBuildLeavesNoCorruptCacheBinary(t *testing.T) {
	srcDir := t.TempDir()
	cacheDir := filepath.Join(t.TempDir(), "kernel-cache")
	srcPath := writeTestKernelSource(t, srcDir, "kernel.go", "ok:", 2.0)

	helperPath := filepath.Join(srcDir, "fail_writer.go")
	helperSrc := `package main

import "os"

func main() {
	if len(os.Args) > 1 {
		_ = os.WriteFile(os.Args[1], []byte("corrupt-partial"), 0o600)
	}
	os.Exit(1)
}
`
	if err := os.WriteFile(helperPath, []byte(helperSrc), 0o644); err != nil {
		t.Fatalf("write helper: %v", err)
	}

	reloader := NewSourceKernelReloader(SourceKernelOptions{CacheDir: cacheDir})
	req := HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		SourcePath:  srcPath,
		BuildCmd:    []string{"go", "run", helperPath, "{out}"},
	}

	if _, _, err := reloader.Precompile(context.Background(), req); err == nil {
		t.Fatal("first Precompile unexpectedly succeeded")
	}

	entries, err := os.ReadDir(cacheDir)
	if err != nil {
		t.Fatalf("ReadDir(%s): %v", cacheDir, err)
	}
	if len(entries) != 0 {
		t.Fatalf("expected empty cache dir after failed build, found %d entries", len(entries))
	}

	if _, _, err := reloader.Precompile(context.Background(), req); err == nil {
		t.Fatal("second Precompile unexpectedly succeeded using partial binary")
	}
}
