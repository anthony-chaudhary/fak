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
	"testing"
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
