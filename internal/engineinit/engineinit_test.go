package engineinit

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/windowgate"
	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func TestInitCreatesAndUpgradesWithoutClobberingUserFiles(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "my-engine")
	res, err := Init(Options{
		Dir:    dir,
		Module: "example.test/my-engine",
		Preset: "agentic-tool-native",
	})
	if err != nil {
		t.Fatalf("Init: %v", err)
	}
	if len(res.Created) != 8 { //boundarylint:ignore CHANGE_DETECTOR_TEST the agentic-tool-native preset scaffolds 8 fixed files
		t.Fatalf("Created = %v, want 8 files", res.Created)
	}
	if res.SpecDigest == "" {
		t.Fatalf("expected non-empty SpecDigest")
	}

	rawLock, err := os.ReadFile(filepath.Join(dir, "engine.lock.json"))
	if err != nil {
		t.Fatalf("read engine.lock.json: %v", err)
	}
	var lock enginekit.Lockfile
	if err := json.Unmarshal(rawLock, &lock); err != nil {
		t.Fatalf("unmarshal engine.lock.json: %v", err)
	}
	if lock.Schema != enginekit.LockSchema || lock.SpecDigest != res.SpecDigest {
		t.Fatalf("unexpected lockfile: %+v", lock)
	}
	if lock.Ownership["engine/hooks.go"] != "user" || lock.Ownership["engine/kernel.go"] != "user" || lock.Ownership["generated/runtime.go"] != "generated" {
		t.Fatalf("unexpected ownership map: %+v", lock.Ownership)
	}

	hooksPath := filepath.Join(dir, "engine", "hooks.go")
	const customHooks = "package engine\n// user-owned\n"
	if err := os.WriteFile(hooksPath, []byte(customHooks), 0o644); err != nil {
		t.Fatalf("write custom hooks.go: %v", err)
	}

	res2, err := Init(Options{
		Dir:        dir,
		Module:     "example.test/my-engine",
		FAKVersion: "v0.99.0",
		Preset:     "agentic-tool-native",
	})
	if err != nil {
		t.Fatalf("upgrade Init: %v", err)
	}
	if len(res2.Updated) != 4 || len(res2.Preserved) != 4 {
		t.Fatalf("upgrade Init result = %+v, want 4 updated and 4 preserved", res2)
	}
	gotHooks, err := os.ReadFile(hooksPath)
	if err != nil {
		t.Fatalf("read hooks.go: %v", err)
	}
	if string(gotHooks) != customHooks {
		t.Fatalf("hooks.go clobbered: got %q, want %q", string(gotHooks), customHooks)
	}
}

func TestInitRefusesUnrecognizedFile(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "unrecognized")
	if err := os.MkdirAll(filepath.Join(dir, "generated"), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "generated", "runtime.go"), []byte("package generated\n// custom file\n"), 0o644); err != nil {
		t.Fatalf("write runtime.go: %v", err)
	}
	if _, err := Init(Options{Dir: dir, Module: "example.test/unrecognized"}); err == nil || !strings.Contains(err.Error(), "refusing to overwrite") {
		t.Fatalf("expected refusal error for unrecognized generated/runtime.go, got %v", err)
	}

	dir2 := filepath.Join(t.TempDir(), "unrecognized-lock")
	if err := os.MkdirAll(dir2, 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir2, "engine.lock.json"), []byte(`{"generator":"other"}`), 0o644); err != nil {
		t.Fatalf("write engine.lock.json: %v", err)
	}
	if _, err := Init(Options{Dir: dir2, Module: "example.test/unrecognized-lock"}); err == nil || !strings.Contains(err.Error(), "refusing to overwrite") {
		t.Fatalf("expected refusal error for unrecognized engine.lock.json, got %v", err)
	}
}

func TestSelfcheckCleanRoomOffline(t *testing.T) {
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("abs repoRoot: %v", err)
	}
	report, err := Selfcheck(context.Background(), repoRoot)
	if err != nil {
		t.Fatalf("Selfcheck: %v", err)
	}
	if !report.Passed || !report.HooksPreserved || !report.EngineReport.Passed {
		t.Fatalf("unexpected SelfcheckReport: %+v", report)
	}
	if report.SemanticEvents < 6 {
		t.Fatalf("SemanticEvents = %d, want >= 6", report.SemanticEvents)
	}
	if report.FloorEnforcedCode != enginekit.CodePolicyViolation {
		t.Fatalf("FloorEnforcedCode = %q, want %q", report.FloorEnforcedCode, enginekit.CodePolicyViolation)
	}
}

func TestGeneratedPromptAndServeHandlerOffline(t *testing.T) {
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("abs repoRoot: %v", err)
	}
	work := filepath.Join(t.TempDir(), "serve-engine")
	if _, err := Init(Options{
		Dir:    work,
		Module: "example.test/serve-engine",
		Preset: "cybernetic-autotune-lab",
	}); err != nil {
		t.Fatalf("Init: %v", err)
	}
	modPath := filepath.Join(work, "go.mod")
	modBytes, err := os.ReadFile(modPath)
	if err != nil {
		t.Fatalf("read go.mod: %v", err)
	}
	modWithReplace := string(modBytes) + "\nreplace github.com/anthony-chaudhary/fak => " + filepath.ToSlash(repoRoot) + "\n"
	if err := os.WriteFile(modPath, []byte(modWithReplace), 0o644); err != nil {
		t.Fatalf("write go.mod: %v", err)
	}

	serveTest := `package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"testing"

	runtime "example.test/serve-engine/generated"
)

func TestGeneratedHTTPHandler(t *testing.T) {
	h, err := runtime.NewHTTPHandler()
	if err != nil {
		t.Fatalf("NewHTTPHandler: %v", err)
	}
	recHealth := httptest.NewRecorder()
	h.ServeHTTP(recHealth, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if recHealth.Code != http.StatusOK {
		t.Fatalf("healthz = %d", recHealth.Code)
	}
	recChat := httptest.NewRecorder()
	h.ServeHTTP(recChat, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(` + "`" + `{"messages":[{"role":"user","content":"ping"}]}` + "`" + `)))
	if recChat.Code != http.StatusOK {
		t.Fatalf("chat = %d, body = %s", recChat.Code, recChat.Body.String())
	}
}
`
	if err := os.WriteFile(filepath.Join(work, "cmd", "engine", "serve_test.go"), []byte(serveTest), 0o644); err != nil {
		t.Fatalf("write serve_test.go: %v", err)
	}

	ctx := context.Background()
	goBin, err := resolveOfflineGo(ctx, work, repoRoot)
	if err != nil {
		t.Fatalf("resolveOfflineGo: %v", err)
	}
	env := offlineGoEnv(os.Environ())

	testCmd := exec.CommandContext(ctx, goBin, "test", "-mod=mod", "./cmd/engine")
	testCmd.Dir = work
	testCmd.Env = env
	windowgate.ConfigureBackgroundCommand(testCmd)
	if out, err := testCmd.CombinedOutput(); err != nil {
		t.Fatalf("offline go test ./cmd/engine: %v\n%s", err, out)
	}

	binName := "engine-bin"
	if runtime.GOOS == "windows" {
		binName += ".exe"
	}
	binPath := filepath.Join(work, binName)
	buildCmd := exec.CommandContext(ctx, goBin, "build", "-mod=mod", "-o", binPath, "./cmd/engine")
	buildCmd.Dir = work
	buildCmd.Env = env
	windowgate.ConfigureBackgroundCommand(buildCmd)
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("offline go build: %v\n%s", err, out)
	}

	promptCmd := exec.CommandContext(ctx, binPath, "--prompt", "hello offline", "--json")
	promptCmd.Dir = work
	windowgate.ConfigureBackgroundCommand(promptCmd)
	promptOut, err := promptCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("run --prompt --json: %v\n%s", err, promptOut)
	}
	var receipt enginekit.TurnReceipt
	if err := json.Unmarshal(promptOut, &receipt); err != nil {
		t.Fatalf("unmarshal TurnReceipt: %v\n%s", err, promptOut)
	}
	if !receipt.Cyber.Allowed || !receipt.Schedule.Admitted || receipt.Decode.Tokens <= 0 {
		t.Fatalf("unexpected TurnReceipt: %+v", receipt)
	}
}

func TestScaffoldedEngineLiveHotReloadParityAndRollback(t *testing.T) {
	repoRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("abs repoRoot: %v", err)
	}
	work := filepath.Join(t.TempDir(), "hotreload-engine")
	if _, err := Init(Options{
		Dir:    work,
		Module: "example.test/hotreload-engine",
		Preset: "cybernetic-autotune-lab",
	}); err != nil {
		t.Fatalf("Init: %v", err)
	}
	modPath := filepath.Join(work, "go.mod")
	modBytes, err := os.ReadFile(modPath)
	if err != nil {
		t.Fatalf("read go.mod: %v", err)
	}
	modWithReplace := string(modBytes) + "\nreplace github.com/anthony-chaudhary/fak => " + filepath.ToSlash(repoRoot) + "\n"
	if err := os.WriteFile(modPath, []byte(modWithReplace), 0o644); err != nil {
		t.Fatalf("write go.mod: %v", err)
	}

	reloadTest := `package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	runtime "example.test/hotreload-engine/generated"
)

func TestLiveKernelHotReloadAndRollback(t *testing.T) {
	h, err := runtime.NewHTTPHandler()
	if err != nil {
		t.Fatalf("NewHTTPHandler: %v", err)
	}
	srv := httptest.NewServer(h)
	defer srv.Close()

	kernelPath := filepath.Join("..", "..", "engine", "kernel.go")
	origKernel, err := os.ReadFile(kernelPath)
	if err != nil {
		t.Fatalf("read engine/kernel.go: %v", err)
	}

	post := func(path string, body any) (*http.Response, []byte) {
		raw, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("marshal %s: %v", path, err)
		}
		resp, err := http.Post(srv.URL+path, "application/json", bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("POST %s: %v", path, err)
		}
		defer resp.Body.Close()
		var buf bytes.Buffer
		_, _ = buf.ReadFrom(resp.Body)
		return resp, buf.Bytes()
	}

	resp1, body1 := post("/v1/engine/components/reload", enginekit.HotReloadRequest{
		ComponentID: "user-kernel",
		Plane:       enginekit.PlaneDecoding,
		SourcePath:  kernelPath,
	})
	if resp1.StatusCode != http.StatusOK {
		t.Fatalf("v1 reload status=%d body=%s", resp1.StatusCode, body1)
	}
	var rec1 enginekit.HotReloadReceipt
	if err := json.Unmarshal(body1, &rec1); err != nil {
		t.Fatalf("decode v1 receipt: %v", err)
	}
	if rec1.Status != enginekit.HotReloadApplied || rec1.Generation != 2 {
		t.Fatalf("unexpected v1 receipt: %+v", rec1)
	}

	fasterKernel := strings.Replace(string(origKernel), "TauMsPerTok: 9.5,", "TauMsPerTok: 2.5,", 1)
	if fasterKernel == string(origKernel) {
		t.Fatalf("failed to patch TauMsPerTok in engine/kernel.go")
	}
	if err := os.WriteFile(kernelPath, []byte(fasterKernel), 0o644); err != nil {
		t.Fatalf("write faster engine/kernel.go: %v", err)
	}

	resp2, body2 := post("/v1/engine/components/reload", enginekit.HotReloadRequest{
		ComponentID:   "user-kernel",
		Plane:         enginekit.PlaneDecoding,
		SourcePath:    kernelPath,
		RequireParity: true,
	})
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("v2 reload status=%d body=%s", resp2.StatusCode, body2)
	}
	var rec2 enginekit.HotReloadReceipt
	if err := json.Unmarshal(body2, &rec2); err != nil {
		t.Fatalf("decode v2 receipt: %v", err)
	}
	if rec2.Status != enginekit.HotReloadApplied || !rec2.Parity.Checked || !rec2.Parity.Passed || rec2.Delta.Verdict != enginekit.VerdictImproved || rec2.Delta.SpeedupX <= 1.0 {
		t.Fatalf("unexpected v2 receipt: %+v", rec2)
	}

	respRB, bodyRB := post("/v1/engine/components/rollback", map[string]any{"generation": 2})
	if respRB.StatusCode != http.StatusOK {
		t.Fatalf("rollback status=%d body=%s", respRB.StatusCode, bodyRB)
	}
	var recRB enginekit.HotReloadReceipt
	if err := json.Unmarshal(bodyRB, &recRB); err != nil {
		t.Fatalf("decode rollback receipt: %v", err)
	}
	if recRB.Status != enginekit.HotReloadRolledBack || recRB.Generation != 2 {
		t.Fatalf("unexpected rollback receipt: %+v", recRB)
	}

	respChat, bodyChat := post("/v1/chat/completions", map[string]any{
		"messages": []map[string]string{{"role": "user", "content": "ping"}},
	})
	if respChat.StatusCode != http.StatusOK {
		t.Fatalf("chat status=%d body=%s", respChat.StatusCode, bodyChat)
	}
	var chatOut struct {
		FakReceipt enginekit.TurnReceipt ` + "`json:\"fak_receipt\"`" + `
	}
	if err := json.Unmarshal(bodyChat, &chatOut); err != nil {
		t.Fatalf("decode chat: %v", err)
	}
	if chatOut.FakReceipt.Generation != 2 || chatOut.FakReceipt.Decode.TauMsPerTok != 9.5 {
		t.Fatalf("unexpected post-rollback receipt: %+v", chatOut.FakReceipt)
	}
}
`
	if err := os.WriteFile(filepath.Join(work, "cmd", "engine", "reload_test.go"), []byte(reloadTest), 0o644); err != nil {
		t.Fatalf("write reload_test.go: %v", err)
	}

	ctx := context.Background()
	goBin, err := resolveOfflineGo(ctx, work, repoRoot)
	if err != nil {
		t.Fatalf("resolveOfflineGo: %v", err)
	}
	testCmd := exec.CommandContext(ctx, goBin, "test", "-mod=mod", "-v", "./cmd/engine")
	testCmd.Dir = work
	testCmd.Env = offlineGoEnv(os.Environ())
	windowgate.ConfigureBackgroundCommand(testCmd)
	if out, err := testCmd.CombinedOutput(); err != nil {
		t.Fatalf("offline go test ./cmd/engine: %v\n%s", err, out)
	}
}
