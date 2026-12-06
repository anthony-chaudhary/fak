package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func writeCLIKernelSource(t *testing.T, dir, name, prefix string, tau float64) string {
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
	_ = json.NewEncoder(os.Stdout).Encode(resp{
		Text:        %q + r.Prompt,
		Tokens:      toks,
		TauMsPerTok: %v,
		TTFTMs:      10.0,
		KVPressure:  0.1,
	})
}
`, prefix, tau)
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
		t.Fatalf("write %s: %v", p, err)
	}
	return p
}

func newTestHotReloadServer(t *testing.T) (*enginekit.Runner, *httptest.Server) {
	t.Helper()
	eng, err := enginekit.New("cli-reload-engine", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: "cuda", Device: "workstation", VRAMGB: 16, Count: 1}).
		WithModel(enginekit.ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", Quantization: "q4_k_m", ContextWindow: 32768}).
		WithUseCase(enginekit.UseCaseProfile{Audience: "local-dev", UseCase: "hot-reload", Workload: "interactive", LatencySLOMs: 50}).
		WithComponent(enginekit.Component{
			ID:         "decode-kernel",
			Plane:      enginekit.PlaneHardware,
			Provenance: enginekit.Provenance{Source: "builtin", Version: "1.0.0"},
		}).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	r := enginekit.NewRunner(eng, enginekit.Hooks{})
	reloader := enginekit.NewSourceKernelReloader(enginekit.SourceKernelOptions{
		CacheDir: filepath.Join(t.TempDir(), "kernel-cache"),
	})
	r.RegisterLoader(enginekit.PlaneHardware, reloader)
	r.RegisterLoader(enginekit.PlaneDecoding, reloader)
	srv := httptest.NewServer(enginekit.NewHTTPHandler(r))
	t.Cleanup(srv.Close)
	return r, srv
}

func TestEngineReloadAndRollbackCLI(t *testing.T) {
	r, srv := newTestHotReloadServer(t)
	srcDir := t.TempDir()
	v1Path := writeCLIKernelSource(t, srcDir, "k1.go", "ok:", 10.0)
	v2Path := writeCLIKernelSource(t, srcDir, "k2.go", "ok:", 4.0)
	badPath := writeCLIKernelSource(t, srcDir, "bad.go", "drift:", 1.0)

	var out, errOut bytes.Buffer
	if code := runEngineCommand(&out, &errOut, []string{"components", "--url", srv.URL, "--json"}); code != 0 {
		t.Fatalf("components --json code=%d stderr=%s", code, errOut.String())
	}
	var inv enginekit.ComponentInventory
	if err := json.Unmarshal(out.Bytes(), &inv); err != nil {
		t.Fatalf("unmarshal inventory: %v", err)
	}
	if inv.EngineID != "cli-reload-engine" || len(inv.Components) != 1 {
		t.Fatalf("unexpected inventory: %+v", inv)
	}

	out.Reset()
	errOut.Reset()
	if code := runEngineCommand(&out, &errOut, []string{
		"reload", "--url", srv.URL, "--component", "decode-kernel", "--plane", "hardware", "--source", v1Path, "--config", "tile=64", "--json",
	}); code != 0 {
		t.Fatalf("v1 reload code=%d stdout=%s stderr=%s", code, out.String(), errOut.String())
	}

	out.Reset()
	errOut.Reset()
	if code := runEngineCommand(&out, &errOut, []string{
		"reload", "--url", srv.URL, "--component", "decode-kernel", "--plane", "hardware", "--source", v2Path, "--parity",
	}); code != 0 {
		t.Fatalf("v2 reload code=%d stdout=%s stderr=%s", code, out.String(), errOut.String())
	}
	verdict := out.String()
	for _, want := range []string{"HOT RELOAD | APPLIED", "component=decode-kernel", "gen=2->3", "parity=PASS", "tau=10.00->4.00ms/tok", "2.50x improved"} {
		if !strings.Contains(verdict, want) {
			t.Fatalf("verdict missing %q: %s", want, verdict)
		}
	}

	out.Reset()
	errOut.Reset()
	if code := runEngineCommand(&out, &errOut, []string{
		"reload", "--url", srv.URL, "--component", "decode-kernel", "--plane", "hardware", "--source", badPath, "--parity",
	}); code != 3 {
		t.Fatalf("parity reject code=%d want=3 stdout=%s stderr=%s", code, out.String(), errOut.String())
	}
	if !strings.Contains(out.String(), "HOT RELOAD | REJECTED") || !strings.Contains(out.String(), "parity=FAIL") {
		t.Fatalf("unexpected reject verdict: %s", out.String())
	}

	out.Reset()
	errOut.Reset()
	if code := runEngineCommand(&out, &errOut, []string{"rollback", "--url", srv.URL, "--generation", "2"}); code != 0 {
		t.Fatalf("rollback code=%d stdout=%s stderr=%s", code, out.String(), errOut.String())
	}
	if !strings.Contains(out.String(), "ROLLBACK | ROLLED_BACK") || r.Generation() != 2 {
		t.Fatalf("unexpected rollback output=%s gen=%d", out.String(), r.Generation())
	}
}

func TestComponentAliasesAndErrors(t *testing.T) {
	_, srv := newTestHotReloadServer(t)
	srcDir := t.TempDir()
	v1Path := writeCLIKernelSource(t, srcDir, "k1.go", "ok:", 8.0)

	var out, errOut bytes.Buffer
	if code := runComponent(&out, &errOut, []string{"list", "--url", srv.URL}); code != 0 {
		t.Fatalf("component list code=%d stderr=%s", code, errOut.String())
	}
	if !strings.Contains(out.String(), "COMPONENTS | engine=cli-reload-engine") || !strings.Contains(out.String(), "decode-kernel") {
		t.Fatalf("unexpected component list output: %s", out.String())
	}

	out.Reset()
	errOut.Reset()
	if code := runComponent(&out, &errOut, []string{"reload", "--url", srv.URL, "--component", "decode-kernel", "--source", v1Path}); code != 0 {
		t.Fatalf("component reload code=%d stderr=%s", code, errOut.String())
	}
	if !strings.Contains(out.String(), "HOT RELOAD | APPLIED") {
		t.Fatalf("unexpected component reload output: %s", out.String())
	}

	out.Reset()
	errOut.Reset()
	if code := runComponent(&out, &errOut, []string{"rollback", "--url", srv.URL, "--json"}); code != 0 {
		t.Fatalf("component rollback code=%d stderr=%s", code, errOut.String())
	}
	var rb enginekit.HotReloadReceipt
	if err := json.Unmarshal(out.Bytes(), &rb); err != nil || rb.Status != enginekit.HotReloadRolledBack {
		t.Fatalf("unexpected component rollback receipt: %+v err=%v", rb, err)
	}

	out.Reset()
	errOut.Reset()
	if code := runEngineCommand(&out, &errOut, nil); code != 2 || !strings.Contains(errOut.String(), "reload|rollback") {
		t.Fatalf("engine usage code=%d stderr=%s", code, errOut.String())
	}

	out.Reset()
	errOut.Reset()
	if code := runEngineCommand(&out, &errOut, []string{"reload", "--url", srv.URL}); code != 2 {
		t.Fatalf("missing component code=%d want=2", code)
	}

	out.Reset()
	errOut.Reset()
	if code := runEngineCommand(&out, &errOut, []string{"components", "--url", "http://127.0.0.1:1"}); code != 1 {
		t.Fatalf("transport error code=%d want=1", code)
	}
}

func TestEngineWatchCLI(t *testing.T) {
	r, srv := newTestHotReloadServer(t)
	srcDir := t.TempDir()
	kernelPath := writeCLIKernelSource(t, srcDir, "watch_kernel.go", "ok:", 10.0)

	var seedOut, seedErr bytes.Buffer
	if code := runEngineCommand(&seedOut, &seedErr, []string{"reload", "--url", srv.URL, "--component", "decode-kernel", "--source", kernelPath}); code != 0 {
		t.Fatalf("seed reload code=%d stderr=%s", code, seedErr.String())
	}

	var out, errOut bytes.Buffer
	done := make(chan int, 1)
	go func() {
		done <- runEngineCommand(&out, &errOut, []string{
			"watch",
			"--url", srv.URL,
			"--component", "decode-kernel",
			"--source", kernelPath,
			"--interval", "25ms",
			"--max-events", "1",
			"--json",
		})
	}()

	time.Sleep(80 * time.Millisecond)
	writeCLIKernelSource(t, srcDir, "watch_kernel.go", "ok:", 4.0)

	select {
	case code := <-done:
		if code != 0 {
			t.Fatalf("watch code=%d stdout=%s stderr=%s", code, out.String(), errOut.String())
		}
	case <-time.After(15 * time.Second):
		t.Fatal("watch CLI timed out")
	}

	var rec enginekit.HotReloadReceipt
	if err := json.Unmarshal(out.Bytes(), &rec); err != nil {
		t.Fatalf("unmarshal watch receipt: %v raw=%s", err, out.String())
	}
	if rec.Status != enginekit.HotReloadApplied || rec.Delta.SpeedupX <= 1.5 || r.Generation() != 3 {
		t.Fatalf("unexpected watch CLI receipt: %+v gen=%d", rec, r.Generation())
	}
}

func TestEngineClimbCLIAndPromote(t *testing.T) {
	srcDir := t.TempDir()
	basePath := writeCLIKernelSource(t, srcDir, "base.go", "ok:", 10.0)
	fastPath := writeCLIKernelSource(t, srcDir, "fast.go", "ok:", 4.0)
	badPath := writeCLIKernelSource(t, srcDir, "bad.go", "bad:", 2.0)
	slowPath := writeCLIKernelSource(t, srcDir, "slow.go", "ok:", 12.0)
	promotePath := filepath.Join(srcDir, "promoted", "kernel.go")

	var out, errOut bytes.Buffer
	code := runEngineCommand(&out, &errOut, []string{
		"climb",
		"--baseline", basePath,
		"--candidates", strings.Join([]string{fastPath, badPath, slowPath}, ","),
		"--promote-out", promotePath,
		"--json",
	})
	if code != 0 {
		t.Fatalf("climb code=%d stdout=%s stderr=%s", code, out.String(), errOut.String())
	}
	var report struct {
		KeptRungs       int     `json:"kept_rungs"`
		RejectedRungs   int     `json:"rejected_rungs"`
		RolledBackRungs int     `json:"rolled_back_rungs"`
		OverallSpeedupX float64 `json:"overall_speedup_x"`
	}
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("decode climb report: %v", err)
	}
	if report.KeptRungs != 1 || report.RejectedRungs != 1 || report.RolledBackRungs != 1 || report.OverallSpeedupX <= 2.0 {
		t.Fatalf("unexpected climb report: %+v", report)
	}
	promoted, err := os.ReadFile(promotePath)
	if err != nil {
		t.Fatalf("read promoted winner: %v", err)
	}
	want, _ := os.ReadFile(fastPath)
	if string(promoted) != string(want) {
		t.Fatalf("promoted file does not match winning candidate")
	}
}

func TestEngineClimbRemoteURLAndContinueOnError(t *testing.T) {
	r, srv := newTestHotReloadServer(t)
	srcDir := t.TempDir()
	basePath := writeCLIKernelSource(t, srcDir, "base.go", "ok:", 10.0)
	fastPath := writeCLIKernelSource(t, srcDir, "fast.go", "ok:", 4.0)
	brokenPath := filepath.Join(srcDir, "broken.go")
	if err := os.WriteFile(brokenPath, []byte("package main\nfunc main( {}\n"), 0o644); err != nil {
		t.Fatalf("write broken: %v", err)
	}

	var out, errOut bytes.Buffer
	code := runEngineCommand(&out, &errOut, []string{
		"climb",
		"--url", srv.URL,
		"--baseline", basePath,
		"--candidates", strings.Join([]string{brokenPath, fastPath}, ","),
		"--continue-on-error",
		"--json",
	})
	if code != 0 {
		t.Fatalf("remote climb code=%d stdout=%s stderr=%s", code, out.String(), errOut.String())
	}
	var report struct {
		KeptRungs       int     `json:"kept_rungs"`
		RejectedRungs   int     `json:"rejected_rungs"`
		FailedRungs     int     `json:"failed_rungs"`
		OverallSpeedupX float64 `json:"overall_speedup_x"`
		BestGeneration  int     `json:"best_generation"`
	}
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("decode remote climb report: %v", err)
	}
	if report.FailedRungs != 1 || report.RejectedRungs != 1 || report.KeptRungs != 1 || report.OverallSpeedupX <= 2.0 {
		t.Fatalf("unexpected remote climb report: %+v", report)
	}
	if r.Generation() != report.BestGeneration || r.Generation() < 3 {
		t.Fatalf("runner generation = %d, best = %d", r.Generation(), report.BestGeneration)
	}
}

func TestEngineClimbRemoteTournamentBatchEndpoint(t *testing.T) {
	srcDir := t.TempDir()
	basePath := writeCLIKernelSource(t, srcDir, "base.go", "ok:", 10.0)
	fastPath := writeCLIKernelSource(t, srcDir, "fast.go", "ok:", 2.5)
	slowPath := writeCLIKernelSource(t, srcDir, "slow.go", "ok:", 12.0)
	promotePath := filepath.Join(srcDir, "promoted", "winner.go")

	var gotBatchReq struct {
		Candidates      []enginekit.HotReloadRequest `json:"candidates"`
		MaxConcurrency  int                          `json:"max_concurrency"`
		ContinueOnError bool                         `json:"continue_on_error"`
		SelectBest      bool                         `json:"select_best"`
	}
	var hitBatch bool

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/engine/components/reload":
			_ = json.NewEncoder(w).Encode(enginekit.HotReloadReceipt{
				Status:     enginekit.HotReloadApplied,
				Generation: 2,
				Candidate:  enginekit.EvalMetrics{TauMsPerTok: 10.0},
			})
		case "/v1/engine/components/reload/batch":
			hitBatch = true
			if err := json.NewDecoder(r.Body).Decode(&gotBatchReq); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"engine_id":            "mock-engine",
				"baseline_generation":  2,
				"winner_index":         0,
				"winner_generation":    3,
				"total_wall_ms":        12.5,
				"compile_wall_ms":      8.0,
				"eval_wall_ms":         4.5,
				"candidates_per_sec":   160.0,
				"useful_progress_rate": 0.5,
				"results": []map[string]any{
					{
						"index": 0,
						"receipt": enginekit.HotReloadReceipt{
							Status:     enginekit.HotReloadApplied,
							Generation: 3,
							Baseline:   enginekit.EvalMetrics{TauMsPerTok: 10.0},
							Candidate:  enginekit.EvalMetrics{TauMsPerTok: 2.5},
						},
					},
					{
						"index": 1,
						"receipt": enginekit.HotReloadReceipt{
							Status:    enginekit.HotReloadRolledBack,
							Baseline:  enginekit.EvalMetrics{TauMsPerTok: 10.0},
							Candidate: enginekit.EvalMetrics{TauMsPerTok: 12.0},
						},
					},
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	var out, errOut bytes.Buffer
	code := runEngineCommand(&out, &errOut, []string{
		"climb",
		"--url", srv.URL,
		"--baseline", basePath,
		"--candidates", strings.Join([]string{fastPath, slowPath}, ","),
		"--tournament",
		"--concurrency", "2",
		"--continue-on-error",
		"--promote-out", promotePath,
		"--json",
	})
	if code != 0 {
		t.Fatalf("tournament remote climb code=%d stdout=%s stderr=%s", code, out.String(), errOut.String())
	}
	if !hitBatch || !gotBatchReq.SelectBest || gotBatchReq.MaxConcurrency != 2 || !gotBatchReq.ContinueOnError || len(gotBatchReq.Candidates) != 2 {
		t.Fatalf("unexpected batch request: hit=%v req=%+v", hitBatch, gotBatchReq)
	}
	promoted, err := os.ReadFile(promotePath)
	if err != nil {
		t.Fatalf("read promoted: %v", err)
	}
	want, _ := os.ReadFile(fastPath)
	if string(promoted) != string(want) {
		t.Fatalf("promoted winner mismatch")
	}
}
