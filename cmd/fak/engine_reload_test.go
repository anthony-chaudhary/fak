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

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/compute/sasscorpus"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/climb"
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

func TestEngineClimbRemoteFakAPIFallbackAndBatch(t *testing.T) {
	srcDir := t.TempDir()
	basePath := writeCLIKernelSource(t, srcDir, "base.go", "ok:", 10.0)
	fastPath := writeCLIKernelSource(t, srcDir, "fast.go", "ok:", 2.5)
	slowPath := writeCLIKernelSource(t, srcDir, "slow.go", "ok:", 12.0)

	var fakHits int
	var gotBatch bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/fak/components/reload" {
			http.NotFound(w, r)
			return
		}
		fakHits++
		var body struct {
			ComponentID string          `json:"component_id"`
			Payload     json.RawMessage `json:"payload"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		var probe struct {
			Candidates []compute.CUDAHotReloadRequest `json:"candidates"`
		}
		_ = json.Unmarshal(body.Payload, &probe)
		if len(probe.Candidates) > 0 {
			gotBatch = true
			batchRec := compute.CUDAHotReloadBatchReceipt{
				Op:               "rmsnorm",
				WinnerIndex:      0,
				WinnerGeneration: 3,
				TotalWallMs:      15.0,
				CompileWallMs:    9.0,
				Results: []compute.CUDAHotReloadReceipt{
					{
						Op:                 "rmsnorm",
						Symbol:             "k_rmsnorm",
						Generation:         3,
						PreviousGeneration: 2,
						Status:             "applied",
						ParityChecked:      true,
						ParityPassed:       true,
						BaselineUs:         10000.0,
						SwappedUs:          2500.0,
						SpeedupX:           4.0,
					},
					{
						Op:                 "rmsnorm",
						Symbol:             "k_rmsnorm",
						Generation:         2,
						PreviousGeneration: 2,
						Status:             "rolled_back",
						ParityChecked:      true,
						ParityPassed:       true,
						BaselineUs:         10000.0,
						SwappedUs:          12000.0,
						SpeedupX:           0.83,
					},
				},
			}
			summary, _ := json.Marshal(batchRec)
			_ = json.NewEncoder(w).Encode(gateway.ComponentReloadResult{
				ComponentID: body.ComponentID,
				Plane:       "hardware",
				Generation:  3,
				Reloaded:    true,
				Summary:     string(summary),
			})
			return
		}
		singleRec := compute.CUDAHotReloadReceipt{
			Op:                 "rmsnorm",
			Symbol:             "k_rmsnorm",
			Generation:         2,
			PreviousGeneration: 1,
			Status:             "applied",
			ParityChecked:      true,
			ParityPassed:       true,
			BaselineUs:         10000.0,
			SwappedUs:          10000.0,
			SpeedupX:           1.0,
		}
		summary, _ := json.Marshal(singleRec)
		_ = json.NewEncoder(w).Encode(gateway.ComponentReloadResult{
			ComponentID: body.ComponentID,
			Plane:       "hardware",
			Generation:  2,
			Reloaded:    true,
			Summary:     string(summary),
		})
	}))
	defer srv.Close()

	var out, errOut bytes.Buffer
	code := runEngineCommand(&out, &errOut, []string{
		"climb",
		"--url", srv.URL,
		"--component", "cuda-kernel",
		"--baseline", basePath,
		"--candidates", strings.Join([]string{fastPath, slowPath}, ","),
		"--tournament",
		"--timeout", "10s",
		"--json",
	})
	if code != 0 {
		t.Fatalf("fak fallback tournament climb code=%d stdout=%s stderr=%s", code, out.String(), errOut.String())
	}
	if !gotBatch || fakHits != 2 {
		t.Fatalf("expected /v1/fak/components/reload fallback for baseline+batch, got hits=%d batch=%v", fakHits, gotBatch)
	}
	var report struct {
		EngineID        string  `json:"engine_id"`
		KeptRungs       int     `json:"kept_rungs"`
		RolledBackRungs int     `json:"rolled_back_rungs"`
		BestGeneration  int     `json:"best_generation"`
		OverallSpeedupX float64 `json:"overall_speedup_x"`
	}
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("decode report: %v", err)
	}
	if report.EngineID != "fak-serve" || report.KeptRungs != 1 || report.RolledBackRungs != 1 || report.BestGeneration != 3 || report.OverallSpeedupX < 3.5 {
		t.Fatalf("unexpected fak fallback report: %+v", report)
	}
}

func TestEngineClimbGatewayFlagAndURLDetection(t *testing.T) {
	srcDir := t.TempDir()
	cand1 := writeCLIKernelSource(t, srcDir, "g1.go", "ok:", 2.5)
	cand2 := writeCLIKernelSource(t, srcDir, "g2.go", "ok:", 5.0)

	var gotPaths []string
	var gotCompIDs []string
	var gotOps []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPaths = append(gotPaths, r.URL.Path)
		if r.URL.Path != "/v1/fak/components/reload" {
			http.NotFound(w, r)
			return
		}
		var body struct {
			ComponentID string `json:"component_id"`
			Payload     struct {
				Op         string                         `json:"op"`
				Candidates []compute.CUDAHotReloadRequest `json:"candidates"`
			} `json:"payload"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		gotCompIDs = append(gotCompIDs, body.ComponentID)
		gotOps = append(gotOps, body.Payload.Op)
		if len(body.Payload.Candidates) != 2 || body.Payload.Candidates[0].Op != body.Payload.Op {
			http.Error(w, "invalid batch candidates", http.StatusBadRequest)
			return
		}
		batchRec := compute.CUDAHotReloadBatchReceipt{
			Op:               body.Payload.Op,
			WinnerIndex:      0,
			WinnerGeneration: 4,
			Results: []compute.CUDAHotReloadReceipt{
				{
					Op:         body.Payload.Op,
					Symbol:     "k_" + body.Payload.Op,
					Generation: 4,
					Status:     "applied",
					BaselineUs: 10000.0,
					SwappedUs:  2500.0,
					SpeedupX:   4.0,
				},
				{
					Op:         body.Payload.Op,
					Symbol:     "k_" + body.Payload.Op,
					Generation: 3,
					Status:     "rolled_back",
					BaselineUs: 10000.0,
					SwappedUs:  5000.0,
					SpeedupX:   2.0,
				},
			},
		}
		summary, _ := json.Marshal(batchRec)
		_ = json.NewEncoder(w).Encode(gateway.ComponentReloadResult{
			ComponentID: body.ComponentID,
			Plane:       "hardware",
			Generation:  4,
			Reloaded:    true,
			Summary:     string(summary),
		})
	}))
	defer srv.Close()

	for _, tc := range []struct {
		name string
		args []string
		want string
	}{
		{
			name: "gateway_flag_with_op",
			args: []string{"climb", "--url", srv.URL, "--gateway", "--op", "swiglu", "--candidates", cand1 + "," + cand2, "--json"},
			want: "swiglu",
		},
		{
			name: "components_url_autodetect",
			args: []string{"climb", "--url", srv.URL + "/v1/fak/components", "--op", "add", "--candidates", cand1 + "," + cand2, "--json"},
			want: "add",
		},
		{
			name: "reload_url_autodetect",
			args: []string{"climb", "--url", srv.URL + "/v1/fak/components/reload", "--candidates", cand1 + "," + cand2, "--json"},
			want: "rmsnorm",
		},
	} {
		var out, errOut bytes.Buffer
		if code := runEngineCommand(&out, &errOut, tc.args); code != 0 {
			t.Fatalf("%s code=%d stdout=%s stderr=%s", tc.name, code, out.String(), errOut.String())
		}
		if gotOps[len(gotOps)-1] != tc.want {
			t.Fatalf("%s op=%q, want %q", tc.name, gotOps[len(gotOps)-1], tc.want)
		}
	}
	if len(gotPaths) != 3 {
		t.Fatalf("expected 3 direct gateway calls, got %v", gotPaths)
	}
	for i, p := range gotPaths {
		if p != "/v1/fak/components/reload" || gotCompIDs[i] != "cuda-kernel" {
			t.Fatalf("call %d path=%q component=%q", i, p, gotCompIDs[i])
		}
	}
}

func TestEngineClimbCLISassPriorsStaticGateAndWinnerOut(t *testing.T) {
	srcDir := t.TempDir()
	basePath := writeCLIKernelSource(t, srcDir, "base.go", "ok:", 10.0)
	slowPath := writeCLIKernelSource(t, srcDir, "generic_slow.go", "ok:", 12.0)
	fastPath := writeCLIKernelSource(t, srcDir, "iq_gemv_eliminate_i2f_u64_lop3.go", "ok:", 4.0)
	promotePath := filepath.Join(srcDir, "promoted", "winner.go")
	winnerOutPath := filepath.Join(srcDir, "winners", "pairs.jsonl")

	var out, errOut bytes.Buffer
	code := runEngineCommand(&out, &errOut, []string{
		"climb",
		"--baseline", basePath,
		"--candidates", strings.Join([]string{slowPath, fastPath}, ","),
		"--sass-priors",
		"--sass-static-gate",
		"--sass-arch", "sm_120",
		"--sass-winner-out", winnerOutPath,
		"--promote-out", promotePath,
		"--json",
	})
	if code != 0 {
		t.Fatalf("climb with sass flags code=%d stdout=%s stderr=%s", code, out.String(), errOut.String())
	}

	var report climb.HotReloadClimbReport
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("decode climb report: %v", err)
	}
	if report.KeptRungs != 1 || len(report.Rungs) != 2 {
		t.Fatalf("unexpected report: kept=%d rungs=%d", report.KeptRungs, len(report.Rungs))
	}
	if report.Rungs[0].Name != filepath.Base(fastPath) {
		t.Fatalf("expected prior-boosted %q to run first, got %q", filepath.Base(fastPath), report.Rungs[0].Name)
	}
	if report.Rungs[0].PriorScore == nil || report.Rungs[1].PriorScore == nil {
		t.Fatalf("expected PriorScore on all rungs: %+v", report.Rungs)
	}
	if report.Rungs[0].PriorScore.Score <= report.Rungs[1].PriorScore.Score {
		t.Fatalf("expected first rung score (%v) > second rung score (%v)", report.Rungs[0].PriorScore.Score, report.Rungs[1].PriorScore.Score)
	}

	promoted, err := os.ReadFile(promotePath)
	if err != nil {
		t.Fatalf("read promoted winner: %v", err)
	}
	wantWinner, _ := os.ReadFile(fastPath)
	if string(promoted) != string(wantWinner) {
		t.Fatalf("promoted winner does not match re-ordered winning candidate")
	}

	rawWinners, err := os.ReadFile(winnerOutPath)
	if err != nil {
		t.Fatalf("read winner jsonl: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(rawWinners)), "\n")
	if len(lines) != 1 {
		t.Fatalf("expected 1 winner jsonl line, got %d: %s", len(lines), string(rawWinners))
	}
	var pair sasscorpus.ClimbPairRecord
	if err := json.Unmarshal([]byte(lines[0]), &pair); err != nil {
		t.Fatalf("unmarshal ClimbPairRecord: %v", err)
	}
	if pair.Schema != sasscorpus.ClimbPairSchema || pair.TargetArch != "sm_120" || pair.ProvenanceTag != "measured" {
		t.Fatalf("unexpected winner ClimbPairRecord: %+v", pair)
	}
}

func TestEngineClimbCLIContextPreflight(t *testing.T) {
	srcDir := t.TempDir()
	basePath := writeCLIKernelSource(t, srcDir, "base.go", "ok:", 10.0)
	fastPath := writeCLIKernelSource(t, srcDir, "fast.go", "ok:", 4.0)

	t.Run("dominated quant Q8_0 on sm_120 blocked before remote call", func(t *testing.T) {
		remoteHits := 0
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			remoteHits++
			http.Error(w, "should not be reached", http.StatusInternalServerError)
		}))
		defer srv.Close()

		var out, errOut bytes.Buffer
		code := runEngineCommand(&out, &errOut, []string{
			"climb",
			"--url", srv.URL,
			"--baseline", basePath,
			"--candidates", fastPath,
			"--quant", "Q8_0",
			"--json",
		})
		if code == 0 {
			t.Fatalf("expected non-zero exit code for dominated quant, stdout=%s stderr=%s", out.String(), errOut.String())
		}
		if remoteHits != 0 {
			t.Fatalf("expected 0 remote HTTP hits when preflight blocks, got %d", remoteHits)
		}
		var report climb.HotReloadClimbReport
		if err := json.Unmarshal(out.Bytes(), &report); err != nil {
			t.Fatalf("decode blocked report: %v raw=%s", err, out.String())
		}
		if report.Preflight == nil || report.Preflight.Verdict == climb.VerdictProceed {
			t.Fatalf("expected non-PROCEED preflight, got %+v", report.Preflight)
		}
		if !strings.Contains(errOut.String(), "P01_DOMINATED_QUANT_CLIMB") {
			t.Fatalf("expected P01_DOMINATED_QUANT_CLIMB in stderr, got %s", errOut.String())
		}
	})

	t.Run("saturated roof pct-of-floor and token-floor-ratio blocked by default", func(t *testing.T) {
		for _, flagArgs := range [][]string{
			{"--pct-of-floor", "85"},
			{"--token-floor-ratio", "1.20"},
		} {
			var out, errOut bytes.Buffer
			args := append([]string{"climb", "--candidates", fastPath, "--json"}, flagArgs...)
			code := runEngineCommand(&out, &errOut, args)
			if code == 0 {
				t.Fatalf("expected non-zero exit code for %v, stdout=%s", flagArgs, out.String())
			}
			var report climb.HotReloadClimbReport
			if err := json.Unmarshal(out.Bytes(), &report); err != nil {
				t.Fatalf("decode blocked report for %v: %v", flagArgs, err)
			}
			if report.Preflight == nil || report.Preflight.Verdict != climb.VerdictBlock {
				t.Fatalf("expected BLOCK preflight for %v, got %+v", flagArgs, report.Preflight)
			}
			if !strings.Contains(errOut.String(), "P04_ROOF_SATURATED_MICRO_CLIMB") {
				t.Fatalf("expected P04 in stderr for %v, got %s", flagArgs, errOut.String())
			}
		}
	})

	t.Run("valid context-exception proceeds and records preflight", func(t *testing.T) {
		var out, errOut bytes.Buffer
		code := runEngineCommand(&out, &errOut, []string{
			"climb",
			"--baseline", basePath,
			"--candidates", fastPath,
			"--hw", "sm_120",
			"--quant", "Q8_0",
			"--context-exception", "parity_reference",
			"--json",
		})
		if code != 0 {
			t.Fatalf("climb with exception code=%d stdout=%s stderr=%s", code, out.String(), errOut.String())
		}
		var report climb.HotReloadClimbReport
		if err := json.Unmarshal(out.Bytes(), &report); err != nil {
			t.Fatalf("decode report: %v", err)
		}
		if report.Preflight == nil || report.Preflight.Verdict != climb.VerdictProceed {
			t.Fatalf("expected PROCEED preflight, got %+v", report.Preflight)
		}
		if report.KeptRungs != 1 {
			t.Fatalf("KeptRungs = %d, want 1", report.KeptRungs)
		}
	})

	t.Run("allow-preflight-override proceeds and records BLOCK preflight", func(t *testing.T) {
		var out, errOut bytes.Buffer
		code := runEngineCommand(&out, &errOut, []string{
			"climb",
			"--baseline", basePath,
			"--candidates", fastPath,
			"--pct-of-floor", "90",
			"--allow-preflight-override",
			"--json",
		})
		if code != 0 {
			t.Fatalf("climb with override code=%d stdout=%s stderr=%s", code, out.String(), errOut.String())
		}
		var report climb.HotReloadClimbReport
		if err := json.Unmarshal(out.Bytes(), &report); err != nil {
			t.Fatalf("decode report: %v", err)
		}
		if report.Preflight == nil || report.Preflight.Verdict != climb.VerdictBlock {
			t.Fatalf("expected recorded BLOCK preflight, got %+v", report.Preflight)
		}
		if report.KeptRungs != 1 {
			t.Fatalf("KeptRungs = %d, want 1", report.KeptRungs)
		}
	})

	t.Run("context-spec json file enforces preflight", func(t *testing.T) {
		specPath := filepath.Join(srcDir, "context_spec.json")
		rawSpec, err := json.Marshal(climb.ContextSpec{
			Hardware:    "sm_120",
			TargetQuant: "Q8_0",
			PctOfFloor:  86,
		})
		if err != nil {
			t.Fatalf("marshal spec: %v", err)
		}
		if err := os.WriteFile(specPath, rawSpec, 0o644); err != nil {
			t.Fatalf("write spec: %v", err)
		}
		var out, errOut bytes.Buffer
		code := runEngineCommand(&out, &errOut, []string{
			"climb",
			"--candidates", fastPath,
			"--context-spec", specPath,
			"--json",
		})
		if code == 0 {
			t.Fatalf("expected non-zero exit code for blocked context-spec file")
		}
		var report climb.HotReloadClimbReport
		if err := json.Unmarshal(out.Bytes(), &report); err != nil {
			t.Fatalf("decode report: %v", err)
		}
		if report.Preflight == nil || report.Preflight.Verdict != climb.VerdictBlock {
			t.Fatalf("expected BLOCK preflight from context-spec file, got %+v", report.Preflight)
		}
	})
}
