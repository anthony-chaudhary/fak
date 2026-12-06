package engine

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func writeKernelVariant(t *testing.T, dir, name, prefix string, tau float64) string {
	t.Helper()
	src := fmt.Sprintf(`package main

import (
	"encoding/json"
	"os"
)

type kernelRequest struct {
	Prompt    string `+"`json:\"prompt\"`"+`
	MaxTokens int    `+"`json:\"max_tokens\"`"+`
}

type kernelResponse struct {
	Text        string  `+"`json:\"text\"`"+`
	Tokens      int     `+"`json:\"tokens\"`"+`
	TauMsPerTok float64 `+"`json:\"tau_ms_per_tok\"`"+`
	TTFTMs      float64 `+"`json:\"ttft_ms\"`"+`
	KVPressure  float64 `+"`json:\"kv_pressure\"`"+`
}

func main() {
	var req kernelRequest
	if err := json.NewDecoder(os.Stdin).Decode(&req); err != nil {
		os.Exit(2)
	}
	tokens := req.MaxTokens
	if tokens <= 0 {
		tokens = 16
	}
	_ = json.NewEncoder(os.Stdout).Encode(kernelResponse{
		Text:        %q + req.Prompt,
		Tokens:      tokens,
		TauMsPerTok: %v,
		TTFTMs:      12.0,
		KVPressure:  0.12,
	})
}
`, prefix, tau)

	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
		t.Fatalf("write %s: %v", p, err)
	}
	return p
}

func TestKernelHotReloadParityAndRollback(t *testing.T) {
	spec, err := BuildSpec()
	if err != nil {
		t.Fatalf("BuildSpec: %v", err)
	}

	cacheDir := filepath.Join(t.TempDir(), "kernel-cache")
	reloader := enginekit.NewSourceKernelReloader(enginekit.SourceKernelOptions{CacheDir: cacheDir})

	runner := enginekit.NewRunner(spec, enginekit.Hooks{})
	runner.RegisterLoader(enginekit.PlaneHardware, reloader)
	runner.RegisterLoader(enginekit.PlaneDecoding, reloader)

	ctx := context.Background()
	seedRec, err := runner.HotReload(ctx, enginekit.HotReloadRequest{
		ComponentID: "cuda-decode-kernel",
		Plane:       enginekit.PlaneDecoding,
		SourcePath:  filepath.Join(".", "kernel.go"),
	})
	if err != nil {
		t.Fatalf("seed HotReload(kernel.go): %v", err)
	}
	if seedRec.Status != enginekit.HotReloadApplied || seedRec.Generation != 2 {
		t.Fatalf("unexpected seed receipt: %+v", seedRec)
	}

	srcDir := t.TempDir()
	fastPath := writeKernelVariant(t, srcDir, "kernel_fast.go", "cuda-kernel:", 2.0)
	fastRec, err := runner.HotReload(ctx, enginekit.HotReloadRequest{
		ComponentID:   "cuda-decode-kernel",
		Plane:         enginekit.PlaneDecoding,
		SourcePath:    fastPath,
		RequireParity: true,
	})
	if err != nil {
		t.Fatalf("fast HotReload: %v", err)
	}
	if fastRec.Status != enginekit.HotReloadApplied || fastRec.Generation != 3 {
		t.Fatalf("unexpected fast receipt: %+v", fastRec)
	}
	if !fastRec.Parity.Checked || !fastRec.Parity.Passed {
		t.Fatalf("expected parity pass, got %+v", fastRec.Parity)
	}
	if fastRec.Delta.Verdict != enginekit.VerdictImproved || fastRec.Delta.SpeedupX < 2.0 {
		t.Fatalf("expected improved speedup, got %+v", fastRec.Delta)
	}

	badPath := writeKernelVariant(t, srcDir, "kernel_bad.go", "diverged:", 1.0)
	badRec, err := runner.HotReload(ctx, enginekit.HotReloadRequest{
		ComponentID:   "cuda-decode-kernel",
		Plane:         enginekit.PlaneDecoding,
		SourcePath:    badPath,
		RequireParity: true,
	})
	if err != nil {
		t.Fatalf("bad HotReload returned error: %v", err)
	}
	if badRec.Status != enginekit.HotReloadRejected || !badRec.Parity.Checked || badRec.Parity.Passed {
		t.Fatalf("expected parity rejection, got %+v", badRec)
	}
	if got := runner.Components().Generation; got != 3 {
		t.Fatalf("generation after rejected reload = %d, want 3", got)
	}

	rbRec, err := runner.Rollback(ctx, 2)
	if err != nil {
		t.Fatalf("Rollback(2): %v", err)
	}
	if rbRec.Status != enginekit.HotReloadRolledBack || rbRec.Generation != 2 || rbRec.RollbackGeneration != 2 {
		t.Fatalf("unexpected rollback receipt: %+v", rbRec)
	}
	if got := runner.Components().Generation; got != 2 {
		t.Fatalf("generation after rollback = %d, want 2", got)
	}
}
