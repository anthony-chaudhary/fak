package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/climb"
)

type kvFlags map[string]string

func (k *kvFlags) String() string {
	return fmt.Sprint(map[string]string(*k))
}

func (k *kvFlags) Set(value string) error {
	idx := strings.IndexByte(value, '=')
	if idx <= 0 {
		return fmt.Errorf("expected key=value, got %q", value)
	}
	if *k == nil {
		*k = make(map[string]string)
	}
	(*k)[strings.TrimSpace(value[:idx])] = strings.TrimSpace(value[idx+1:])
	return nil
}

func runEngineComponents(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak engine components", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("url", "", "live enginekit HTTP base URL")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" {
		fmt.Fprintln(stderr, "usage: fak engine components --url <addr> [--json]")
		return 2
	}

	status, raw, err := doEngineJSONRequest(http.MethodGet, normalizeEngineURL(*addr)+"/v1/engine/components", nil)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine components: %v\n", err)
		return 1
	}
	if status != http.StatusOK {
		fmt.Fprintf(stderr, "fak engine components: %s\n", extractEngineHTTPError(status, raw))
		return 1
	}

	var inv enginekit.ComponentInventory
	if err := json.Unmarshal(raw, &inv); err != nil {
		fmt.Fprintf(stderr, "fak engine components: decode response: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeJSONLine(stdout, stderr, inv)
	}
	fmt.Fprintf(stdout, "COMPONENTS | engine=%s gen=%d count=%d spec=%s\n", inv.EngineID, inv.Generation, len(inv.Components), inv.SpecDigest)
	for _, c := range inv.Components {
		fmt.Fprintf(stdout, "  %s\tplane=%s\tgen=%d\tdigest=%s\n", c.ID, c.Plane, c.Generation, c.ArtifactDigest)
	}
	return 0
}

func runEngineReload(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak engine reload", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("url", "", "live enginekit HTTP base URL")
	component := fs.String("component", "", "component ID to hot-reload")
	plane := fs.String("plane", string(enginekit.PlaneHardware), "target engine plane")
	source := fs.String("source", "", "source file or directory path for kernel compilation")
	artifact := fs.String("artifact", "", "precompiled kernel artifact path")
	toolchain := fs.String("toolchain", "", "kernel build toolchain (go, c-cc, nvcc-ptx)")
	buildCmd := fs.String("build-cmd", "", "custom space-separated build command with {source}/{output}")
	var cfg kvFlags
	fs.Var(&cfg, "config", "component config key=value (repeatable)")
	kernelSlot := fs.String("kernel-slot", "", "live in-process kernel slot for nvcc-ptx images (e.g. argmax_f32)")
	kernelEntry := fs.String("kernel-entry", "", "PTX entry symbol for --kernel-slot (default: slot's entry)")
	parity := fs.Bool("parity", false, "require output parity against baseline")
	rollbackOnReg := fs.Bool("rollback-on-regression", false, "automatically roll back on latency regression")
	dryRun := fs.Bool("dry-run", false, "validate and evaluate without committing generation")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" || strings.TrimSpace(*component) == "" {
		fmt.Fprintln(stderr, "usage: fak engine reload --url <addr> --component <id> [--plane hardware] [--source <path>] [--artifact <path>] [--config k=v] [--kernel-slot <slot>] [--kernel-entry <sym>] [--parity] [--rollback-on-regression] [--dry-run] [--json]")
		return 2
	}

	reqBody := enginekit.HotReloadRequest{
		ComponentID:          *component,
		Plane:                enginekit.EnginePlane(*plane),
		SourcePath:           *source,
		ArtifactPath:         *artifact,
		Toolchain:            *toolchain,
		BuildCmd:             strings.Fields(*buildCmd),
		Config:               map[string]string(cfg),
		RequireParity:        *parity,
		RollbackOnRegression: *rollbackOnReg,
		DryRun:               *dryRun,
	}
	if slot := strings.TrimSpace(*kernelSlot); slot != "" {
		if reqBody.Config == nil {
			reqBody.Config = make(map[string]string, 2)
		}
		reqBody.Config[enginekit.ConfigKernelSlot] = slot
		if entry := strings.TrimSpace(*kernelEntry); entry != "" {
			reqBody.Config[enginekit.ConfigKernelEntry] = entry
		}
	}
	status, raw, err := doEngineJSONRequest(http.MethodPost, normalizeEngineURL(*addr)+"/v1/engine/components/reload", reqBody)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine reload: %v\n", err)
		return 1
	}

	var receipt enginekit.HotReloadReceipt
	if (status == http.StatusOK || status == http.StatusConflict) && json.Unmarshal(raw, &receipt) == nil && receipt.Status != "" {
		if *asJSON {
			if code := writeJSONLine(stdout, stderr, receipt); code != 0 {
				return code
			}
		} else {
			fmt.Fprintln(stdout, formatHotReloadVerdict(receipt))
		}
		if receipt.Status == enginekit.HotReloadApplied {
			return 0
		}
		if receipt.Status == enginekit.HotReloadRejected || receipt.Status == enginekit.HotReloadRolledBack {
			return 3
		}
		return 1
	}

	fmt.Fprintf(stderr, "fak engine reload: %s\n", extractEngineHTTPError(status, raw))
	return 1
}

func runEngineRollback(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak engine rollback", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("url", "", "live enginekit HTTP base URL")
	generation := fs.Int("generation", 0, "target generation to roll back to (0 for previous)")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" {
		fmt.Fprintln(stderr, "usage: fak engine rollback --url <addr> [--generation N] [--json]")
		return 2
	}

	reqBody := map[string]int{"generation": *generation}
	status, raw, err := doEngineJSONRequest(http.MethodPost, normalizeEngineURL(*addr)+"/v1/engine/components/rollback", reqBody)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine rollback: %v\n", err)
		return 1
	}
	if status != http.StatusOK {
		fmt.Fprintf(stderr, "fak engine rollback: %s\n", extractEngineHTTPError(status, raw))
		return 1
	}

	var receipt enginekit.HotReloadReceipt
	if err := json.Unmarshal(raw, &receipt); err != nil {
		fmt.Fprintf(stderr, "fak engine rollback: decode response: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeJSONLine(stdout, stderr, receipt)
	}
	fmt.Fprintln(stdout, formatRollbackVerdict(receipt))
	return 0
}

func runEngineWatch(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak engine watch", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("url", "", "live enginekit HTTP base URL")
	component := fs.String("component", "", "component ID to watch and hot-reload")
	plane := fs.String("plane", string(enginekit.PlaneHardware), "target engine plane")
	source := fs.String("source", "", "source file path to watch")
	toolchain := fs.String("toolchain", "", "kernel build toolchain (go, c-cc, nvcc-ptx)")
	buildCmd := fs.String("build-cmd", "", "custom space-separated build command with {source}/{output}")
	interval := fs.Duration("interval", 500*time.Millisecond, "poll interval")
	parity := fs.Bool("parity", true, "require output parity against baseline")
	rollbackOnReg := fs.Bool("rollback-on-regression", true, "automatically roll back on latency regression")
	maxEvents := fs.Int("max-events", 0, "stop after N reload events (0 = run until interrupted)")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" || strings.TrimSpace(*component) == "" || strings.TrimSpace(*source) == "" {
		fmt.Fprintln(stderr, "usage: fak engine watch --url <addr> --component <id> --source <path> [--plane hardware] [--interval 500ms] [--parity] [--rollback-on-regression] [--toolchain go] [--build-cmd \"...\"] [--max-events N] [--json]")
		return 2
	}
	absSrc, err := filepath.Abs(*source)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine watch: %v\n", err)
		return 1
	}
	lastHash, err := fileSHA256(absSrc)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine watch: %v\n", err)
		return 1
	}
	poll := *interval
	if poll <= 0 {
		poll = 250 * time.Millisecond
	}
	ticker := time.NewTicker(poll)
	defer ticker.Stop()

	events := 0
	for range ticker.C {
		curHash, err := fileSHA256(absSrc)
		if err != nil || curHash == lastHash {
			continue
		}
		lastHash = curHash
		reqBody := enginekit.HotReloadRequest{
			ComponentID:          *component,
			Plane:                enginekit.EnginePlane(*plane),
			SourcePath:           absSrc,
			Toolchain:            *toolchain,
			BuildCmd:             strings.Fields(*buildCmd),
			RequireParity:        *parity,
			RollbackOnRegression: *rollbackOnReg,
		}
		status, raw, err := doEngineJSONRequest(http.MethodPost, normalizeEngineURL(*addr)+"/v1/engine/components/reload", reqBody)
		if err != nil {
			fmt.Fprintf(stderr, "fak engine watch: %v\n", err)
			continue
		}
		var receipt enginekit.HotReloadReceipt
		if (status == http.StatusOK || status == http.StatusConflict) && json.Unmarshal(raw, &receipt) == nil && receipt.Status != "" {
			if *asJSON {
				_ = writeJSONLine(stdout, stderr, receipt)
			} else {
				fmt.Fprintln(stdout, formatHotReloadVerdict(receipt))
			}
		} else {
			fmt.Fprintf(stderr, "fak engine watch: %s\n", extractEngineHTTPError(status, raw))
		}
		events++
		if *maxEvents > 0 && events >= *maxEvents {
			return 0
		}
	}
	return 0
}

func fileSHA256(path string) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:]), nil
}

func normalizeEngineURL(raw string) string {
	u := strings.TrimRight(strings.TrimSpace(raw), "/")
	if u != "" && !strings.HasPrefix(u, "http://") && !strings.HasPrefix(u, "https://") {
		u = "http://" + u
	}
	return u
}

func doEngineJSONRequest(method, url string, body any) (int, []byte, error) {
	var bodyReader io.Reader
	if body != nil {
		encoded, err := json.Marshal(body)
		if err != nil {
			return 0, nil, err
		}
		bodyReader = bytes.NewReader(encoded)
	}
	req, err := http.NewRequest(method, url, bodyReader)
	if err != nil {
		return 0, nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	client := &http.Client{Timeout: 30 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return resp.StatusCode, nil, err
	}
	return resp.StatusCode, raw, nil
}

func extractEngineHTTPError(status int, raw []byte) string {
	var errResp struct {
		Error struct {
			Message string `json:"message"`
			Code    string `json:"code"`
		} `json:"error"`
	}
	if json.Unmarshal(raw, &errResp) == nil && errResp.Error.Message != "" {
		if errResp.Error.Code != "" {
			return fmt.Sprintf("http %d (%s): %s", status, errResp.Error.Code, errResp.Error.Message)
		}
		return fmt.Sprintf("http %d: %s", status, errResp.Error.Message)
	}
	msg := strings.TrimSpace(string(raw))
	if msg == "" {
		return fmt.Sprintf("http %d", status)
	}
	return fmt.Sprintf("http %d: %s", status, msg)
}

func formatHotReloadVerdict(r enginekit.HotReloadReceipt) string {
	parity := "SKIP"
	if r.Parity.Checked {
		if r.Parity.Passed {
			parity = "PASS"
		} else {
			parity = "FAIL"
		}
	}
	verdict := string(r.Delta.Verdict)
	if verdict == "" {
		verdict = "neutral"
	}
	line := fmt.Sprintf("HOT RELOAD | %s | component=%s gen=%d->%d parity=%s tau=%.2f->%.2fms/tok (%.2fx %s)",
		strings.ToUpper(string(r.Status)), r.ComponentID, r.PreviousGeneration, r.Generation, parity,
		r.Baseline.TauMsPerTok, r.Candidate.TauMsPerTok, r.Delta.SpeedupX, verdict)
	if r.Reason != "" && r.Status != enginekit.HotReloadApplied {
		line += " reason=" + r.Reason
	}
	return line
}

func formatRollbackVerdict(r enginekit.HotReloadReceipt) string {
	return fmt.Sprintf("ROLLBACK | %s | component=%s gen=%d->%d spec=%s",
		strings.ToUpper(string(r.Status)), r.ComponentID, r.PreviousGeneration, r.Generation, r.NewSpecDigest)
}

func writeJSONLine(stdout, stderr io.Writer, v any) int {
	if err := json.NewEncoder(stdout).Encode(v); err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	return 0
}

func runEngineClimb(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak engine climb", flag.ContinueOnError)
	fs.SetOutput(stderr)
	component := fs.String("component", "decode-kernel", "component ID to climb")
	plane := fs.String("plane", string(enginekit.PlaneHardware), "target engine plane")
	baseline := fs.String("baseline", "", "baseline kernel source path")
	candidatesCSV := fs.String("candidates", "", "comma-separated candidate kernel source paths")
	toolchain := fs.String("toolchain", "", "kernel build toolchain (go, c-cc, nvcc-ptx)")
	buildCmd := fs.String("build-cmd", "", "custom space-separated build command")
	promoteOut := fs.String("promote-out", "", "copy winning candidate source to this path")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*candidatesCSV) == "" {
		fmt.Fprintln(stderr, "usage: fak engine climb --candidates <p1,p2,...> [--baseline <path>] [--component decode-kernel] [--plane hardware] [--toolchain go] [--build-cmd \"...\"] [--promote-out <path>] [--json]")
		return 2
	}

	eng, err := enginekit.New("cli-climb-engine", "0.1.0").
		WithHardware(enginekit.HardwareTarget{Backend: "cpu", Device: "host"}).
		WithModel(enginekit.ModelTarget{ID: "climb-target"}).
		WithComponent(enginekit.Component{
			ID:         *component,
			Plane:      enginekit.EnginePlane(*plane),
			Provenance: enginekit.Provenance{Source: "cli-climb", Version: "v1"},
		}).
		Build()
	if err != nil {
		fmt.Fprintf(stderr, "fak engine climb: %v\n", err)
		return 1
	}
	r := enginekit.NewRunner(eng, enginekit.Hooks{})
	r.RegisterLoader(enginekit.EnginePlane(*plane), enginekit.NewSourceKernelReloader(enginekit.SourceKernelOptions{}))

	var candidates []climb.HotReloadCandidate
	buildArgs := strings.Fields(*buildCmd)
	for _, rawPath := range strings.Split(*candidatesCSV, ",") {
		p := strings.TrimSpace(rawPath)
		if p == "" {
			continue
		}
		candidates = append(candidates, climb.HotReloadCandidate{
			Name:        filepath.Base(p),
			ComponentID: *component,
			Plane:       enginekit.EnginePlane(*plane),
			SourcePath:  p,
			Toolchain:   *toolchain,
			BuildCmd:    buildArgs,
		})
	}
	if len(candidates) == 0 {
		fmt.Fprintln(stderr, "fak engine climb: at least one candidate is required")
		return 2
	}

	report, err := climb.RunHotReloadClimb(context.Background(), r, climb.HotReloadClimbConfig{
		ComponentID:        *component,
		Plane:              enginekit.EnginePlane(*plane),
		BaselineSourcePath: strings.TrimSpace(*baseline),
		Candidates:         candidates,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak engine climb: %v\n", err)
		return 1
	}

	if *promoteOut != "" && report.BestGeneration > report.BaselineGeneration {
		var winnerPath string
		for i, rung := range report.Rungs {
			if rung.Kept && rung.Receipt.Generation == report.BestGeneration && i < len(candidates) {
				winnerPath = candidates[i].SourcePath
				break
			}
		}
		if winnerPath != "" {
			rawWinner, err := os.ReadFile(winnerPath)
			if err != nil {
				fmt.Fprintf(stderr, "fak engine climb: read winner %s: %v\n", winnerPath, err)
				return 1
			}
			if err := os.MkdirAll(filepath.Dir(*promoteOut), 0o755); err != nil {
				fmt.Fprintf(stderr, "fak engine climb: mkdir %s: %v\n", *promoteOut, err)
				return 1
			}
			if err := os.WriteFile(*promoteOut, rawWinner, 0o644); err != nil {
				fmt.Fprintf(stderr, "fak engine climb: write winner %s: %v\n", *promoteOut, err)
				return 1
			}
		}
	}

	if *asJSON {
		return writeJSONLine(stdout, stderr, report)
	}
	fmt.Fprintf(stdout, "HOT RELOAD CLIMB | kept=%d rejected=%d rolled_back=%d speedup=%.2fx best_gen=%d\n",
		report.KeptRungs, report.RejectedRungs, report.RolledBackRungs, report.OverallSpeedupX, report.BestGeneration)
	return 0
}
