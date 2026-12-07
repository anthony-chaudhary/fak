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
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/compute/sassclimb"
	"github.com/anthony-chaudhary/fak/internal/gateway"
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

	baseURL := normalizeEngineURL(*addr)
	status, raw, err := doEngineJSONRequest(http.MethodGet, baseURL+"/v1/engine/components", nil)
	usedFakAPI := false
	if err == nil && status == http.StatusNotFound {
		status, raw, err = doEngineJSONRequest(http.MethodGet, baseURL+"/v1/fak/components", nil)
		usedFakAPI = true
	}
	if err != nil {
		fmt.Fprintf(stderr, "fak engine components: %v\n", err)
		return 1
	}
	if status != http.StatusOK {
		fmt.Fprintf(stderr, "fak engine components: %s\n", extractEngineHTTPError(status, raw))
		return 1
	}

	var inv enginekit.ComponentInventory
	if usedFakAPI {
		inv, err = decodeFakComponentInventory(raw)
	} else {
		err = json.Unmarshal(raw, &inv)
	}
	if err != nil {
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
	parity := fs.Bool("parity", false, "require output parity against baseline")
	rollbackOnReg := fs.Bool("rollback-on-regression", false, "automatically roll back on latency regression")
	dryRun := fs.Bool("dry-run", false, "validate and evaluate without committing generation")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" || strings.TrimSpace(*component) == "" {
		fmt.Fprintln(stderr, "usage: fak engine reload --url <addr> --component <id> [--plane hardware] [--source <path>] [--artifact <path>] [--config k=v] [--parity] [--rollback-on-regression] [--dry-run] [--json]")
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
	status, raw, usedFakAPI, err := doEngineReloadRequest(normalizeEngineURL(*addr), reqBody)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine reload: %v\n", err)
		return 1
	}

	receipt, ok := decodeHotReloadReceipt(status, raw, usedFakAPI)
	if ok {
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
	component := fs.String("component", "", "component ID for /v1/fak/components/rollback (default: cuda-kernel)")
	op := fs.String("op", "", "CUDA kernel op slot to roll back (e.g. rmsnorm, swiglu, add)")
	generation := fs.Int("generation", 0, "target generation to roll back to (0 for previous)")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" {
		fmt.Fprintln(stderr, "usage: fak engine rollback --url <addr> [--component <id>] [--op <op>] [--generation N] [--json]")
		return 2
	}

	baseURL := normalizeEngineURL(*addr)
	reqBody := map[string]int{"generation": *generation}
	status, raw, err := doEngineJSONRequest(http.MethodPost, baseURL+"/v1/engine/components/rollback", reqBody)
	usedFakAPI := false
	if err == nil && status == http.StatusNotFound {
		compID := strings.TrimSpace(*component)
		if compID == "" {
			compID = "cuda-kernel"
		}
		fakReq := map[string]any{"component_id": compID, "generation": *generation}
		if v := strings.TrimSpace(*op); v != "" {
			fakReq["op"] = v
		}
		status, raw, err = doEngineJSONRequest(http.MethodPost, baseURL+"/v1/fak/components/rollback", fakReq)
		usedFakAPI = true
	}
	if err != nil {
		fmt.Fprintf(stderr, "fak engine rollback: %v\n", err)
		return 1
	}
	if status != http.StatusOK {
		fmt.Fprintf(stderr, "fak engine rollback: %s\n", extractEngineHTTPError(status, raw))
		return 1
	}

	receipt, ok := decodeHotReloadReceipt(status, raw, usedFakAPI)
	if !ok {
		fmt.Fprintf(stderr, "fak engine rollback: decode response: unexpected payload\n")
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
	op := fs.String("op", "", "CUDA kernel op slot (e.g. rmsnorm, swiglu, add)")
	symbol := fs.String("symbol", "", "CUDA kernel entry symbol name")
	var cfg kvFlags
	fs.Var(&cfg, "config", "component config key=value (repeatable)")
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
		fmt.Fprintln(stderr, "usage: fak engine watch --url <addr> --component <id> --source <path> [--plane hardware] [--op <op>] [--symbol <sym>] [--config k=v] [--interval 500ms] [--parity] [--rollback-on-regression] [--toolchain go] [--build-cmd \"...\"] [--max-events N] [--json]")
		return 2
	}
	absSrc, err := filepath.Abs(*source)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine watch: %v\n", err)
		return 1
	}
	statInfo, err := os.Stat(absSrc)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine watch: %v\n", err)
		return 1
	}
	lastMod := statInfo.ModTime()
	lastSize := statInfo.Size()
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
		curStat, err := os.Stat(absSrc)
		if err != nil {
			continue
		}
		if curStat.ModTime().Equal(lastMod) && curStat.Size() == lastSize {
			continue
		}
		lastMod = curStat.ModTime()
		lastSize = curStat.Size()
		curHash, err := fileSHA256(absSrc)
		if err != nil || curHash == lastHash {
			continue
		}
		lastHash = curHash
		var watchCfg map[string]string
		if len(cfg) > 0 || strings.TrimSpace(*op) != "" || strings.TrimSpace(*symbol) != "" {
			watchCfg = make(map[string]string, len(cfg)+2)
			for k, v := range cfg {
				watchCfg[k] = v
			}
			if v := strings.TrimSpace(*op); v != "" {
				watchCfg["op"] = v
			}
			if v := strings.TrimSpace(*symbol); v != "" {
				watchCfg["symbol"] = v
			}
		}
		reqBody := enginekit.HotReloadRequest{
			ComponentID:          *component,
			Plane:                enginekit.EnginePlane(*plane),
			SourcePath:           absSrc,
			Toolchain:            *toolchain,
			BuildCmd:             strings.Fields(*buildCmd),
			Config:               watchCfg,
			RequireParity:        *parity,
			RollbackOnRegression: *rollbackOnReg,
		}
		status, raw, usedFakAPI, err := doEngineReloadRequest(normalizeEngineURL(*addr), reqBody)
		if err != nil {
			fmt.Fprintf(stderr, "fak engine watch: %v\n", err)
			continue
		}
		receipt, ok := decodeHotReloadReceipt(status, raw, usedFakAPI)
		if ok {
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

const (
	defaultEngineHTTPTimeout      = 30 * time.Second
	defaultRemoteClimbHTTPTimeout = 5 * time.Minute
)

func extractCUDAOpAndSymbol(req enginekit.HotReloadRequest) (string, string) {
	op := ""
	sym := ""
	if req.Config != nil {
		op = strings.TrimSpace(req.Config[enginekit.ConfigKernelSlot])
		if op == "" {
			op = strings.TrimSpace(req.Config["op"])
		}
		sym = strings.TrimSpace(req.Config[enginekit.ConfigKernelEntry])
		if sym == "" {
			sym = strings.TrimSpace(req.Config["symbol"])
		}
	}
	return op, sym
}

func doEngineReloadRequest(baseURL string, reqBody enginekit.HotReloadRequest) (int, []byte, bool, error) {
	return doEngineReloadRequestWithTimeout(baseURL, reqBody, defaultEngineHTTPTimeout)
}

func doEngineReloadRequestWithTimeout(baseURL string, reqBody enginekit.HotReloadRequest, timeout time.Duration) (int, []byte, bool, error) {
	status, raw, err := doEngineJSONRequestWithTimeout(http.MethodPost, baseURL+"/v1/engine/components/reload", reqBody, timeout)
	if err != nil || status != http.StatusNotFound {
		return status, raw, false, err
	}
	op, sym := extractCUDAOpAndSymbol(reqBody)
	parity := reqBody.RequireParity
	payload := compute.CUDAHotReloadRequest{
		Op:                     op,
		SourcePath:             reqBody.SourcePath,
		Symbol:                 sym,
		Parity:                 &parity,
		RollbackOnRegression:   reqBody.RollbackOnRegression,
		RegressionTolerancePct: reqBody.RegressionTolerancePct,
	}
	fakReq := map[string]any{
		"component_id": reqBody.ComponentID,
		"payload":      payload,
	}
	status, raw, err = doEngineJSONRequestWithTimeout(http.MethodPost, baseURL+"/v1/fak/components/reload", fakReq, timeout)
	return status, raw, true, err
}

func decodeFakComponentInventory(raw []byte) (enginekit.ComponentInventory, error) {
	var list gateway.ComponentListResponse
	if err := json.Unmarshal(raw, &list); err != nil {
		return enginekit.ComponentInventory{}, err
	}
	inv := enginekit.ComponentInventory{
		EngineID:   "fak-serve",
		Components: make([]enginekit.ComponentState, 0, len(list.Components)),
	}
	for _, c := range list.Components {
		if c.Generation > inv.Generation {
			inv.Generation = c.Generation
		}
		inv.Components = append(inv.Components, enginekit.ComponentState{
			Component: enginekit.Component{
				ID:    c.ComponentID,
				Plane: enginekit.EnginePlane(c.Plane),
			},
			Generation:     c.Generation,
			ArtifactDigest: c.Source,
		})
	}
	return inv, nil
}

func decodeHotReloadReceipt(status int, raw []byte, usedFakAPI bool) (enginekit.HotReloadReceipt, bool) {
	if status != http.StatusOK && status != http.StatusConflict {
		return enginekit.HotReloadReceipt{}, false
	}
	if !usedFakAPI {
		var receipt enginekit.HotReloadReceipt
		if json.Unmarshal(raw, &receipt) == nil && receipt.Status != "" {
			return receipt, true
		}
		return enginekit.HotReloadReceipt{}, false
	}
	var res gateway.ComponentReloadResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return enginekit.HotReloadReceipt{}, false
	}
	receipt := enginekit.HotReloadReceipt{
		ComponentID:    res.ComponentID,
		Plane:          enginekit.EnginePlane(res.Plane),
		Generation:     res.Generation,
		ArtifactDigest: res.Digest,
	}
	switch {
	case res.Reloaded:
		receipt.Status = enginekit.HotReloadApplied
	case res.RolledBack:
		receipt.Status = enginekit.HotReloadRolledBack
	default:
		return enginekit.HotReloadReceipt{}, false
	}
	if strings.TrimSpace(res.Summary) != "" {
		var cudaRec compute.CUDAHotReloadReceipt
		if json.Unmarshal([]byte(res.Summary), &cudaRec) == nil && (cudaRec.Status != "" || cudaRec.Op != "") {
			receipt.PreviousGeneration = cudaRec.PreviousGeneration
			receipt.Parity = enginekit.ParityReport{
				Checked: cudaRec.ParityChecked,
				Passed:  cudaRec.ParityPassed,
				MaxDiff: cudaRec.MaxAbsDiff,
				Reason:  cudaRec.Reason,
			}
			if cudaRec.BaselineUs > 0 {
				receipt.Baseline.TauMsPerTok = cudaRec.BaselineUs / 1000.0
			}
			if cudaRec.SwappedUs > 0 {
				receipt.Candidate.TauMsPerTok = cudaRec.SwappedUs / 1000.0
			}
			if cudaRec.SpeedupX > 0 {
				receipt.Delta.SpeedupX = cudaRec.SpeedupX
			}
			if cudaRec.Reason != "" {
				receipt.Reason = cudaRec.Reason
			}
			switch cudaRec.Status {
			case "rolled_back":
				receipt.Status = enginekit.HotReloadRolledBack
			case "rejected":
				receipt.Status = enginekit.HotReloadRejected
			}
		}
	}
	return receipt, true
}

func doEngineJSONRequest(method, url string, body any) (int, []byte, error) {
	return doEngineJSONRequestWithTimeout(method, url, body, defaultEngineHTTPTimeout)
}

func doEngineJSONRequestWithTimeout(method, url string, body any, timeout time.Duration) (int, []byte, error) {
	if timeout <= 0 {
		timeout = defaultEngineHTTPTimeout
	}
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
	client := &http.Client{Timeout: timeout}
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
	addr := fs.String("url", "", "live enginekit HTTP base URL")
	component := fs.String("component", "decode-kernel", "component ID to climb")
	plane := fs.String("plane", string(enginekit.PlaneHardware), "target engine plane")
	baseline := fs.String("baseline", "", "baseline kernel source path")
	candidatesCSV := fs.String("candidates", "", "comma-separated candidate kernel source paths")
	toolchain := fs.String("toolchain", "", "kernel build toolchain (go, c-cc, nvcc-ptx)")
	buildCmd := fs.String("build-cmd", "", "custom space-separated build command")
	promoteOut := fs.String("promote-out", "", "copy winning candidate source to this path")
	tournament := fs.Bool("tournament", false, "evaluate candidates in parallel tournament mode")
	concurrency := fs.Int("concurrency", 0, "max concurrent candidate compilations")
	continueOnErr := fs.Bool("continue-on-error", false, "record compile/load errors as rejected rungs instead of aborting")
	timeout := fs.Duration("timeout", defaultRemoteClimbHTTPTimeout, "HTTP timeout for remote climb requests")
	gatewayMode := fs.Bool("gateway", false, "drive live fak serve /v1/fak/components/reload CUDA batch climb")
	op := fs.String("op", "", "CUDA kernel op slot (rmsnorm, swiglu, add) for --gateway mode")
	sassPriors := fs.Bool("sass-priors", false, "rank candidates using embedded SASS corpus priors")
	sassStaticGate := fs.Bool("sass-static-gate", false, "reject candidates failing static SASS audit before execution")
	sassArch := fs.String("sass-arch", sassclimb.DefaultArch, "target SM architecture for SASS priors and static gate")
	sassWinnerOut := fs.String("sass-winner-out", "", "append winning fak.sass-climb-pairs/1 JSONL records to this path")
	contextSpecPath := fs.String("context-spec", "", "path to JSON ContextSpec for preflight gating")
	hwFlag := fs.String("hw", "", "target hardware for context preflight")
	quantFlag := fs.String("quant", "", "target quantization format for context preflight")
	bestQuantFlag := fs.String("best-quant", "", "best known supported quantization format for context preflight")
	batchRegimeFlag := fs.String("batch-regime", "", "batch regime (single|small|serving) for context preflight")
	phaseFlag := fs.String("phase", "", "execution phase (prefill|decode) for context preflight")
	leverFlag := fs.String("lever", "", "optimization lever for context preflight")
	pctOfFloorFlag := fs.Float64("pct-of-floor", 0, "current percentage of physical floor for context preflight")
	tokenFloorRatioFlag := fs.Float64("token-floor-ratio", 0, "current latency ratio to token floor for context preflight")
	sharePctFlag := fs.Float64("share-pct", 0, "Amdahl end-to-end latency share percentage for context preflight")
	contextExceptionFlag := fs.String("context-exception", "", "explicit exception for context preflight")
	allowPreflightOverride := fs.Bool("allow-preflight-override", false, "proceed despite context preflight JUMP/BLOCK verdict")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*candidatesCSV) == "" {
		fmt.Fprintln(stderr, "usage: fak engine climb --candidates <p1,p2,...> [--url <addr>] [--baseline <path>] [--component decode-kernel] [--plane hardware] [--toolchain go] [--build-cmd \"...\"] [--promote-out <path>] [--tournament] [--concurrency N] [--continue-on-error] [--gateway] [--op rmsnorm] [--sass-priors] [--sass-static-gate] [--sass-arch sm_120] [--sass-winner-out <path>] [--json]")
		return 2
	}

	useGateway := *gatewayMode || isGatewayURL(*addr)
	compID := strings.TrimSpace(*component)
	if useGateway && (compID == "" || compID == "decode-kernel") {
		compID = "cuda-kernel"
	} else if compID == "" {
		compID = "decode-kernel"
	}
	opName := strings.TrimSpace(*op)
	if useGateway && opName == "" {
		opName = "rmsnorm"
	}

	var candidates []climb.HotReloadCandidate
	buildArgs := strings.Fields(*buildCmd)
	targetArch := strings.TrimSpace(*sassArch)
	if targetArch == "" {
		targetArch = sassclimb.DefaultArch
	}
	useSASS := *sassPriors || *sassStaticGate || strings.TrimSpace(*sassWinnerOut) != ""
	for _, rawPath := range strings.Split(*candidatesCSV, ",") {
		p := strings.TrimSpace(rawPath)
		if p == "" {
			continue
		}
		var candCfg map[string]string
		if opName != "" {
			candCfg = map[string]string{"op": opName}
		}
		candArch := ""
		if useSASS {
			candArch = targetArch
		}
		candidates = append(candidates, climb.HotReloadCandidate{
			Name:        filepath.Base(p),
			ComponentID: compID,
			Plane:       enginekit.EnginePlane(*plane),
			SourcePath:  p,
			Toolchain:   *toolchain,
			BuildCmd:    buildArgs,
			Config:      candCfg,
			OpFamily:    opName,
			Arch:        candArch,
		})
	}
	if len(candidates) == 0 {
		fmt.Fprintln(stderr, "fak engine climb: at least one candidate is required")
		return 2
	}

	var contextSpec climb.ContextSpec
	if specPath := strings.TrimSpace(*contextSpecPath); specPath != "" {
		rawSpec, readErr := os.ReadFile(specPath)
		if readErr != nil {
			fmt.Fprintf(stderr, "fak engine climb: read --context-spec %s: %v\n", specPath, readErr)
			return 2
		}
		if unmarshalErr := json.Unmarshal(rawSpec, &contextSpec); unmarshalErr != nil {
			fmt.Fprintf(stderr, "fak engine climb: parse --context-spec %s: %v\n", specPath, unmarshalErr)
			return 2
		}
		if !contextSpec.HotReloadAvailable && !contextSpec.UsingHotReload {
			contextSpec.HotReloadAvailable = true
			contextSpec.UsingHotReload = true
		}
	} else {
		contextSpec.HotReloadAvailable = true
		contextSpec.UsingHotReload = true
	}
	if v := strings.TrimSpace(*hwFlag); v != "" {
		contextSpec.Hardware = v
	} else if strings.TrimSpace(contextSpec.Hardware) == "" && targetArch != "" {
		contextSpec.Hardware = targetArch
	}
	if v := strings.TrimSpace(*quantFlag); v != "" {
		contextSpec.TargetQuant = v
	}
	if v := strings.TrimSpace(*bestQuantFlag); v != "" {
		contextSpec.BestKnownQuant = v
	}
	if v := strings.TrimSpace(*batchRegimeFlag); v != "" {
		contextSpec.BatchRegime = v
	}
	if v := strings.TrimSpace(*phaseFlag); v != "" {
		contextSpec.Phase = v
	}
	if v := strings.TrimSpace(*leverFlag); v != "" {
		contextSpec.Lever = v
	}
	if *pctOfFloorFlag > 0 {
		contextSpec.PctOfFloor = *pctOfFloorFlag
	}
	if *tokenFloorRatioFlag > 0 {
		contextSpec.TokenFloorRatio = *tokenFloorRatioFlag
	}
	if *sharePctFlag > 0 {
		contextSpec.AmdahlSharePct = *sharePctFlag
	}
	if v := strings.TrimSpace(*contextExceptionFlag); v != "" {
		contextSpec.Exception = v
	}

	preflight := climb.EvaluateContext(contextSpec)
	if preflight.Verdict != climb.VerdictProceed && !*allowPreflightOverride {
		blockedReport := climb.HotReloadClimbReport{
			Schema:    climb.HotReloadClimbSchema,
			Preflight: &preflight,
		}
		if *asJSON {
			_ = writeJSONLine(stdout, stderr, blockedReport)
		}
		fmt.Fprintf(stderr, "fak engine climb: context preflight %s: %s\n", preflight.Verdict, preflight.Summary)
		return 1
	}

	var (
		priorScorer climb.PriorScorer
		staticGate  climb.StaticGate
		winnerSink  climb.WinnerPairSink
	)
	if *sassPriors || *sassStaticGate {
		adapter, adapterErr := sassclimb.NewEmbeddedAdapter(targetArch)
		if adapterErr != nil {
			fmt.Fprintf(stderr, "fak engine climb: %v\n", adapterErr)
			return 1
		}
		if *sassPriors {
			priorScorer = adapter
		}
		if *sassStaticGate {
			staticGate = adapter
		}
	}
	if outPath := strings.TrimSpace(*sassWinnerOut); outPath != "" {
		winnerSink = sassclimb.NewCorpusFileWinnerPairSink(outPath)
	}

	var (
		report climb.HotReloadClimbReport
		err    error
	)
	if strings.TrimSpace(*addr) != "" {
		if useGateway {
			report, err = runRemoteGatewayClimb(*addr, compID, enginekit.EnginePlane(*plane), opName, strings.TrimSpace(*baseline), candidates, *concurrency, *continueOnErr, *timeout)
		} else {
			report, err = runRemoteEngineClimbWithTimeout(*addr, compID, enginekit.EnginePlane(*plane), strings.TrimSpace(*baseline), candidates, *tournament, *concurrency, *continueOnErr, *timeout)
		}
	} else {
		eng, buildErr := enginekit.New("cli-climb-engine", "0.1.0").
			WithHardware(enginekit.HardwareTarget{Backend: "cpu", Device: "host"}).
			WithModel(enginekit.ModelTarget{ID: "climb-target"}).
			WithComponent(enginekit.Component{
				ID:         *component,
				Plane:      enginekit.EnginePlane(*plane),
				Provenance: enginekit.Provenance{Source: "cli-climb", Version: "v1"},
			}).
			Build()
		if buildErr != nil {
			fmt.Fprintf(stderr, "fak engine climb: %v\n", buildErr)
			return 1
		}
		r := enginekit.NewRunner(eng, enginekit.Hooks{})
		r.RegisterLoader(enginekit.EnginePlane(*plane), enginekit.NewSourceKernelReloader(enginekit.SourceKernelOptions{}))

		report, err = climb.RunHotReloadClimb(context.Background(), r, climb.HotReloadClimbConfig{
			ComponentID:            *component,
			Plane:                  enginekit.EnginePlane(*plane),
			BaselineSourcePath:     strings.TrimSpace(*baseline),
			Candidates:             candidates,
			Tournament:             *tournament,
			MaxConcurrency:         *concurrency,
			ContinueOnError:        *continueOnErr,
			PriorScorer:            priorScorer,
			StaticGate:             staticGate,
			WinnerPairSink:         winnerSink,
			ContextSpec:            &contextSpec,
			AllowPreflightOverride: *allowPreflightOverride,
		})
	}
	if err != nil {
		fmt.Fprintf(stderr, "fak engine climb: %v\n", err)
		return 1
	}
	if report.Preflight == nil {
		report.Preflight = &preflight
	}

	if *promoteOut != "" && report.BestGeneration > report.BaselineGeneration {
		candByName := make(map[string]string, len(candidates))
		for _, c := range candidates {
			if c.Name != "" {
				candByName[c.Name] = c.SourcePath
			}
		}
		var winnerPath string
		for i, rung := range report.Rungs {
			if rung.Kept && rung.Receipt.Generation == report.BestGeneration {
				if p, ok := candByName[rung.Name]; ok && p != "" {
					winnerPath = p
					break
				}
				if i < len(candidates) {
					winnerPath = candidates[i].SourcePath
					break
				}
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

func runRemoteEngineClimb(
	addr string,
	component string,
	plane enginekit.EnginePlane,
	baseline string,
	candidates []climb.HotReloadCandidate,
	tournament bool,
	concurrency int,
	continueOnErr bool,
) (climb.HotReloadClimbReport, error) {
	return runRemoteEngineClimbWithTimeout(addr, component, plane, baseline, candidates, tournament, concurrency, continueOnErr, defaultRemoteClimbHTTPTimeout)
}

func runRemoteEngineClimbWithTimeout(
	addr string,
	component string,
	plane enginekit.EnginePlane,
	baseline string,
	candidates []climb.HotReloadCandidate,
	tournament bool,
	concurrency int,
	continueOnErr bool,
	timeout time.Duration,
) (climb.HotReloadClimbReport, error) {
	if timeout <= 0 {
		timeout = defaultRemoteClimbHTTPTimeout
	}
	baseURL := normalizeEngineURL(addr)
	totalStart := time.Now()
	report := climb.HotReloadClimbReport{
		Schema:          climb.HotReloadClimbSchema,
		OverallSpeedupX: 1.0,
		Rungs:           make([]climb.HotReloadRungResult, 0, len(candidates)),
	}

	if baseline != "" {
		baseReq := enginekit.HotReloadRequest{
			ComponentID: component,
			Plane:       plane,
			SourcePath:  baseline,
		}
		if len(candidates) > 0 {
			baseReq.Toolchain = candidates[0].Toolchain
			baseReq.BuildCmd = candidates[0].BuildCmd
		}
		status, raw, usedFakAPI, err := doEngineReloadRequestWithTimeout(baseURL, baseReq, timeout)
		if err != nil {
			return report, fmt.Errorf("seed baseline: %w", err)
		}
		if status != http.StatusOK {
			return report, fmt.Errorf("seed baseline: %s", extractEngineHTTPError(status, raw))
		}
		baseRec, ok := decodeHotReloadReceipt(status, raw, usedFakAPI)
		if !ok {
			return report, fmt.Errorf("decode baseline receipt: unexpected payload")
		}
		if baseRec.Status != enginekit.HotReloadApplied {
			return report, fmt.Errorf("seed baseline status %s: %s", baseRec.Status, baseRec.Reason)
		}
		if report.EngineID == "" && baseRec.EngineID != "" {
			report.EngineID = baseRec.EngineID
		}
		report.BaselineGeneration = baseRec.Generation
		report.BestGeneration = baseRec.Generation
		report.BaselineTauMs = baseRec.Candidate.TauMsPerTok
		report.BestTauMs = baseRec.Candidate.TauMsPerTok
	}

	if tournament {
		reqs := make([]enginekit.HotReloadRequest, 0, len(candidates))
		for _, c := range candidates {
			compID := c.ComponentID
			if compID == "" {
				compID = component
			}
			p := c.Plane
			if p == "" {
				p = plane
			}
			reqs = append(reqs, enginekit.HotReloadRequest{
				ComponentID:          compID,
				Plane:                p,
				SourcePath:           c.SourcePath,
				ArtifactPath:         c.ArtifactPath,
				Toolchain:            c.Toolchain,
				BuildCmd:             c.BuildCmd,
				Config:               c.Config,
				RequireParity:        true,
				RollbackOnRegression: true,
			})
		}
		payload := struct {
			Candidates      []enginekit.HotReloadRequest `json:"candidates"`
			MaxConcurrency  int                          `json:"max_concurrency,omitempty"`
			ContinueOnError bool                         `json:"continue_on_error,omitempty"`
			SelectBest      bool                         `json:"select_best,omitempty"`
		}{
			Candidates:      reqs,
			MaxConcurrency:  concurrency,
			ContinueOnError: continueOnErr,
			SelectBest:      true,
		}
		status, raw, err := doEngineJSONRequestWithTimeout(http.MethodPost, baseURL+"/v1/engine/components/reload/batch", payload, timeout)
		if err == nil && status == http.StatusNotFound {
			return runRemoteFakBatchClimb(baseURL, component, plane, candidates, reqs, concurrency, continueOnErr, timeout, report, totalStart)
		}
		if err != nil {
			return report, err
		}
		if status != http.StatusOK {
			return report, fmt.Errorf("%s", extractEngineHTTPError(status, raw))
		}
		var batchResp struct {
			EngineID           string  `json:"engine_id"`
			BaselineGeneration int     `json:"baseline_generation"`
			WinnerIndex        int     `json:"winner_index"`
			WinnerGeneration   int     `json:"winner_generation"`
			TotalWallMs        float64 `json:"total_wall_ms"`
			CompileWallMs      float64 `json:"compile_wall_ms"`
			EvalWallMs         float64 `json:"eval_wall_ms"`
			CandidatesPerSec   float64 `json:"candidates_per_sec"`
			UsefulProgressRate float64 `json:"useful_progress_rate"`
			Results            []struct {
				Index   int                        `json:"index"`
				Receipt enginekit.HotReloadReceipt `json:"receipt"`
				Error   string                     `json:"error,omitempty"`
			} `json:"results"`
		}
		if err := json.Unmarshal(raw, &batchResp); err != nil {
			return report, fmt.Errorf("decode batch response: %w", err)
		}
		report.EngineID = batchResp.EngineID
		if report.BaselineGeneration == 0 {
			report.BaselineGeneration = batchResp.BaselineGeneration
		}
		report.BestGeneration = batchResp.WinnerGeneration
		report.TotalWallMs = batchResp.TotalWallMs
		report.CompileWallMs = batchResp.CompileWallMs
		report.EvalWallMs = batchResp.EvalWallMs
		report.CandidatesPerSec = batchResp.CandidatesPerSec
		report.UsefulProgressRate = batchResp.UsefulProgressRate

		for i, item := range batchResp.Results {
			name := fmt.Sprintf("rung-%d", i+1)
			if i < len(candidates) && candidates[i].Name != "" {
				name = candidates[i].Name
			}
			rec := item.Receipt
			if item.Error != "" {
				report.FailedRungs++
				report.RejectedRungs++
				if rec.Status == "" {
					rec.Status = enginekit.HotReloadRejected
					rec.Reason = item.Error
				}
			} else {
				switch rec.Status {
				case enginekit.HotReloadApplied:
					report.KeptRungs++
				case enginekit.HotReloadRejected:
					report.RejectedRungs++
				case enginekit.HotReloadRolledBack:
					report.RolledBackRungs++
				}
			}
			if report.EngineID == "" && rec.EngineID != "" {
				report.EngineID = rec.EngineID
			}
			if report.BaselineGeneration == 0 && rec.PreviousGeneration > 0 {
				report.BaselineGeneration = rec.PreviousGeneration
			}
			if report.BaselineTauMs == 0 && rec.Baseline.TauMsPerTok > 0 {
				report.BaselineTauMs = rec.Baseline.TauMsPerTok
			}
			kept := item.Index == batchResp.WinnerIndex && rec.Status == enginekit.HotReloadApplied
			if kept && rec.Candidate.TauMsPerTok > 0 {
				report.BestTauMs = rec.Candidate.TauMsPerTok
			}
			report.Rungs = append(report.Rungs, climb.HotReloadRungResult{
				Rung:    i + 1,
				Name:    name,
				Receipt: rec,
				Kept:    kept,
			})
		}
		if report.BaselineTauMs > 0 && report.BestTauMs > 0 {
			report.OverallSpeedupX = report.BaselineTauMs / report.BestTauMs
		}
		return report, nil
	}

	for i, c := range candidates {
		compID := c.ComponentID
		if compID == "" {
			compID = component
		}
		p := c.Plane
		if p == "" {
			p = plane
		}
		name := c.Name
		if name == "" {
			name = fmt.Sprintf("rung-%d", i+1)
		}
		status, raw, usedFakAPI, err := doEngineReloadRequestWithTimeout(baseURL, enginekit.HotReloadRequest{
			ComponentID:          compID,
			Plane:                p,
			SourcePath:           c.SourcePath,
			ArtifactPath:         c.ArtifactPath,
			Toolchain:            c.Toolchain,
			BuildCmd:             c.BuildCmd,
			Config:               c.Config,
			RequireParity:        true,
			RollbackOnRegression: true,
		}, timeout)
		if err != nil {
			if !continueOnErr {
				return report, fmt.Errorf("rung %d (%s): %w", i+1, name, err)
			}
			report.FailedRungs++
			report.RejectedRungs++
			report.Rungs = append(report.Rungs, climb.HotReloadRungResult{
				Rung:    i + 1,
				Name:    name,
				Receipt: enginekit.HotReloadReceipt{ComponentID: compID, Plane: p, Status: enginekit.HotReloadRejected, Reason: err.Error()},
			})
			continue
		}
		rec, ok := decodeHotReloadReceipt(status, raw, usedFakAPI)
		if !ok {
			msg := extractEngineHTTPError(status, raw)
			if !continueOnErr {
				return report, fmt.Errorf("rung %d (%s): %s", i+1, name, msg)
			}
			report.FailedRungs++
			report.RejectedRungs++
			report.Rungs = append(report.Rungs, climb.HotReloadRungResult{
				Rung:    i + 1,
				Name:    name,
				Receipt: enginekit.HotReloadReceipt{ComponentID: compID, Plane: p, Status: enginekit.HotReloadRejected, Reason: msg},
			})
			continue
		}
		if report.EngineID == "" && rec.EngineID != "" {
			report.EngineID = rec.EngineID
		}
		if report.BaselineGeneration == 0 && rec.PreviousGeneration > 0 {
			report.BaselineGeneration = rec.PreviousGeneration
		}
		if rec.Timing != nil {
			report.CompileWallMs += rec.Timing.CompileMs
			report.EvalWallMs += rec.Timing.BaselineEvalMs + rec.Timing.CandidateEvalMs
		}
		if report.BaselineTauMs == 0 && rec.Baseline.TauMsPerTok > 0 {
			report.BaselineTauMs = rec.Baseline.TauMsPerTok
			if report.BestTauMs == 0 {
				report.BestTauMs = rec.Baseline.TauMsPerTok
			}
		}
		kept := rec.Status == enginekit.HotReloadApplied
		switch rec.Status {
		case enginekit.HotReloadApplied:
			report.KeptRungs++
			report.BestGeneration = rec.Generation
			if rec.Candidate.TauMsPerTok > 0 {
				report.BestTauMs = rec.Candidate.TauMsPerTok
			}
		case enginekit.HotReloadRejected:
			report.RejectedRungs++
		case enginekit.HotReloadRolledBack:
			report.RolledBackRungs++
		}
		report.Rungs = append(report.Rungs, climb.HotReloadRungResult{
			Rung:    i + 1,
			Name:    name,
			Receipt: rec,
			Kept:    kept,
		})
	}
	if report.BaselineTauMs > 0 && report.BestTauMs > 0 {
		report.OverallSpeedupX = report.BaselineTauMs / report.BestTauMs
	}
	report.TotalWallMs = float64(time.Since(totalStart).Microseconds()) / 1000.0
	if report.TotalWallMs > 0 && len(candidates) > 0 {
		report.CandidatesPerSec = float64(len(candidates)) / (report.TotalWallMs / 1000.0)
	}
	if len(candidates) > 0 {
		report.UsefulProgressRate = float64(report.KeptRungs) / float64(len(candidates))
	}
	return report, nil
}

func isGatewayURL(raw string) bool {
	return strings.Contains(normalizeEngineURL(raw), "/v1/fak/components")
}

func resolveGatewayReloadURL(raw string) string {
	u := normalizeEngineURL(raw)
	switch {
	case strings.HasSuffix(u, "/components/reload"):
		return u
	case strings.HasSuffix(u, "/v1/fak/components"):
		return u + "/reload"
	default:
		return u + "/v1/fak/components/reload"
	}
}

func runRemoteGatewayClimb(
	addr string,
	component string,
	plane enginekit.EnginePlane,
	op string,
	baseline string,
	candidates []climb.HotReloadCandidate,
	concurrency int,
	continueOnErr bool,
	timeout time.Duration,
) (climb.HotReloadClimbReport, error) {
	if timeout <= 0 {
		timeout = defaultRemoteClimbHTTPTimeout
	}
	reloadURL := resolveGatewayReloadURL(addr)
	totalStart := time.Now()
	report := climb.HotReloadClimbReport{
		Schema:          climb.HotReloadClimbSchema,
		EngineID:        "fak-serve",
		OverallSpeedupX: 1.0,
		Rungs:           make([]climb.HotReloadRungResult, 0, len(candidates)),
	}
	compID := strings.TrimSpace(component)
	if compID == "" {
		compID = "cuda-kernel"
	}
	if baseline != "" {
		parity := true
		fakReq := map[string]any{
			"component_id": compID,
			"payload": compute.CUDAHotReloadRequest{
				Op:         op,
				SourcePath: baseline,
				Parity:     &parity,
			},
		}
		status, raw, err := doEngineJSONRequestWithTimeout(http.MethodPost, reloadURL, fakReq, timeout)
		if err != nil {
			return report, fmt.Errorf("seed baseline: %w", err)
		}
		if status != http.StatusOK {
			return report, fmt.Errorf("seed baseline: %s", extractEngineHTTPError(status, raw))
		}
		baseRec, ok := decodeHotReloadReceipt(status, raw, true)
		if !ok {
			return report, fmt.Errorf("decode baseline receipt: unexpected payload")
		}
		if baseRec.Status != enginekit.HotReloadApplied {
			return report, fmt.Errorf("seed baseline status %s: %s", baseRec.Status, baseRec.Reason)
		}
		report.BaselineGeneration = baseRec.Generation
		report.BestGeneration = baseRec.Generation
		report.BaselineTauMs = baseRec.Candidate.TauMsPerTok
		report.BestTauMs = baseRec.Candidate.TauMsPerTok
	}

	reqs := make([]enginekit.HotReloadRequest, 0, len(candidates))
	for _, c := range candidates {
		cfg := maps.Clone(c.Config)
		if op != "" {
			if cfg == nil {
				cfg = make(map[string]string, 1)
			}
			if strings.TrimSpace(cfg["op"]) == "" {
				cfg["op"] = op
			}
		}
		reqs = append(reqs, enginekit.HotReloadRequest{
			ComponentID:          compID,
			Plane:                plane,
			SourcePath:           c.SourcePath,
			ArtifactPath:         c.ArtifactPath,
			Toolchain:            c.Toolchain,
			BuildCmd:             c.BuildCmd,
			Config:               cfg,
			RequireParity:        true,
			RollbackOnRegression: true,
		})
	}
	return runRemoteFakBatchClimbToURL(reloadURL, compID, plane, candidates, reqs, concurrency, continueOnErr, timeout, report, totalStart)
}

func runRemoteFakBatchClimb(
	baseURL string,
	component string,
	plane enginekit.EnginePlane,
	candidates []climb.HotReloadCandidate,
	reqs []enginekit.HotReloadRequest,
	concurrency int,
	continueOnErr bool,
	timeout time.Duration,
	report climb.HotReloadClimbReport,
	totalStart time.Time,
) (climb.HotReloadClimbReport, error) {
	return runRemoteFakBatchClimbToURL(baseURL+"/v1/fak/components/reload", component, plane, candidates, reqs, concurrency, continueOnErr, timeout, report, totalStart)
}

func runRemoteFakBatchClimbToURL(
	reloadURL string,
	component string,
	plane enginekit.EnginePlane,
	candidates []climb.HotReloadCandidate,
	reqs []enginekit.HotReloadRequest,
	concurrency int,
	continueOnErr bool,
	timeout time.Duration,
	report climb.HotReloadClimbReport,
	totalStart time.Time,
) (climb.HotReloadClimbReport, error) {
	batchOp := ""
	cudaCands := make([]compute.CUDAHotReloadRequest, 0, len(reqs))
	for _, r := range reqs {
		op, sym := extractCUDAOpAndSymbol(r)
		if batchOp == "" && op != "" {
			batchOp = op
		}
		parity := r.RequireParity
		cudaCands = append(cudaCands, compute.CUDAHotReloadRequest{
			Op:                     op,
			SourcePath:             r.SourcePath,
			Symbol:                 sym,
			Parity:                 &parity,
			RollbackOnRegression:   r.RollbackOnRegression,
			RegressionTolerancePct: r.RegressionTolerancePct,
		})
	}
	compID := strings.TrimSpace(component)
	if compID == "" {
		compID = "cuda-kernel"
	}
	fakReq := map[string]any{
		"component_id": compID,
		"payload": compute.CUDAHotReloadBatchRequest{
			Op:              batchOp,
			Candidates:      cudaCands,
			MaxConcurrency:  concurrency,
			ContinueOnError: continueOnErr,
		},
	}
	status, raw, err := doEngineJSONRequestWithTimeout(http.MethodPost, reloadURL, fakReq, timeout)
	if err != nil {
		return report, err
	}
	if status != http.StatusOK {
		return report, fmt.Errorf("%s", extractEngineHTTPError(status, raw))
	}
	var res gateway.ComponentReloadResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return report, fmt.Errorf("decode fak batch reload response: %w", err)
	}
	var batchReceipt compute.CUDAHotReloadBatchReceipt
	if strings.TrimSpace(res.Summary) != "" {
		if err := json.Unmarshal([]byte(res.Summary), &batchReceipt); err != nil {
			return report, fmt.Errorf("decode fak batch receipt summary: %w", err)
		}
	}
	report.EngineID = "fak-serve"
	report.BestGeneration = batchReceipt.WinnerGeneration
	if report.BestGeneration == 0 {
		report.BestGeneration = res.Generation
	}
	report.TotalWallMs = batchReceipt.TotalWallMs
	report.CompileWallMs = batchReceipt.CompileWallMs
	for i, cr := range batchReceipt.Results {
		name := fmt.Sprintf("rung-%d", i+1)
		if i < len(candidates) && candidates[i].Name != "" {
			name = candidates[i].Name
		}
		recStatus := enginekit.HotReloadRejected
		switch cr.Status {
		case "applied":
			recStatus = enginekit.HotReloadApplied
		case "rolled_back":
			recStatus = enginekit.HotReloadRolledBack
		}
		rec := enginekit.HotReloadReceipt{
			Schema:             enginekit.HotReloadSchema,
			Status:             recStatus,
			EngineID:           "fak-serve",
			ComponentID:        compID,
			Plane:              plane,
			PreviousGeneration: cr.PreviousGeneration,
			Generation:         cr.Generation,
			ArtifactDigest:     cr.ArtifactDigest,
			Parity: enginekit.ParityReport{
				Checked: cr.ParityChecked,
				Passed:  cr.ParityPassed,
				MaxDiff: cr.MaxAbsDiff,
				Reason:  cr.Reason,
			},
			Baseline:  enginekit.EvalMetrics{TauMsPerTok: cr.BaselineUs / 1000.0},
			Candidate: enginekit.EvalMetrics{TauMsPerTok: cr.SwappedUs / 1000.0},
			Delta:     enginekit.MetricDelta{SpeedupX: cr.SpeedupX},
			Reason:    cr.Reason,
		}
		switch recStatus {
		case enginekit.HotReloadApplied:
			report.KeptRungs++
		case enginekit.HotReloadRolledBack:
			report.RolledBackRungs++
		default:
			report.RejectedRungs++
		}
		if report.EngineID == "" && rec.EngineID != "" {
			report.EngineID = rec.EngineID
		}
		if report.BaselineGeneration == 0 && rec.PreviousGeneration > 0 {
			report.BaselineGeneration = rec.PreviousGeneration
		}
		if rec.Timing != nil {
			report.CompileWallMs += rec.Timing.CompileMs
			report.EvalWallMs += rec.Timing.BaselineEvalMs + rec.Timing.CandidateEvalMs
		}
		if report.BaselineTauMs == 0 && rec.Baseline.TauMsPerTok > 0 {
			report.BaselineTauMs = rec.Baseline.TauMsPerTok
		}
		kept := i == batchReceipt.WinnerIndex && recStatus == enginekit.HotReloadApplied
		if kept && rec.Candidate.TauMsPerTok > 0 {
			report.BestTauMs = rec.Candidate.TauMsPerTok
		}
		report.Rungs = append(report.Rungs, climb.HotReloadRungResult{
			Rung:    i + 1,
			Name:    name,
			Receipt: rec,
			Kept:    kept,
		})
	}
	if report.BaselineTauMs > 0 && report.BestTauMs > 0 {
		report.OverallSpeedupX = report.BaselineTauMs / report.BestTauMs
	}
	if report.TotalWallMs <= 0 {
		report.TotalWallMs = float64(time.Since(totalStart).Microseconds()) / 1000.0
	}
	if report.TotalWallMs > 0 && len(candidates) > 0 {
		report.CandidatesPerSec = float64(len(candidates)) / (report.TotalWallMs / 1000.0)
	}
	if len(candidates) > 0 {
		report.UsefulProgressRate = float64(report.KeptRungs) / float64(len(candidates))
	}
	return report, nil
}
