package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/anthony-chaudhary/fak/internal/allinone"
	"github.com/anthony-chaudhary/fak/internal/appversion"
	"github.com/anthony-chaudhary/fak/internal/macfit"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelreg"
)

func runAllInOneUp(stdout, stderr io.Writer, argv []string) error {
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	fs.SetOutput(stderr)
	lockPath := fs.String("lock", "", "path to harness product lock JSON (v2)")
	bundlePath := fs.String("bundle", "", "path to .fakpack bundle")
	bundleVerifyKey := fs.String("bundle-verify-key", "", "optional verification key for bundle")
	addr := fs.String("addr", "127.0.0.1:4000", "address to bind HTTP server")
	policyPath := fs.String("policy", "", "path to security policy file")
	engineID := fs.String("engine", "inkernel", "model engine ID (default inkernel; mock only with --mock)")
	dryRun := fs.Bool("dry-run", false, "validate topology and print execution plan without running")
	mock := fs.Bool("mock", false, "enable mock engine and test components")

	if err := fs.Parse(argv); err != nil {
		return &upExitError{Code: 2, Err: err, Printed: true}
	}

	explicit := explicitFlagNames(fs)
	resolvedEngine := *engineID
	if *mock && !explicit["engine"] {
		resolvedEngine = "mock"
	}

	cfg := allinone.Config{
		LockPath:        *lockPath,
		BundlePath:      *bundlePath,
		BundleVerifyKey: *bundleVerifyKey,
		Addr:            *addr,
		PolicyPath:      *policyPath,
		Engine:          resolvedEngine,
		DryRun:          *dryRun,
		Mock:            *mock,
	}

	sup, err := allinone.NewSupervisor(cfg)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}

	if cfg.DryRun {
		plan, err := sup.DryRunTopology()
		if err != nil {
			fmt.Fprintf(stderr, "fak up dry-run failed: %v\n", err)
			return &upExitError{Code: 1, Err: fmt.Errorf("dry-run failed: %w", err), Printed: true}
		}
		raw, err := json.MarshalIndent(plan, "", "  ")
		if err != nil {
			fmt.Fprintf(stderr, "fak up json marshal: %v\n", err)
			return &upExitError{Code: 1, Err: fmt.Errorf("json marshal: %w", err), Printed: true}
		}
		fmt.Fprintln(stdout, string(raw))
		return nil
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if err := sup.Start(ctx); err != nil {
		fmt.Fprintf(stderr, "fak up start failed: %v\n", err)
		return &upExitError{Code: 1, Err: fmt.Errorf("start failed: %w", err), Printed: true}
	}
	ver := appversion.Current()
	if id := guardShortBuildID(); id != "" {
		ver += " (" + id + ")"
	}
	isTTY := false
	if f, ok := stdout.(*os.File); ok {
		isTTY = guardFdIsTerminal(int(f.Fd()))
	}
	readyBadge := "[READY]"
	if isTTY && os.Getenv("NO_COLOR") == "" {
		readyBadge = tuiSGRGreenBold + "[READY]" + tuiSGRReset
	}
	supAddr := sup.Addr()
	if !strings.HasPrefix(supAddr, "http://") && !strings.HasPrefix(supAddr, "https://") {
		supAddr = "http://" + supAddr
	}
	fmt.Fprintf(stdout, "\n%s fak up %s running on %s\n", readyBadge, ver, supAddr)
	if sup.ServesChatCompletions() {
		fmt.Fprintf(stdout, "  • OpenAI-compatible endpoint: %s/v1/chat/completions\n", supAddr)
	}
	fmt.Fprintf(stdout, "  • Agent sessions endpoint:    %s/v1/fak/agent/sessions\n", supAddr)
	fmt.Fprintf(stdout, "  • Health check endpoint:      %s/healthz\n\n", supAddr)
	if f, ok := stdout.(*os.File); ok {
		_ = f.Sync()
	}

	<-ctx.Done()
	shutdownTimeout, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = sup.Shutdown(shutdownTimeout)
	return nil
}

func turnkeyPlanIsNonTierOverride(plan macfit.TurnkeyProfile) bool {
	if plan.Tier.Name == "" {
		return false
	}
	_, ok := macfit.LookupModelTier(plan.Tier.Name)
	return !ok
}

func configureUpTurnkey(memoryBytes uint64, opts macfit.TurnkeyOptions, modelOverride string) (macfit.TurnkeyProfile, error) {
	var unresolvedContext uint64
	if tier, ok := macfit.LookupModelTier(modelOverride); ok && modelOverride != "" {
		opts.Tier = &tier
		modelOverride = ""
	} else if modelOverride != "" {
		unresolvedContext = opts.ContextTokens
		opts.ContextTokens = 0
	}
	plan, err := macfit.ConfigureTurnkeyWithOptions(memoryBytes, opts)
	if err == nil && modelOverride != "" {
		plan.Tier.ModelID = modelOverride
		plan.Tier.Name = modelOverride
		plan.Tier.FixedContextTokens = 0
		plan.ArtifactGeometryPending = true
		plan.HeadroomBytes = 0
		plan.HeadroomRatio = 0
		if unresolvedContext != 0 {
			plan.ContextBudgetTokens = unresolvedContext
		}
	}
	return plan, err
}

type upFlagSet struct {
	mode            *string
	addr            *string
	mock            *bool
	headless        *bool
	dryRun          *bool
	asJSON          *bool
	memoryGiB       *float64
	modelOverride   *string
	contextOverride *uint64
	kvPrecision     *string
	engineID        *string
	gpuIdleExit     *time.Duration
	maxRSS          *string
	maxRSSSustain   *time.Duration
	maxRSSHeadroom  *float64
	maxRSSStrict    *bool
	codeWorkspace   *string
	task            *string
	agentMode       *bool
	codeTools       *bool
	sysTools        *bool
	maxTurns        *int
	outPath         *string
}

func registerUpFlags(fs *flag.FlagSet) upFlagSet {
	return upFlagSet{
		mode:            fs.String("mode", "", "explicit execution mode: turnkey, all-in-one, or serve (default: inferred, else turnkey)"),
		addr:            fs.String("addr", "127.0.0.1:8080", "address to bind HTTP server"),
		mock:            fs.Bool("mock", false, "enable mock completion responses for testing/offline"),
		headless:        fs.Bool("headless", false, "run server only without interactive REPL"),
		dryRun:          fs.Bool("dry-run", false, "profile hardware and print execution plan without running"),
		asJSON:          fs.Bool("json", false, "emit plan in JSON format"),
		memoryGiB:       fs.Float64("memory-gib", 0, "override detected system memory in GiB"),
		modelOverride:   fs.String("model", "", "override auto-selected model tier (e.g. 7B, 27B, 70B)"),
		contextOverride: fs.Uint64("context", 0, "override auto-selected context budget tokens"),
		kvPrecision:     fs.String("kv-precision", "", "KV cache storage tier: f32 (default, exact) or q8_0 (dense mixed: f32 pre-RoPE K + q8_0 K/V; ~2x more context). Also settable via FAK_UP_KV_PRECISION."),
		engineID:        fs.String("engine", "inkernel", "model engine ID (default inkernel; mock only with --mock)"),
		gpuIdleExit:     fs.Duration("gpu-idle-exit", defaultGPUIdleExit, "stop the resident server after this idle window (no in-flight request) so its GPU lease and model residency are released for a queued peer (e.g. modelbench, #13135); 0 keeps the historical process-lifetime holder"),
		maxRSS:          fs.String("max-rss", "", "stop the resident server when its own RSS stays above this ceiling for --max-rss-sustain, so an unbounded-growth process cannot drive the host into swap exhaustion (launchd KeepAlive then restarts a fresh process). Bytes, a size like 30GiB, or \"auto\" (measured idle footprint plus one session's KV plus --max-rss-headroom); 0 or unset disables the guard (historical unbounded holder). Env: FAK_UP_MAX_RSS (same grammar; the flag wins)"),
		maxRSSSustain:   fs.Duration("max-rss-sustain", defaultMemGuardSustain, "how long RSS must stay above --max-rss before the guard stops the server; absorbs the model-load high-water"),
		maxRSSHeadroom:  fs.Float64("max-rss-headroom", defaultMaxRSSHeadroomPct, "percent margin above idle footprint plus one session's KV, used by --max-rss auto and when raising a stale explicit ceiling. Env: FAK_UP_MAX_RSS_HEADROOM"),
		maxRSSStrict:    fs.Bool("max-rss-strict", false, "refuse to start (exit 78) when an explicit --max-rss is at or below the idle footprint plus one session's KV, instead of raising it to the derived ceiling. Env: FAK_UP_MAX_RSS_STRICT=1"),
		codeWorkspace:   fs.String("code-workspace", "", "workspace whose AGENTS.md seeds the startup agent KV-cache warm; empty defaults to FAK_UP_CODE_WORKSPACE then the current directory (turnkey parity with `fak serve --native-code-workspace`)"),
		task:            fs.String("task", "", "run a single mediated agent task in-process via InKernelPlanner without opening a network listener"),
		agentMode:       fs.Bool("agent", false, "open interactive in-process mediated agent mode without opening a network listener"),
		codeTools:       fs.Bool("code-tools", true, "enable mediated workspace coding tools in agent mode"),
		sysTools:        fs.Bool("sys-tools", true, "enable mediated system inspection tools in agent mode"),
		maxTurns:        fs.Int("max-turns", 12, "maximum agent turns per task in agent mode"),
		outPath:         fs.String("out", "agent-report.json", "output receipt JSON path for --task"),
	}
}

func runTurnkeyUp(in io.Reader, stdout, stderr io.Writer, argv []string) error {
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	fs.SetOutput(stderr)
	upFlags := registerUpFlags(fs)
	addr, mock, headless, dryRun, asJSON := upFlags.addr, upFlags.mock, upFlags.headless, upFlags.dryRun, upFlags.asJSON
	memoryGiB, modelOverride, contextOverride := upFlags.memoryGiB, upFlags.modelOverride, upFlags.contextOverride
	kvPrecision, engineID, gpuIdleExit := upFlags.kvPrecision, upFlags.engineID, upFlags.gpuIdleExit
	maxRSSSustain := upFlags.maxRSSSustain
	codeWorkspace := upFlags.codeWorkspace

	if err := fs.Parse(argv); err != nil {
		return &upExitError{Code: 2, Err: err, Printed: true}
	}

	explicit := explicitFlagNames(fs)
	if !explicit["headless"] {
		if f, ok := in.(*os.File); ok {
			*headless = !guardFdIsTerminal(int(f.Fd()))
		}
	}
	if explicit["engine"] && *engineID == "mock" {
		*mock = true
	}

	topo := resolveTurnkeyTopologyAndMemory(*memoryGiB)
	if topo.MemoryProbeErr != nil {
		err := fmt.Errorf("cannot determine memory capacity; use --memory-gib: %w", topo.MemoryProbeErr)
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}
	memoryBytes := topo.EffectiveBytes

	kvPrec, err := resolveUpKVPrecision(*kvPrecision)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}

	turnkeyOpts := macfit.TurnkeyOptions{KVPrecision: kvPrec, ContextTokens: *contextOverride}
	if *modelOverride == "" {
		if tier, ok := turnkeyMacDefaultTierFor(runtime.GOOS, runtime.GOARCH, memoryBytes); ok {
			turnkeyOpts.Tier = &tier
		}
	}
	plan, err := configureUpTurnkey(memoryBytes, turnkeyOpts, *modelOverride)
	if err != nil {
		err = fmt.Errorf("planning failed: %w", err)
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}

	maxRSSOpts, err := resolveUpMaxRSSOptions(upFlags, explicit, os.Getenv)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 2, Err: err, Printed: true}
	}
	if strings.TrimSpace(*codeWorkspace) == "" {
		*codeWorkspace = strings.TrimSpace(os.Getenv("FAK_UP_CODE_WORKSPACE"))
	}
	if strings.TrimSpace(*codeWorkspace) != "" {
		_ = os.Setenv("FAK_UP_CODE_WORKSPACE", *codeWorkspace)
	}

	if *dryRun {
		modelRef := plan.Tier.ModelID
		if modelRef == "" {
			modelRef = modelreg.DefaultAlias
		}
		ref := resolveTurnkeyModelRef(modelRef)
		explicit := turnkeyRefIsExplicit(modelRef) || turnkeyPlanIsNonTierOverride(plan)
		resolvedURI, _ := modelreg.Resolve(ref)
		if err := validateTurnkeyArtifact(plan.Tier, describeTurnkeyArtifact(resolvedURI, explicit)); err != nil {
			fmt.Fprintf(stderr, "fak up: %v\n", err)
			return &upExitError{Code: 1, Err: err, Printed: true}
		}

		if *asJSON {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			_ = enc.Encode(plan)
			return nil
		}
		fmt.Fprintln(stdout, "fak up — Turnkey Execution Plan")
		fmt.Fprintf(stdout, "System Memory  : %.1f GiB\n", float64(plan.MemoryBytes)/float64(macfit.GiB))
		fmt.Fprintf(stdout, "Model Tier     : %s (%s, quant: %s)\n", plan.Tier.Name, plan.Tier.ModelID, plan.Tier.QuantTier)
		if resolvedURI != "" {
			fmt.Fprintf(stdout, "Resolved URI   : %s\n", resolvedURI)
		}
		kvPrecLabel := string(plan.KVPrecision)
		if kvPrecLabel == "" {
			kvPrecLabel = string(fakmodel.KVPrecisionFP16)
		}
		if plan.ArtifactGeometryPending {
			fmt.Fprintf(stdout, "Context Budget : %d tokens (KV: %s)\n", plan.ContextBudgetTokens, kvPrecLabel)
			fmt.Fprintln(stdout, "Headroom       : unavailable before native artifact admission")
		} else {
			fmt.Fprintf(stdout, "Weights Size   : %.2f GiB\n", float64(plan.Tier.WeightBytes)/float64(macfit.GiB))
			fmt.Fprintf(stdout, "Context Budget : %d tokens (KV: %s, %.2f GiB)\n", plan.ContextBudgetTokens, kvPrecLabel, float64(plan.ContextBudgetTokens*plan.KVBytesPerToken)/float64(macfit.GiB))
			fmt.Fprintf(stdout, "Headroom       : %.1f%% (20%% memory reserve)\n", plan.HeadroomRatio*100)
		}
		if topo.DeviceCount > 0 {
			fmt.Fprintf(stdout, "GPU Topology   : %s (%d device(s), %.1f GiB total VRAM, %.1f GiB free)\n",
				topo.Mode, topo.DeviceCount, float64(topo.TotalVRAMBytes)/float64(macfit.GiB), float64(topo.FreeVRAMBytes)/float64(macfit.GiB))
		}
		printTurnkeyAccelerationSummary(stdout, buildTurnkeyAccelerationReport(topo, plan, kvPrec, *mock, nil))
		return nil
	}

	if strings.TrimSpace(*upFlags.task) != "" || *upFlags.agentMode {
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		defer stop()
		applyFloorWithProfile("", "")
		return runTurnkeyInProcessAgent(ctx, in, stdout, stderr, plan, topo, upFlags)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	applyFloorWithProfile("", "")
	server, err := startTurnkeyServerWithTopology(ctx, plan, topo, *addr, *mock)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		return &upExitError{Code: 1, Err: err, Printed: true}
	}
	plan = server.Plan()
	defer func() {
		shutdownTimeout, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = server.Shutdown(shutdownTimeout)
	}()

	ver := appversion.Current()
	if id := guardShortBuildID(); id != "" {
		ver += " (" + id + ")"
	}
	maxRSSRes, err := server.resolveMaxRSS(maxRSSOpts)
	if err != nil {
		fmt.Fprintf(stderr, "fak up: %v\n", err)
		shutdownTimeout, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		_ = server.Shutdown(shutdownTimeout)
		cancel()
		return &upExitError{Code: upExitStructural, Err: err, Printed: true}
	}
	logMaxRSSResolution(stderr, maxRSSRes, maxRSSOpts.headroomPct)
	maxRSSCeiling := maxRSSRes.Ceiling
	server.armGPUIdleExit(*gpuIdleExit)
	server.armMemGuard(maxRSSCeiling, *maxRSSSustain)
	server.armHostMemoryBudget(maxRSSCeiling)
	printTurnkeyReady(stdout, ver, server.Addr(), plan)
	printTurnkeyBackendStamp(stdout, server.metalDecision, metalResidencyStampFrom(server.liveResidencyReport()))
	if server.native != nil && server.metalDecision == (serveMetalDecision{}) {
		printTurnkeyComputeBackendStamp(stdout, server.native.Startup.BackendName)
	}
	printTurnkeyAccelerationSummary(stdout, server.accelerationReport())
	if *gpuIdleExit > 0 {
		fmt.Fprintf(stdout, "  • GPU idle-exit:             stops after %s idle so a queued GPU peer can run (#13135)\n", *gpuIdleExit)
	}

	if *headless || in == nil {
		select {
		case <-ctx.Done():
		case <-server.done:
		}
		return memGuardExitError(server)
	}

	_ = runTurnkeyREPL(ctx, in, stdout, "http://"+server.Addr(), plan)
	return memGuardExitError(server)
}

func memGuardExitError(server *turnkeyServer) error {
	if server.memGuardFired() {
		return &upExitError{Code: upExitTransient, Err: errors.New("memory guard stopped server"), Printed: true}
	}
	return nil
}

func printTurnkeyReady(w io.Writer, ver, addr string, plan macfit.TurnkeyProfile) {
	isTTY := false
	if f, ok := w.(*os.File); ok {
		isTTY = guardFdIsTerminal(int(f.Fd()))
	}
	readyBadge := "[READY]"
	if isTTY && os.Getenv("NO_COLOR") == "" {
		readyBadge = tuiSGRGreenBold + "[READY]" + tuiSGRReset
	}
	fmt.Fprintf(w, "\n%s fak up %s running on http://%s\n", readyBadge, ver, addr)
	kvPrecLabel := string(plan.KVPrecision)
	if kvPrecLabel == "" {
		kvPrecLabel = string(fakmodel.KVPrecisionFP16)
	}
	headroom := fmt.Sprintf("%.1f%%", plan.HeadroomRatio*100)
	if plan.ArtifactGeometryPending {
		headroom = "unavailable for the requested artifact"
	}
	fmt.Fprintf(w, "  • Model:                      %s (%s, quant: %s) | Context: %d tokens | KV precision: %s | Headroom: %s\n",
		plan.Tier.Name, plan.Tier.ModelID, plan.Tier.QuantTier, plan.ContextBudgetTokens, kvPrecLabel, headroom)
	fmt.Fprintf(w, "  • OpenAI-compatible endpoint: http://%s/v1/chat/completions\n", addr)
	fmt.Fprintf(w, "  • Health check endpoint:      http://%s/healthz\n\n", addr)
	if f, ok := w.(*os.File); ok {
		_ = f.Sync()
	}
}

func turnkeyREPLClient() *http.Client {
	return &http.Client{}
}

func runTurnkeyREPL(ctx context.Context, in io.Reader, out io.Writer, baseURL string, profile macfit.TurnkeyProfile) error {
	fmt.Fprintf(out, "\nInteractive chat on %s — Type prompt, press Enter. /quit or Ctrl-D to exit.\n", profile.Tier.ModelID)
	sc := bufio.NewScanner(in)
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)
	client := turnkeyREPLClient()
	turn := 0

	promptUser := func() { fmt.Fprint(out, "you> ") }
	promptUser()
	for sc.Scan() {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		rawInput := sc.Text()
		trimmedInput := strings.TrimSpace(rawInput)
		if trimmedInput == "" {
			promptUser()
			continue
		}
		if trimmedInput == "/exit" || trimmedInput == "/quit" {
			break
		}

		turn++
		t0 := time.Now()

		reqPayload := map[string]any{
			"model": profile.Tier.ModelID,
			"messages": []map[string]string{
				{"role": "user", "content": trimmedInput},
			},
			"stream": false,
		}
		reqBody, _ := json.Marshal(reqPayload)

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/v1/chat/completions", bytes.NewReader(reqBody))
		if err != nil {
			fmt.Fprintf(out, "fak> request error: %v\n", err)
			promptUser()
			continue
		}
		req.Header.Set("Content-Type", "application/json")

		resp, err := client.Do(req)
		if err != nil {
			fmt.Fprintf(out, "fak> connection error: %v\n", err)
			promptUser()
			continue
		}

		var compResp chatCompletionResponse
		err = json.NewDecoder(resp.Body).Decode(&compResp)
		_ = resp.Body.Close()

		if err != nil || len(compResp.Choices) == 0 {
			fmt.Fprintf(out, "fak> response parse error: %v\n", err)
			promptUser()
			continue
		}

		elapsed := time.Since(t0)
		answer := compResp.Choices[0].Message.Content
		compTokens := compResp.Usage.CompletionTokens
		if compTokens == 0 {
			compTokens = len(strings.Fields(answer))
		}
		secs := elapsed.Seconds()
		if secs <= 0 {
			secs = 0.001
		}
		toksPerSec := float64(compTokens) / secs

		fmt.Fprintf(out, "fak> %s\n", strings.TrimSpace(answer))
		fmt.Fprintf(out, "     [telemetry: %.1f tok/s | %d tokens | %s | context: %d/%d]\n",
			toksPerSec, compTokens, elapsed.Round(time.Millisecond), compResp.Usage.TotalTokens, profile.ContextBudgetTokens)
		promptUser()
	}
	return nil
}
