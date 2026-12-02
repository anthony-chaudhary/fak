package main

import (
	"fmt"
	"io"
	"os"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

func cmdGuard(argv []string) {
	cmdManageCommand("guard", argv)
}

// cmdManageCommand runs one guard/manage launch as an ordered sequence of stages over a
// launchRun. Stage bodies live in launch_run.go. The defers are registered here in the
// same LIFO order the single-function body used.
func cmdManageCommand(commandName string, argv []string) {
	guardUsageStart = time.Now()
	guardUsageOnce = new(sync.Once)
	if routeGuardOperatorSubcommand(commandName, argv) {
		return
	}
	r := &launchRun{commandName: commandName, t0: time.Now()}
	r.parseArgs(argv)
	r.validateInputs()
	r.resolveLaunch()
	r.resolveBudgets()
	// --split-dry-run is a pure PREVIEW: render the resolved 80/20 split plan and exit BEFORE
	// any gateway bind, pane spawn, or agent launch. The live gateway URL is not known yet (the
	// OS picks the port at bind time), so the preview shows a placeholder loopback URL — the
	// resolved multiplexer, geometry, and `fak info` argv shape are what the operator is
	// previewing, and those do not depend on the port.
	if *r.gf.splitDryRun {
		out, code := renderGuardInfoPaneDryRun(os.Getenv, *r.gf.splitWhere, "http://127.0.0.1:<gateway-port>", *r.gf.splitInterval)
		fmt.Fprint(os.Stdout, out)
		os.Exit(code)
	}
	r.applyProcessEnv()
	if r.dumpOrReplay() {
		return
	}
	r.prepareCommand()
	if closeLog := r.openLogSink(); closeLog != nil {
		defer closeLog()
	}
	r.loadFloor()
	r.enableAudit()
	r.resolveSources()
	r.resolveUpstream()
	r.admitPosture()
	if cleanup := r.registerSession(); cleanup != nil {
		defer cleanup()
	}
	r.applyBudgetEnvelope()
	if release := r.loadInKernel(); release != nil {
		defer release()
	}
	r.bindListener()
	r.bootPhases()
	r.bindGateway()
	r.startSignals()
	defer r.cancel()
	stopFleetBus := r.startFleet()
	defer stopFleetBus()
	r.serveAndReady()
	r.attachSession()
	r.startDurabilityAndSplit()
	if closeIPC := r.wireChildHooks(); closeIPC != nil {
		defer closeIPC()
	}
	r.childInstallers()
	if r.cleanupPi != nil {
		defer r.cleanupPi()
	}
	r.mcpAndEnvTail()
	if r.cleanupMCP != nil {
		defer r.cleanupMCP()
	}
	r.showStartup()
	defer r.startupProgress.Stop()
	if r.nativeHooks() {
		return
	}
	defer r.restoreNativeHooks()
	r.dispatch()
}

// configureGuardSpeculativeMTP resolves the --speculative selector for `fak guard --gguf`,
// wires model.SetRetainMTP before the weight load, and emits an honest warning when a
// resident non-Metal backend lacks Qwen35SequencePrefixReplayPath.
func configureGuardSpeculativeMTP(flagValue string, metal bool, be compute.Backend, ggufPath string, getenv func(string) string, warnOut io.Writer) (string, bool, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	resolved, err := resolveSpeculativeMode(flagValue, getenv)
	if err != nil {
		return "", false, err
	}
	backendName := ""
	if be != nil {
		backendName = be.Name()
	}
	retain := serveRetainMTPForModel(resolved, metal, backendName, serveMTPPeekModelType(ggufPath), serveMTPEnvForced(getenv))
	fakmodel.SetRetainMTP(retain)
	if ok, reason := serveMTPBackendReplayStatus(resolved, metal, be); !ok && warnOut != nil {
		fmt.Fprintf(warnOut, "fak guard: WARNING: %s\n", reason)
	}
	return resolved, retain, nil
}
