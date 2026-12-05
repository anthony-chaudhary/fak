package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	isandbox "github.com/anthony-chaudhary/fak/internal/sandbox"
	"github.com/anthony-chaudhary/fak/pkg/sandbox"
)

type sandboxStringSliceFlag []string

func (s *sandboxStringSliceFlag) String() string {
	return strings.Join(*s, ",")
}

func (s *sandboxStringSliceFlag) Set(val string) error {
	trimmed := strings.TrimSpace(val)
	if trimmed == "" {
		return fmt.Errorf("value must not be empty")
	}
	*s = append(*s, trimmed)
	return nil
}

func cmdSandbox(args []string) {
	if code := runSandbox(os.Stdout, os.Stderr, args); code != 0 {
		os.Exit(code)
	}
}

func writeSandboxUsage(w io.Writer) {
	fmt.Fprintln(w, "Usage: fak sandbox <probe|run|status> [flags]")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "Subcommands:")
	fmt.Fprintln(w, "  probe   [--json]                          probe host sandbox capabilities and recommended tier")
	fmt.Fprintln(w, "  status  [--json]                          show registered providers, availability, and FAK_SANDBOX_TIER")
	fmt.Fprintln(w, "  run     [flags] -- <cmd> [args...]        execute a command inside a sandboxed workspace")
}

func runSandbox(stdout, stderr io.Writer, args []string) int {
	if len(args) == 0 {
		writeSandboxUsage(stderr)
		return 2
	}
	switch args[0] {
	case "-h", "--help", "help":
		writeSandboxUsage(stdout)
		return 0
	case "probe":
		return runSandboxProbe(stdout, stderr, args[1:])
	case "status":
		return runSandboxStatus(stdout, stderr, args[1:])
	case "run":
		return runSandboxRun(stdout, stderr, args[1:])
	default:
		fmt.Fprintf(stderr, "fak sandbox: unknown subcommand %q\n", args[0])
		writeSandboxUsage(stderr)
		return 2
	}
}

func runSandboxProbe(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("sandbox probe", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	sandbox.RegisterBuiltins()
	report := sandbox.Probe()
	if *asJSON {
		return writeSandboxJSON(stdout, stderr, report)
	}

	fmt.Fprintf(stdout, "platform:         %s/%s\n", report.GOOS, report.GOARCH)
	fmt.Fprintf(stdout, "recommended_tier: %s\n", emptyOr(string(report.RecommendedTier), "none"))
	fmt.Fprintf(stdout, "runsc:            %s\n", formatProbeFlag(report.Runsc.Available, report.Runsc.Path, report.Runsc.Version, report.Runsc.Reason))
	fmt.Fprintf(stdout, "userns:           %s\n", formatProbeFlag(report.UserNS.Available, "", "", report.UserNS.Reason))
	fmt.Fprintf(stdout, "landlock:         %s\n", formatProbeFlag(report.Landlock.Available, "", "", report.Landlock.Reason))
	fmt.Fprintf(stdout, "kvm:              %s\n", formatProbeFlag(report.KVM.Available, report.KVM.Device, "", report.KVM.Reason))
	fmt.Fprintf(stdout, "bwrap:            %s\n", formatProbeFlag(report.Bwrap.Available, report.Bwrap.Path, "", report.Bwrap.Reason))
	fmt.Fprintf(stdout, "l1:               %s\n", formatProbeFlag(report.L1.Available, report.L1.Backend, "", report.L1.Reason))
	fmt.Fprintf(stdout, "wazero:           %s\n", formatProbeFlag(report.Wazero.Available, "", "", report.Wazero.Reason))
	return 0
}

type sandboxStatusPayload struct {
	GOOS            string                   `json:"goos"`
	GOARCH          string                   `json:"goarch"`
	FakSandboxTier  string                   `json:"fak_sandbox_tier"`
	RecommendedTier sandbox.Tier             `json:"recommended_tier,omitempty"`
	Providers       []sandbox.ProviderStatus `json:"providers"`
}

func runSandboxStatus(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("sandbox status", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	sandbox.RegisterBuiltins()
	report := sandbox.Probe()
	envTier := strings.TrimSpace(os.Getenv("FAK_SANDBOX_TIER"))
	payload := sandboxStatusPayload{
		GOOS:            report.GOOS,
		GOARCH:          report.GOARCH,
		FakSandboxTier:  envTier,
		RecommendedTier: report.RecommendedTier,
		Providers:       report.Providers,
	}
	if *asJSON {
		return writeSandboxJSON(stdout, stderr, payload)
	}

	fmt.Fprintf(stdout, "FAK_SANDBOX_TIER: %s\n", emptyOr(envTier, "(unset; auto)"))
	fmt.Fprintf(stdout, "recommended_tier: %s\n", emptyOr(string(report.RecommendedTier), "none"))
	fmt.Fprintln(stdout, "providers:")
	for _, p := range report.Providers {
		state := "unavailable"
		if p.Available {
			state = "available"
		}
		fmt.Fprintf(stdout, "  %-16s tier=%-14s status=%s\n", p.Name, p.Tier, state)
	}
	return 0
}

type sandboxRunJSON struct {
	OK         bool         `json:"ok"`
	Tier       sandbox.Tier `json:"tier,omitempty"`
	ExitCode   int          `json:"exit_code"`
	Stdout     string       `json:"stdout,omitempty"`
	Stderr     string       `json:"stderr,omitempty"`
	DurationMS int64        `json:"duration_ms,omitempty"`
	Token      string       `json:"token,omitempty"`
	Error      string       `json:"error,omitempty"`
}

func runSandboxRun(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("sandbox run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	defaultTier := strings.TrimSpace(os.Getenv("FAK_SANDBOX_TIER"))
	if defaultTier == "" {
		defaultTier = "auto"
	}
	tierFlag := fs.String("tier", defaultTier, "isolation tier: auto|l0|l1|l2|wasi|runsc")
	workspaceFlag := fs.String("workspace", "", "workspace directory (defaults to cwd)")
	egressFlag := fs.String("egress", string(sandbox.EgressBlocked), "egress policy: blocked|loopback|allowlist|router-only")
	routerEndpoint := fs.String("router-endpoint", "", "router endpoint for router-only egress")
	outboxDir := fs.String("outbox", "", "outbox directory for git bundle emission")
	memoryMB := fs.Int("memory-mb", 512, "memory limit in MiB")
	timeoutFlag := fs.Duration("timeout", 30*time.Second, "execution timeout duration")
	asJSON := fs.Bool("json", false, "output JSON")

	var allowHosts sandboxStringSliceFlag
	var roMounts sandboxStringSliceFlag
	fs.Var(&allowHosts, "allow-host", "allowed outbound host (repeatable)")
	fs.Var(&roMounts, "ro", "read-only bind mount src:dst (repeatable)")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	cmdArgs := fs.Args()
	if len(cmdArgs) == 0 {
		return emitSandboxRunError(stdout, stderr, *asJSON, 2, fmt.Errorf("missing command; usage: fak sandbox run [flags] -- <cmd> [args...]"))
	}

	egress, err := parseSandboxEgress(*egressFlag)
	if err != nil {
		return emitSandboxRunError(stdout, stderr, *asJSON, 2, err)
	}

	mounts, err := parseSandboxROMounts(roMounts)
	if err != nil {
		return emitSandboxRunError(stdout, stderr, *asJSON, 2, err)
	}

	wsDir := strings.TrimSpace(*workspaceFlag)
	if wsDir == "" {
		cwd, cwdErr := os.Getwd()
		if cwdErr != nil {
			return emitSandboxRunError(stdout, stderr, *asJSON, 1, cwdErr)
		}
		wsDir = cwd
	}

	if *memoryMB < 0 {
		return emitSandboxRunError(stdout, stderr, *asJSON, 2, fmt.Errorf("--memory-mb must be non-negative"))
	}
	if *timeoutFlag < 0 {
		return emitSandboxRunError(stdout, stderr, *asJSON, 2, fmt.Errorf("--timeout must be non-negative"))
	}

	sandbox.RegisterBuiltins()
	tier, enabled, err := sandbox.ResolveTierStrict(*tierFlag)
	if err != nil {
		return emitSandboxRunError(stdout, stderr, *asJSON, 1, err)
	}
	if !enabled {
		return emitSandboxRunError(stdout, stderr, *asJSON, 1, isandbox.NewSandboxError(isandbox.ErrSandboxUnavailable, "sandbox execution disabled (tier=off)"))
	}

	spec := sandbox.Spec{
		Tier:             tier,
		WorkspaceDir:     wsDir,
		Mounts:           mounts,
		Network:          egress,
		RouterEndpoint:   strings.TrimSpace(*routerEndpoint),
		AllowHosts:       []string(allowHosts),
		OutboxDir:        strings.TrimSpace(*outboxDir),
		MemoryLimitBytes: int64(*memoryMB) * 1024 * 1024,
		TimeoutMS:        timeoutFlag.Milliseconds(),
	}

	ctx := context.Background()
	var cancel context.CancelFunc
	if *timeoutFlag > 0 {
		ctx, cancel = context.WithTimeout(ctx, *timeoutFlag)
		defer cancel()
	}

	inst, err := sandbox.NewWorkspace(ctx, spec)
	if err != nil {
		return emitSandboxRunError(stdout, stderr, *asJSON, 1, err)
	}
	defer inst.Close()

	res, err := inst.Run(ctx, cmdArgs, nil)
	if *asJSON {
		out := sandboxRunJSON{
			OK:         err == nil && res.ExitCode == 0,
			Tier:       tier,
			ExitCode:   res.ExitCode,
			Stdout:     string(res.Stdout),
			Stderr:     string(res.Stderr),
			DurationMS: res.DurationMS,
		}
		if err != nil {
			out.Error = err.Error()
			out.Token = sandboxErrorToken(err)
			if out.ExitCode == 0 {
				out.ExitCode = 1
			}
		}
		if code := writeSandboxJSON(stdout, stderr, out); code != 0 {
			return code
		}
		return out.ExitCode
	}

	if len(res.Stdout) > 0 {
		_, _ = stdout.Write(res.Stdout)
	}
	if len(res.Stderr) > 0 {
		_, _ = stderr.Write(res.Stderr)
	}
	if err != nil && res.ExitCode == 0 {
		fmt.Fprintln(stderr, err.Error())
		return 1
	}
	return res.ExitCode
}

func parseSandboxEgress(raw string) (sandbox.EgressPolicy, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", string(sandbox.EgressBlocked):
		return sandbox.EgressBlocked, nil
	case string(sandbox.EgressLoopback):
		return sandbox.EgressLoopback, nil
	case string(sandbox.EgressAllowlist):
		return sandbox.EgressAllowlist, nil
	case string(sandbox.EgressRouterOnly):
		return sandbox.EgressRouterOnly, nil
	default:
		return "", fmt.Errorf("invalid --egress policy %q (want blocked|loopback|allowlist|router-only)", raw)
	}
}

func parseSandboxROMounts(specs []string) ([]sandbox.Mount, error) {
	if len(specs) == 0 {
		return nil, nil
	}
	mounts := make([]sandbox.Mount, 0, len(specs))
	for _, spec := range specs {
		src, dst, ok := splitMountSpec(spec)
		if !ok {
			return nil, fmt.Errorf("invalid --ro mount %q (want src:dst)", spec)
		}
		mounts = append(mounts, sandbox.Mount{
			Source:      src,
			Destination: dst,
			ReadOnly:    true,
		})
	}
	return mounts, nil
}

func splitMountSpec(spec string) (string, string, bool) {
	start := 0
	if len(spec) >= 2 && ((spec[0] >= 'A' && spec[0] <= 'Z') || (spec[0] >= 'a' && spec[0] <= 'z')) && spec[1] == ':' {
		start = 2
	}
	idx := strings.IndexByte(spec[start:], ':')
	if idx < 0 {
		return "", "", false
	}
	sep := start + idx
	src := strings.TrimSpace(spec[:sep])
	dst := strings.TrimSpace(spec[sep+1:])
	if src == "" || dst == "" {
		return "", "", false
	}
	return src, dst, true
}

func emitSandboxRunError(stdout, stderr io.Writer, asJSON bool, code int, err error) int {
	if asJSON {
		payload := sandboxRunJSON{
			OK:       false,
			ExitCode: code,
			Token:    sandboxErrorToken(err),
			Error:    err.Error(),
		}
		_ = writeSandboxJSON(stdout, stderr, payload)
		return code
	}
	fmt.Fprintln(stderr, err.Error())
	return code
}

func sandboxErrorToken(err error) string {
	var se *isandbox.SandboxError
	if errors.As(err, &se) {
		return se.Token
	}
	return ""
}

func writeSandboxJSON(stdout, stderr io.Writer, v any) int {
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		fmt.Fprintf(stderr, "fak sandbox: encode json: %v\n", err)
		return 1
	}
	return 0
}

func formatProbeFlag(available bool, detail1, detail2, reason string) string {
	if available {
		parts := []string{"available"}
		if detail1 != "" {
			parts = append(parts, detail1)
		}
		if detail2 != "" {
			parts = append(parts, detail2)
		}
		return strings.Join(parts, " ")
	}
	if reason != "" {
		return "unavailable (" + reason + ")"
	}
	return "unavailable"
}

func emptyOr(val, fallback string) string {
	if strings.TrimSpace(val) == "" {
		return fallback
	}
	return val
}
