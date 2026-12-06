// cron_opencode.go retains terminal outcomes, session joins, and execution receipts
// for scheduled OpenCode launches (#11953). It wraps OpenCode child execution with
// optional (job, slot) CAS deduplication, bounded timeout execution, process tree
// termination, session ID extraction from stdout/stderr streams, and ledger-witnessed
// run receipts.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/anthony-chaudhary/fak/internal/gatewayusageledger"
	"github.com/anthony-chaudhary/fak/internal/jsonlledger"
)

const (
	cronOpenCodeRunSchema  = "fak-opencode-run/1"
	cronOpenCodeMaxTimeout = 2 * time.Hour

	// cronOpenCodeDefaultCrashRetries is the number of extra child attempts
	// granted after a Bun SIGSEGV terminal outcome, so the default is 2 total
	// attempts (1 initial + 1 retry).
	cronOpenCodeDefaultCrashRetries = 1

	// cronOpenCodeVersionProbeTimeout bounds the best-effort version probe so
	// runtime-version capture can never stall the hot path (#1316).
	cronOpenCodeVersionProbeTimeout = 5 * time.Second
)

func cronOpenCodeEffectiveTimeout(requested time.Duration) time.Duration {
	if requested <= 0 {
		return 45 * time.Minute
	}
	if requested > cronOpenCodeMaxTimeout {
		return cronOpenCodeMaxTimeout
	}
	return requested
}

func cronOpenCodeEffectiveHardTimeout(requested time.Duration) time.Duration {
	if requested <= 0 || requested > cronOpenCodeMaxTimeout {
		return cronOpenCodeMaxTimeout
	}
	return requested
}

// OpenCodeRunReceipt records the terminal outcome, duration, and session join of an
// OpenCode execution. WitnessRef is explicitly serialized as null when absent.
type OpenCodeRunReceipt struct {
	Schema     string  `json:"schema"` // "fak-opencode-run/1"
	RunID      string  `json:"run_id"`
	SessionID  string  `json:"session_id"`
	ExitCode   int     `json:"exit_code"`
	Outcome    string  `json:"outcome"` // "succeeded" | "failed" | "timeout"
	StartedAt  string  `json:"started_at"`
	EndedAt    string  `json:"ended_at"`
	DurationMS int64   `json:"duration_ms"`
	WitnessRef *string `json:"witness_ref"` // explicitly null (pointer without omitempty)

	// Job names the scheduled routine the run belongs to, so an outcome row is
	// attributable without a slot join against the fak-cron-fire/1 row. Additive
	// + omitempty: a run with no --job stays byte-identical.
	Job string `json:"job,omitempty"`

	StartError    string `json:"start_error,omitempty"`    // bounded tail of child output when the session never started
	StartupFailed bool   `json:"startup_failed,omitempty"` // true iff exit != 0 AND SessionID == ""

	// Bun-crash retry/version provenance (#1316). All additive + omitempty so the
	// fak-opencode-run/1 schema stays backward-compatible.
	Attempts        int    `json:"attempts,omitempty"`         // total child executions performed (>=1)
	CrashSignature  bool   `json:"crash_signature,omitempty"`  // child output ever carried the Bun SIGSEGV signature
	CrashRecovered  bool   `json:"crash_recovered,omitempty"`  // final outcome succeeded after a Bun crash
	OpenCodeVersion string `json:"opencode_version,omitempty"` // best-effort `opencode --version`
	BunVersion      string `json:"bun_version,omitempty"`      // best-effort Bun runtime version

	// Progress-aware timeout telemetry (#2372). TimeoutExtensions counts idle
	// deadline refreshes; ProgressEvents counts non-empty output writes.
	ProgressEvents    int64  `json:"progress_events,omitempty"`
	TimeoutExtensions int64  `json:"timeout_extensions,omitempty"`
	SoftTimeoutMS     int64  `json:"soft_timeout_ms,omitempty"`
	HardTimeoutMS     int64  `json:"hard_timeout_ms,omitempty"`
	StopReason        string `json:"stop_reason,omitempty"`

	// Session token/cost/model join (#1559). Additive + omitempty so a receipt with
	// no session join stays byte-identical to the fak-opencode-run/1 shape above.
	TokensTotal int64   `json:"tokens_total,omitempty"` // total billed tokens the joined session moved
	CostUSD     float64 `json:"cost_usd,omitempty"`     // observed billed USD (provider ledger); 0 = unmeasured
	ModelID     string  `json:"model_id,omitempty"`     // model that served the session
	ProviderID  string  `json:"provider_id,omitempty"`  // provider that served the session

	// Provider-failure classification (#1866). Additive + omitempty so a receipt
	// with no class stays byte-identical to the fak-opencode-run/1 shape above.
	// Present on every failed/timeout run as "transient" | "ongoing"; absent on a
	// succeeded run. "ongoing" is the conservative fallback for any failure the
	// runner cannot positively identify as a bounded provider blip.
	FailureClass string `json:"failure_class,omitempty"`

	// FailureTail is the bounded tail of child stderr (stdout fallback) on a
	// failed/timeout run whose session DID start. StartError covers only the
	// no-session case, so a run that created a session and then exited nonzero
	// (e.g. OpenCode v2 exit 1 after a completed session) otherwise left no
	// cause in the receipt. Additive + omitempty: succeeded runs stay
	// byte-identical.
	FailureTail string `json:"failure_tail,omitempty"`

	// RecoveredExitCode is the raw child exit code when a nonzero exit was
	// scored succeeded because the session demonstrably recovered: OpenCode v2
	// exits 1 when any step finished with an error (e.g. one mid-stream
	// provider.transport ECONNRESET that it retried), even though the session
	// went on to finish its final step with reason "stop". Additive +
	// omitempty: every other receipt stays byte-identical.
	RecoveredExitCode int `json:"recovered_exit_code,omitempty"`
}

// cronOpenCodeBunCrashSignature reports whether captured child output carries the
// Bun SIGSEGV crash fingerprint. This is the ONLY admission for a retry: a bare
// non-zero exit (real opencode error, bad flags, model error) must never retry.
func cronOpenCodeBunCrashSignature(output string) bool {
	if output == "" {
		return false
	}
	lower := strings.ToLower(output)
	return strings.Contains(lower, "segmentation fault") &&
		(strings.Contains(lower, "bun has crashed") || strings.Contains(lower, "bun.report"))
}

// Regexes for the TRANSIENT provider-failure signals (#1866). Each requires an
// explicit HTTP/status context token adjacent to the code: we bias HARD toward a
// false NEGATIVE (unrecognized evidence -> "ongoing", the conservative default)
// because a false POSITIVE would hide a real outage as a non-throttling blip.
var (
	// reCronFailureStatus matches an HTTP status code that is unambiguous ONLY in
	// a status context: "HTTP/1.1 503", "status 502", "status_code=429",
	// `"status":429` (JSON), "code: 500", "response 503". A bare "500" embedded in
	// arbitrary output (latency ms, token counts) does NOT match.
	reCronFailureStatus = regexp.MustCompile(`(?i)(?:\bhttp(?:/[0-9.]+)?\b|\bstatus(?:[_ -]?code)?\b|\bcode\b|\bresponse\b)["']?\s*[:=]?\s*["']?\s*(?:<[^>]*>\s*)?\b(500|502|503|504|429)\b`)
	// reCronFailureStatusPost matches "<code> <reason phrase>" forms such as
	// "503 Service Unavailable" / "429 Too Many Requests" / "502 Bad Gateway".
	reCronFailureStatusPost = regexp.MustCompile(`(?i)\b(500|502|503|504|429)\s+(?:internal server error|bad gateway|service unavailable|gateway time-?out|too many requests)\b`)
	// reCronFailureStatusPre matches "<reason phrase> <code>" forms such as
	// "Internal Server Error 500" / "Too Many Requests 429".
	reCronFailureStatusPre = regexp.MustCompile(`(?i)\b(?:internal server error|bad gateway|service unavailable|gateway time-?out|too many requests)\b[\s:]*\b(500|502|503|504|429)\b`)
	// reCronConnectionReset matches a transport-level reset ("connection reset by
	// peer"), an unambiguously transient transport failure.
	reCronConnectionReset = regexp.MustCompile(`(?i)\bconnection reset(?: by peer)?\b`)
)

// cronClassifyFailureClass maps a terminal run outcome plus its bounded child
// output to the provider-failure class the ops budget guard consumes (#1866).
// It returns:
//
//	""          when outcome is not a failure (only "failed"/"timeout" are classed)
//	"transient" for a bounded provider blip: HTTP 500/502/503/504, HTTP 429, or a
//	            connection reset
//	"ongoing"   for a paused/forbidden org (HTTP 405), exhausted credit, or ANY
//	            unclassifiable failure
//
// "transient" is the narrow, evidence-gated class; "ongoing" is the conservative
// fallback so a failed/timeout receipt is NEVER left without a class (an absent
// class counts as ONGOING downstream anyway, and explicit is the honest form).
func cronClassifyFailureClass(outcome, output string) string {
	switch strings.ToLower(strings.TrimSpace(outcome)) {
	case "failed", "timeout":
	default:
		return ""
	}
	if output != "" {
		// Paused/forbidden org (HTTP 405, e.g. a body saying the account is
		// paused) is an ONGOING, operator-actionable condition - never transient.
		if strings.Contains(strings.ToLower(output), "paused") {
			return "ongoing"
		}
		if reCronConnectionReset.MatchString(output) {
			return "transient"
		}
		if m := reCronFailureStatus.FindStringSubmatch(output); len(m) > 1 {
			return cronFailureStatusClass(m[1])
		}
		if m := reCronFailureStatusPost.FindStringSubmatch(output); len(m) > 1 {
			return cronFailureStatusClass(m[1])
		}
		if m := reCronFailureStatusPre.FindStringSubmatch(output); len(m) > 1 {
			return cronFailureStatusClass(m[1])
		}
	}
	return "ongoing"
}

// cronFailureStatusClass maps a matched HTTP status code to a failure class:
// 429 and the 5xx server-blip class are TRANSIENT; everything else is ONGOING.
func cronFailureStatusClass(code string) string {
	switch code {
	case "429", "500", "502", "503", "504":
		return "transient"
	}
	return "ongoing"
}

var reOpenCodeBunVersion = regexp.MustCompile(`(?i)\bbun\s+v([0-9][0-9A-Za-z_.-]*)`)

// cronExtractBunVersion best-effort extracts a Bun runtime version from child
// output (the crash banner already prints `Bun vX.Y.Z`). Cheap: no extra process.
func cronExtractBunVersion(output string) string {
	if m := reOpenCodeBunVersion.FindStringSubmatch(output); len(m) > 1 {
		return m[1]
	}
	return ""
}

// cronIsOpenCodeCommand reports whether cmdName names the opencode binary (by
// base name, ignoring extension and case). Used to keep the version probe off
// the hot path for arbitrary/stub commands (#1316).
func cronIsOpenCodeCommand(cmdName string) bool {
	base := strings.ToLower(filepath.Base(strings.TrimSpace(cmdName)))
	base = strings.TrimSuffix(base, filepath.Ext(base))
	return base == "opencode"
}

// cronProbeOpenCodeVersion best-effort captures `opencode --version`. It is
// bounded and failure-tolerant: a missing/odd binary or a timeout yields "" and
// NEVER fails the run (#1316).
func cronProbeOpenCodeVersion(cmdName string, workdir string, env []string) string {
	if cmdName == "" {
		return ""
	}
	ctx, cancel := context.WithTimeout(context.Background(), cronOpenCodeVersionProbeTimeout)
	defer cancel()
	c := exec.CommandContext(ctx, cmdName, "--version")
	configureDispatchHelperCommand(c)
	if workdir != "" {
		c.Dir = workdir
		c.Env = cronChildEnvForWorkdir(workdir, env)
	} else if len(env) > 0 {
		c.Env = append(os.Environ(), env...)
	}
	out, err := c.Output()
	if err != nil && len(out) == 0 {
		return ""
	}
	return cronBoundedOutputTail(string(out), 256)
}

// cronOpenCodeFailureTailBytes bounds FailureTail so a noisy child cannot bloat
// the ledger.
const cronOpenCodeFailureTailBytes = 1024

// cronBoundedOutputTail returns at most the last maxBytes of s collapsed to a
// single trimmed line, so child startup errors stay bounded in receipts. A cut
// landing mid-rune is trimmed to the nearest valid UTF-8 boundary.
func cronBoundedOutputTail(s string, maxBytes int) string {
	if maxBytes > 0 && len(s) > maxBytes {
		s = s[len(s)-maxBytes:]
		for len(s) > 0 && !utf8.RuneStart(s[0]) {
			s = s[1:]
		}
	}
	return strings.Join(strings.Fields(s), " ")
}

// cronOpenCodeProgressWriter turns non-empty child output into a coalesced
// activity signal while retaining the full event count for receipt telemetry.
type cronOpenCodeProgressWriter struct {
	writer   io.Writer
	progress chan<- struct{}
	events   *int64
}

func (w cronOpenCodeProgressWriter) Write(p []byte) (int, error) {
	n, err := w.writer.Write(p)
	if n > 0 {
		atomic.AddInt64(w.events, 1)
		select {
		case w.progress <- struct{}{}:
		default:
		}
	}
	return n, err
}

// ScheduledOpenCodeOptions carries the configuration for a scheduled OpenCode execution.
type ScheduledOpenCodeOptions struct {
	Job         string
	Ledger      string
	Interval    time.Duration
	Timeout     time.Duration // maximum silence between child stdout/stderr writes
	HardTimeout time.Duration // absolute ceiling for each child attempt
	At          string
	Slot        string
	RunID       string
	Until       string
	Workdir     string
	UnloadPlist string
	Command     []string
	Stdout      io.Writer
	Stderr      io.Writer
	ChildStdout io.Writer
	Passthrough bool
	EmitReceipt bool
	Env         []string

	// CrashRetries is the number of extra child attempts granted after a Bun
	// SIGSEGV terminal outcome (total attempts = CrashRetries + 1). 0 disables
	// retry. Negative values are treated as 0.
	CrashRetries int
}

// RunScheduledOpenCode executes an OpenCode command with bounded timeout and optional
// ledger CAS deduplication, returning an OpenCodeRunReceipt.
func RunScheduledOpenCode(opts ScheduledOpenCodeOptions) (OpenCodeRunReceipt, error) {
	runID := opts.RunID
	if strings.TrimSpace(runID) == "" {
		runID = fmt.Sprintf("opencode-run-%d", time.Now().UnixNano())
	}
	if len(opts.Command) == 0 {
		if opts.Stderr != nil {
			fmt.Fprintln(opts.Stderr, "fak cron opencode: command is required")
		}
		return OpenCodeRunReceipt{
			Schema: cronOpenCodeRunSchema, Job: opts.Job, RunID: runID, ExitCode: 2, Outcome: "failed",
		}, errors.New("fak cron opencode: command is required")
	}
	if receipt, expired, err := checkScheduledOpenCodeExpiry(opts, runID); expired || err != nil {
		return receipt, err
	}
	if receipt, release, deduped, err := acquireScheduledOpenCodeSlot(opts, runID); deduped || err != nil {
		if release != nil {
			_ = release()
		}
		return receipt, err
	} else if release != nil {
		defer func() { _ = release() }()
	}

	cmdName := opts.Command[0]
	cmdRest := opts.Command[1:]
	if !strings.ContainsRune(cmdName, filepath.Separator) && !strings.Contains(cmdName, "/") {
		if _, lookErr := exec.LookPath(cmdName); lookErr != nil {
			if opts.Stderr != nil {
				fmt.Fprintf(opts.Stderr, "fak cron opencode: command not found: %s\n", cmdName)
			}
			return OpenCodeRunReceipt{
				Schema: cronOpenCodeRunSchema, Job: opts.Job, RunID: runID, ExitCode: 2,
				Outcome: "failed", StartupFailed: true, StartError: "command not found: " + cmdName,
			}, fmt.Errorf("fak cron opencode: command not found: %s", cmdName)
		}
	}

	effectiveTimeout := cronOpenCodeEffectiveTimeout(opts.Timeout)
	effectiveHardTimeout := cronOpenCodeEffectiveHardTimeout(opts.HardTimeout)
	crashRetries := opts.CrashRetries
	if crashRetries < 0 {
		crashRetries = 0
	}
	maxAttempts := crashRetries + 1
	openCodeVersion := ""
	if cronIsOpenCodeCommand(cmdName) {
		openCodeVersion = cronProbeOpenCodeVersion(cmdName, opts.Workdir, opts.Env)
	}

	var (
		last              scheduledOpenCodeAttemptResult
		attempts          int
		crashSignature    bool
		bunVersion        string
		progressEvents    int64
		timeoutExtensions int64
	)
	for {
		attempts++
		last = runScheduledOpenCodeAttempt(opts, cmdName, cmdRest, effectiveTimeout, effectiveHardTimeout, &progressEvents, &timeoutExtensions, attempts, maxAttempts)
		if bv := cronExtractBunVersion(last.stderr + "\n" + last.stdout); bv != "" {
			bunVersion = bv
		}
		attemptCrash := cronOpenCodeBunCrashSignature(last.stderr) || cronOpenCodeBunCrashSignature(last.stdout)
		crashSignature = crashSignature || attemptCrash
		if !attemptCrash || attempts >= maxAttempts {
			break
		}
		if opts.Stderr != nil {
			fmt.Fprintf(opts.Stderr, "fak cron opencode: Bun crash detected on attempt %d/%d; retrying child execution\n", attempts, maxAttempts)
		}
	}
	return buildAndEmitOpenCodeReceipt(opts, runID, openCodeVersion, bunVersion, last, attempts, crashSignature, progressEvents, timeoutExtensions, effectiveTimeout, effectiveHardTimeout)
}

type scheduledOpenCodeAttemptResult struct {
	sessionID         string
	exitCode          int
	outcome           string
	runErr            error
	startTime         time.Time
	endedTime         time.Time
	stdout            string
	stderr            string
	stopReason        string
	recoveredExitCode int
}

func checkScheduledOpenCodeExpiry(opts ScheduledOpenCodeOptions, runID string) (OpenCodeRunReceipt, bool, error) {
	if strings.TrimSpace(opts.Until) == "" {
		return OpenCodeRunReceipt{}, false, nil
	}
	untilTime, err := time.Parse(time.RFC3339, strings.TrimSpace(opts.Until))
	if err != nil {
		if d, durErr := time.ParseDuration(strings.TrimSpace(opts.Until)); durErr == nil && d > 0 {
			untilTime = time.Now().Add(d)
		} else {
			if opts.Stderr != nil {
				fmt.Fprintf(opts.Stderr, "fak cron opencode: invalid --until %q (must be RFC3339 or duration)\n", opts.Until)
			}
			return OpenCodeRunReceipt{
				Schema: cronOpenCodeRunSchema, Job: opts.Job, RunID: runID, ExitCode: 2, Outcome: "failed",
			}, false, fmt.Errorf("fak cron opencode: invalid --until %q: %w", opts.Until, err)
		}
	}
	checkTime := time.Now()
	if strings.TrimSpace(opts.At) != "" {
		if t, err := time.Parse(time.RFC3339, strings.TrimSpace(opts.At)); err == nil {
			checkTime = t
		}
	}
	if !checkTime.After(untilTime) {
		return OpenCodeRunReceipt{}, false, nil
	}
	nowStr := checkTime.UTC().Format(time.RFC3339)
	receipt := OpenCodeRunReceipt{
		Schema: cronOpenCodeRunSchema, Job: opts.Job, RunID: runID, ExitCode: 0,
		Outcome: "expired", StartedAt: nowStr, EndedAt: nowStr,
	}
	if opts.Ledger != "" {
		_ = cronAppendJSONL(opts.Ledger, receipt)
	}
	if strings.TrimSpace(opts.UnloadPlist) != "" && runtime.GOOS == "darwin" {
		_ = exec.Command("launchctl", "unload", strings.TrimSpace(opts.UnloadPlist)).Run()
	}
	if opts.EmitReceipt && opts.Stdout != nil {
		enc := json.NewEncoder(opts.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(receipt)
	}
	return receipt, true, nil
}

func acquireScheduledOpenCodeSlot(opts ScheduledOpenCodeOptions, runID string) (OpenCodeRunReceipt, func() error, bool, error) {
	if opts.Ledger == "" || opts.Job == "" || opts.Interval <= 0 {
		return OpenCodeRunReceipt{}, nil, false, nil
	}
	fireAt, slotKey, ok := resolveCronTimeAndSlot(opts.Stderr, "fak cron opencode", opts.At, opts.Slot, opts.Interval)
	if !ok {
		return OpenCodeRunReceipt{
			Schema: cronOpenCodeRunSchema, Job: opts.Job, RunID: runID, ExitCode: 2, Outcome: "failed",
		}, nil, false, errors.New("resolve cron slot failed")
	}
	release, err := cronTickLock(opts.Ledger+".tick.lock", cronTickWait, cronTickTTL)
	if err != nil {
		if opts.Stderr != nil {
			fmt.Fprintf(opts.Stderr, "fak cron opencode: %v\n", err)
		}
		return OpenCodeRunReceipt{
			Schema: cronOpenCodeRunSchema, Job: opts.Job, RunID: runID, ExitCode: 2, Outcome: "failed",
		}, nil, false, err
	}
	fires, err := cronReadFires(opts.Ledger)
	if err != nil {
		if opts.Stderr != nil {
			fmt.Fprintf(opts.Stderr, "fak cron opencode: read ledger: %v\n", err)
		}
		return OpenCodeRunReceipt{
			Schema: cronOpenCodeRunSchema, Job: opts.Job, RunID: runID, ExitCode: 2, Outcome: "failed",
		}, release, false, err
	}
	for _, r := range fires {
		if r.Job == opts.Job && r.Slot == slotKey && r.Outcome == cronOutcomeFired {
			_ = cronAppendFire(opts.Ledger, cronFireRecord{
				Schema: cronFireSchema, Job: opts.Job, Slot: slotKey,
				Interval: int64(opts.Interval.Seconds()), Outcome: cronOutcomeDeduped,
				FiredAt: fireAt.Format(time.RFC3339),
			})
			nowStr := fireAt.UTC().Format(time.RFC3339)
			receipt := OpenCodeRunReceipt{
				Schema: cronOpenCodeRunSchema, Job: opts.Job, RunID: runID,
				ExitCode: cronExitDeduped, Outcome: "failed", StartedAt: nowStr, EndedAt: nowStr,
			}
			if opts.EmitReceipt && opts.Stdout != nil {
				enc := json.NewEncoder(opts.Stdout)
				enc.SetIndent("", "  ")
				_ = enc.Encode(receipt)
			}
			return receipt, release, true, nil
		}
	}
	fireRec := cronFireRecord{
		Schema: cronFireSchema, Job: opts.Job, Slot: slotKey,
		Interval: int64(opts.Interval.Seconds()), Outcome: cronOutcomeFired,
		FiredAt: fireAt.Format(time.RFC3339),
	}
	if err := cronAppendFire(opts.Ledger, fireRec); err != nil {
		if opts.Stderr != nil {
			fmt.Fprintf(opts.Stderr, "fak cron opencode: append fire: %v\n", err)
		}
		return OpenCodeRunReceipt{
			Schema: cronOpenCodeRunSchema, Job: opts.Job, RunID: runID, ExitCode: 2, Outcome: "failed",
		}, release, false, err
	}
	if release != nil {
		_ = release()
	}
	return OpenCodeRunReceipt{}, nil, false, nil
}

func runScheduledOpenCodeAttempt(opts ScheduledOpenCodeOptions, cmdName string, cmdRest []string, effectiveTimeout, effectiveHardTimeout time.Duration, progressEvents, timeoutExtensions *int64, attempts, maxAttempts int) scheduledOpenCodeAttemptResult {
	hardCtx, cancel := context.WithTimeout(context.Background(), effectiveHardTimeout)
	defer cancel()
	progress := make(chan struct{}, 1)
	c := exec.CommandContext(hardCtx, cmdName, cmdRest...)
	configureDispatchHelperCommand(c)
	if opts.Workdir != "" {
		c.Dir = opts.Workdir
		c.Env = cronChildEnvForWorkdir(opts.Workdir, opts.Env)
	} else if len(opts.Env) > 0 {
		c.Env = append(os.Environ(), opts.Env...)
	}

	var childStdoutBuf, childStderrBuf bytes.Buffer
	stdoutWriters := []io.Writer{cronOpenCodeProgressWriter{writer: &childStdoutBuf, progress: progress, events: progressEvents}}
	if opts.ChildStdout != nil {
		stdoutWriters = append(stdoutWriters, opts.ChildStdout)
	}
	if opts.Passthrough && opts.Stdout != nil {
		stdoutWriters = append(stdoutWriters, opts.Stdout)
	}
	c.Stdout = io.MultiWriter(stdoutWriters...)

	stderrWriters := []io.Writer{cronOpenCodeProgressWriter{writer: &childStderrBuf, progress: progress, events: progressEvents}}
	if opts.Stderr != nil {
		stderrWriters = append(stderrWriters, opts.Stderr)
	}
	c.Stderr = io.MultiWriter(stderrWriters...)
	c.WaitDelay = 5 * time.Second
	c.Cancel = func() error {
		if c.Process != nil && c.Process.Pid > 0 {
			cronRunKillTree(c.Process.Pid)
		}
		return nil
	}

	stopReason := "completed"
	startTime := time.Now()
	runErr := c.Start()
	if runErr == nil {
		stopReason, runErr = waitScheduledOpenCodeChild(c, hardCtx, cancel, progress, effectiveTimeout, timeoutExtensions)
	} else {
		stopReason = "start_error"
	}
	endedTime := time.Now()

	if opts.Stderr != nil {
		switch stopReason {
		case "progress_silence":
			fmt.Fprintf(opts.Stderr, "fak cron opencode: no child output for %s; stopping attempt %d/%d\n", effectiveTimeout, attempts, maxAttempts)
		case "hard_ceiling":
			fmt.Fprintf(opts.Stderr, "fak cron opencode: hard ceiling %s reached; stopping attempt %d/%d\n", effectiveHardTimeout, attempts, maxAttempts)
		}
	}

	lastStdout := childStdoutBuf.String()
	lastStderr := childStderrBuf.String()
	sessionID := extractOpenCodeSessionID(lastStdout)
	if sessionID == "" && lastStderr != "" {
		sessionID = extractOpenCodeSessionID(lastStderr)
	}

	outcome, exitCode, recoveredExitCode := classifyScheduledOpenCodeOutcome(runErr, stopReason, sessionID, lastStdout)
	return scheduledOpenCodeAttemptResult{
		sessionID: sessionID, exitCode: exitCode, outcome: outcome, runErr: runErr,
		startTime: startTime, endedTime: endedTime, stdout: lastStdout, stderr: lastStderr,
		stopReason: stopReason, recoveredExitCode: recoveredExitCode,
	}
}

func waitScheduledOpenCodeChild(c *exec.Cmd, hardCtx context.Context, cancel context.CancelFunc, progress <-chan struct{}, effectiveTimeout time.Duration, timeoutExtensions *int64) (string, error) {
	softTimer := time.NewTimer(effectiveTimeout)
	defer func() {
		if !softTimer.Stop() {
			select {
			case <-softTimer.C:
			default:
			}
		}
	}()
	waitDone := make(chan error, 1)
	go func() { waitDone <- c.Wait() }()
	stopReason := "completed"
	for {
		select {
		case runErr := <-waitDone:
			if errors.Is(hardCtx.Err(), context.DeadlineExceeded) {
				stopReason = "hard_ceiling"
			}
			return stopReason, runErr
		case <-progress:
			*timeoutExtensions++
			if !softTimer.Stop() {
				select {
				case <-softTimer.C:
				default:
				}
			}
			softTimer.Reset(effectiveTimeout)
		case <-softTimer.C:
			select {
			case <-progress:
				*timeoutExtensions++
				softTimer.Reset(effectiveTimeout)
				continue
			default:
			}
			cancel()
			return "progress_silence", <-waitDone
		case <-hardCtx.Done():
			return "hard_ceiling", <-waitDone
		}
	}
}

func classifyScheduledOpenCodeOutcome(runErr error, stopReason, sessionID, lastStdout string) (string, int, int) {
	if stopReason == "progress_silence" || stopReason == "hard_ceiling" {
		var exitErr *exec.ExitError
		if errors.As(runErr, &exitErr) {
			return "timeout", exitErr.ExitCode(), 0
		}
		return "timeout", 124, 0
	}
	if runErr != nil {
		exitCode := 1
		var exitErr *exec.ExitError
		if errors.As(runErr, &exitErr) {
			exitCode = exitErr.ExitCode()
		}
		if cronOpenCodeRecoveredExit(exitCode, sessionID, stopReason, lastStdout) {
			return "succeeded", 0, exitCode
		}
		return "failed", exitCode, 0
	}
	return "succeeded", 0, 0
}

func buildAndEmitOpenCodeReceipt(opts ScheduledOpenCodeOptions, runID, openCodeVersion, bunVersion string, last scheduledOpenCodeAttemptResult, attempts int, crashSignature bool, progressEvents, timeoutExtensions int64, effectiveTimeout, effectiveHardTimeout time.Duration) (OpenCodeRunReceipt, error) {
	receipt := OpenCodeRunReceipt{
		Schema: cronOpenCodeRunSchema, Job: opts.Job, RunID: runID, SessionID: last.sessionID,
		ExitCode: last.exitCode, Outcome: last.outcome,
		StartedAt: last.startTime.UTC().Format(time.RFC3339), EndedAt: last.endedTime.UTC().Format(time.RFC3339),
		DurationMS: last.endedTime.Sub(last.startTime).Milliseconds(), Attempts: attempts,
		CrashSignature: crashSignature, CrashRecovered: crashSignature && last.outcome == "succeeded",
		OpenCodeVersion: openCodeVersion, BunVersion: bunVersion,
		ProgressEvents: atomic.LoadInt64(&progressEvents), TimeoutExtensions: timeoutExtensions,
		SoftTimeoutMS: effectiveTimeout.Milliseconds(), HardTimeoutMS: effectiveHardTimeout.Milliseconds(),
		StopReason: last.stopReason, RecoveredExitCode: last.recoveredExitCode,
		FailureClass: cronClassifyFailureClass(last.outcome, last.stderr+"\n"+last.stdout),
	}
	if last.runErr != nil && last.sessionID == "" && last.outcome != "timeout" {
		tail := last.stderr
		if strings.TrimSpace(tail) == "" {
			tail = last.stdout
		}
		receipt.StartupFailed = true
		receipt.StartError = cronBoundedOutputTail(tail, 2048)
		if receipt.StartError == "" {
			receipt.StartError = last.runErr.Error()
		}
	}
	if last.outcome != "succeeded" && !receipt.StartupFailed {
		tail := last.stderr
		if strings.TrimSpace(tail) == "" {
			tail = last.stdout
		}
		receipt.FailureTail = cronBoundedOutputTail(tail, cronOpenCodeFailureTailBytes)
	}
	if opts.EmitReceipt && receipt.SessionID != "" {
		cronPopulateReceiptSessionJoin(&receipt)
	}
	if opts.Ledger != "" {
		if err := cronAppendJSONL(opts.Ledger, receipt); err != nil {
			if opts.Stderr != nil {
				fmt.Fprintf(opts.Stderr, "fak cron opencode: append receipt: %v\n", err)
			}
			return receipt, err
		}
	}
	if opts.EmitReceipt && opts.Stdout != nil {
		enc := json.NewEncoder(opts.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(receipt)
	}
	return receipt, nil
}

// runCronOpenCode implements `fak cron opencode`.
func runCronOpenCode(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("cron opencode", flag.ContinueOnError)
	fs.SetOutput(stderr)

	job := fs.String("job", "", "job/loop id")
	ledger := fs.String("ledger", "", "witness ledger path, JSONL")
	interval := fs.Duration("interval", 0, "firing cadence; tick is quantized to this slot")
	timeout := fs.Duration("timeout", 0, "maximum silence between child stdout/stderr writes")
	hardTimeout := fs.Duration("hard-timeout", 0, "absolute timeout for each child attempt (default and maximum 2h)")
	at := fs.String("at", "", "wall-clock tick time (RFC3339); default now — injectable for tests")
	slot := fs.String("slot", "", "override computed slot key directly")
	runID := fs.String("run-id", "", "explicit run ID")
	until := fs.String("until", "", "expiration deadline (RFC3339); executions after this time are marked expired")
	workdir := fs.String("workdir", "", "working directory for child command execution")
	unloadPlist := fs.String("unload-plist", "", "launchd plist to unload upon expiration (macOS)")
	passthrough := fs.Bool("passthrough", false, "pass child stdout through to stdout during execution")
	crashRetries := fs.Int("crash-retries", cronOpenCodeDefaultCrashRetries, "extra child attempts after a Bun SIGSEGV crash (N>=0; total attempts = N+1; 0 disables)")

	// Find the trailing "--" separator for command arguments
	dashIdx := -1
	for i, arg := range argv {
		if arg == "--" {
			dashIdx = i
			break
		}
	}

	var flagArgs []string
	var cmdArgs []string
	if dashIdx >= 0 {
		flagArgs = argv[:dashIdx]
		cmdArgs = argv[dashIdx+1:]
	} else {
		flagArgs = argv
	}

	if !parseFlags(fs, flagArgs) {
		return 2
	}

	// If no "--" was present, check if args remained in fs.Args()
	if dashIdx < 0 {
		cmdArgs = fs.Args()
	}

	if len(cmdArgs) == 0 {
		fmt.Fprintln(stderr, "fak cron opencode: command is required after --")
		return 2
	}

	opts := ScheduledOpenCodeOptions{
		Job:          *job,
		Ledger:       *ledger,
		Interval:     *interval,
		Timeout:      *timeout,
		HardTimeout:  *hardTimeout,
		At:           *at,
		Slot:         *slot,
		RunID:        *runID,
		Until:        *until,
		Workdir:      *workdir,
		UnloadPlist:  *unloadPlist,
		Passthrough:  *passthrough,
		EmitReceipt:  true,
		Command:      cmdArgs,
		Stdout:       stdout,
		Stderr:       stderr,
		CrashRetries: *crashRetries,
	}

	receipt, err := RunScheduledOpenCode(opts)
	if receipt.StartupFailed {
		fmt.Fprintf(stderr, "fak cron opencode: opencode failed to start (no session created): %s\n", receipt.StartError)
	}
	if err != nil && receipt.ExitCode == 0 {
		return 2
	}
	return receipt.ExitCode
}

var (
	reOpenCodeSesPrefix     = regexp.MustCompile(`\b(ses_[a-zA-Z0-9_-]+)\b`)
	reOpenCodeSessionKeyVal = regexp.MustCompile(`(?i)(?:session[ _-]?id|session)\s*[:=]\s*["']?([a-zA-Z0-9_.-]+)["']?`)
)

// extractOpenCodeSessionID extracts an OpenCode session identifier from stdout/stderr text.
func extractOpenCodeSessionID(output string) string {
	lines := strings.Split(output, "\n")
	for _, rawLine := range lines {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}

		// Detect JSON lines and inspect fields
		if start := strings.Index(line, "{"); start >= 0 {
			if end := strings.LastIndex(line, "}"); end > start {
				var m map[string]any
				if err := json.Unmarshal([]byte(line[start:end+1]), &m); err == nil {
					if id := extractSessionIDFromMap(m); id != "" {
						return id
					}
				}
			}
		}

		// Detect plain text logs
		if m := reOpenCodeSesPrefix.FindStringSubmatch(line); len(m) > 1 {
			return m[1]
		}
		if m := reOpenCodeSessionKeyVal.FindStringSubmatch(line); len(m) > 1 {
			val := strings.TrimSpace(m[1])
			if val != "" && !strings.EqualFold(val, "null") && !strings.EqualFold(val, "none") && !strings.EqualFold(val, "nil") {
				return val
			}
		}
	}

	// Fallback for multi-line JSON
	if strings.Contains(output, "{") {
		var m map[string]any
		if err := json.Unmarshal([]byte(output), &m); err == nil {
			if id := extractSessionIDFromMap(m); id != "" {
				return id
			}
		}
	}

	return ""
}

func extractSessionIDFromMap(m map[string]any) string {
	// 1. session_id, sessionId, sessionID
	for _, k := range []string{"session_id", "sessionId", "sessionID"} {
		if v, ok := m[k]; ok {
			if s, ok := v.(string); ok && strings.TrimSpace(s) != "" {
				return strings.TrimSpace(s)
			}
		}
	}

	// 2. session (string or object with id / session_id / sessionId)
	if v, ok := m["session"]; ok {
		if s, ok := v.(string); ok && strings.TrimSpace(s) != "" {
			return strings.TrimSpace(s)
		}
		if sm, ok := v.(map[string]any); ok {
			for _, subk := range []string{"id", "session_id", "sessionId", "sessionID"} {
				if subv, ok := sm[subk]; ok {
					if subs, ok := subv.(string); ok && strings.TrimSpace(subs) != "" {
						return strings.TrimSpace(subs)
					}
				}
			}
		}
	}

	// 3. id (if matching ses_)
	if v, ok := m["id"]; ok {
		if s, ok := v.(string); ok {
			s = strings.TrimSpace(s)
			if strings.HasPrefix(s, "ses_") {
				return s
			}
		}
	}

	// 4. Common wrapper containers
	for _, wrapper := range []string{"data", "payload", "result", "event"} {
		if wv, ok := m[wrapper]; ok {
			if wm, ok := wv.(map[string]any); ok {
				if id := extractSessionIDFromMap(wm); id != "" {
					return id
				}
			}
		}
	}

	return ""
}

// cronReadOpenCodeReceipts reads well-formed OpenCode receipts from the ledger.
func cronReadOpenCodeReceipts(path string) ([]OpenCodeRunReceipt, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	return jsonlledger.Parse(string(b), func(r OpenCodeRunReceipt) bool {
		return r.Schema == cronOpenCodeRunSchema && r.RunID != ""
	}), nil
}

// cronPopulateReceiptSessionJoin fills the additive session token/cost/model fields
// (#1559) on a receipt from the public session-join path already used by
// `fak dispatch sessions`: the gateway-usage ledger keyed by served session id. It is
// strictly BEST-EFFORT — any missing/unreadable ledger, unknown session, or unmeasured
// axis leaves the corresponding field at its zero value (omitted by omitempty) and can
// never fail the run. Cost/model/provider are not carried by the usage ledger, so those
// three stay zero until a priced per-session source lands (the join is additive).
func cronPopulateReceiptSessionJoin(receipt *OpenCodeRunReceipt) {
	if receipt == nil || strings.TrimSpace(receipt.SessionID) == "" {
		return
	}
	path := cronOpenCodeUsageLedgerPath()
	if path == "" {
		return
	}
	var best *gatewayusageledger.Counters
	var bestMs int64
	for _, r := range gatewayusageledger.ReadLedgerFile(path) {
		if strings.TrimSpace(r.SessionID) != receipt.SessionID {
			continue
		}
		if best == nil || r.UnixMillis > bestMs {
			c := r.Counters
			best = &c
			bestMs = r.UnixMillis
		}
	}
	if best == nil {
		return
	}
	receipt.TokensTotal = int64(best.InputTokens + best.OutputTokens + best.CachedPromptTokens + best.CacheCreationTokens)
}

// cronOpenCodeUsageLedgerPath resolves the default gateway-usage ledger under the repo
// root (FAK_OPENCODE_USAGE_LEDGER overrides for tests). Best-effort: returns "" when no
// repo root or ledger can be found, so the join is simply skipped.
func cronOpenCodeUsageLedgerPath() string {
	if override := strings.TrimSpace(os.Getenv("FAK_OPENCODE_USAGE_LEDGER")); override != "" {
		return override
	}
	cwd, err := os.Getwd()
	if err != nil {
		return ""
	}
	root := findRepoRoot(cwd)
	if strings.TrimSpace(root) == "" {
		return ""
	}
	return filepath.Join(root, filepath.FromSlash(gatewayusageledger.DefaultLedgerRel))
}
