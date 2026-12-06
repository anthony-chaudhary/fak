// cron_run.go executes an admitted scheduled task with bounded witnessed outcomes
// (#11829). It enforces concurrency and deduplication guarantees using the
// (job, slot) compare-and-set and dup-tick lock from `fak cron fire` (#2886), then
// runs the trailing command under a context bounded by --timeout.
//
// Terminal outcomes (succeeded, failed, timeout) are recorded into the ledger
// along with the duration and child exit code.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/jsonlledger"
	"github.com/anthony-chaudhary/fak/internal/procguard"
)

const (
	cronRunSchema        = "fak-cron-run/1"
	cronRunReceiptSchema = "fak-cron-run-receipt/1"

	cronRunStatusRan              = "ran"
	cronRunStatusSkippedDuplicate = "skipped_duplicate"
	cronRunStatusFailed           = "failed"
	cronRunStatusTimeout          = "timeout"
	cronRunStatusExpired          = "expired"
	cronRunStatusSkippedBusy      = "skipped_busy"

	cronRunOutcomeSucceeded        = "succeeded"
	cronRunOutcomeFailed           = "failed"
	cronRunOutcomeTimeout          = "timeout"
	cronRunOutcomeSkippedDuplicate = "skipped_duplicate"
	cronRunOutcomeExpired          = "expired"
	cronRunOutcomeSkippedBusy      = "skipped_busy"

	cronRunExitTimeout = 124
	cronRunExitBusy    = 3

	// cronRunMaxInterruptCeiling bounds the operator override. The default
	// remains CronHardInterruptCeiling; longer jobs must opt in explicitly.
	cronRunMaxInterruptCeiling    = 30 * time.Minute
	cronRunMaxInterruptCeilingEnv = "FAK_CRON_MAX_INTERRUPT_CEILING"
)

var errInvalidCronMaxInterruptCeiling = errors.New("invalid max interrupt ceiling")

// cronRunKillTree is injectable for tests; defaults to procguard.KillPID.
var cronRunKillTree = procguard.KillPID

// cronRunRecord is one witnessed run execution record in the append-only ledger.
type cronRunRecord struct {
	Schema     string `json:"schema"`
	Job        string `json:"job"`
	Slot       string `json:"slot"`
	Outcome    string `json:"outcome"`
	Status     string `json:"status"`
	ExitCode   int    `json:"exit_code"`
	DurationMS int64  `json:"duration_ms"`
	Command    string `json:"command,omitempty"`
	Error      string `json:"error,omitempty"`
	StartedAt  string `json:"started_at"`
	FinishedAt string `json:"finished_at"`
}

// cronRunReceipt is the structured execution outcome receipt emitted on stdout.
type cronRunReceipt struct {
	Schema     string `json:"schema"`
	Job        string `json:"job"`
	Slot       string `json:"slot"`
	Status     string `json:"status"`
	Outcome    string `json:"outcome"`
	ExitCode   int    `json:"exit_code"`
	DurationMS int64  `json:"duration_ms"`
	Command    string `json:"command,omitempty"`
	Error      string `json:"error,omitempty"`
}

func emitCronRunReceipt(stdout io.Writer, asJSON bool, r cronRunReceipt) {
	if asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(r)
		return
	}
	if r.Status == cronRunStatusSkippedDuplicate {
		fmt.Fprintf(stdout, "%s %s %s (status=%s exit_code=%d)\n",
			cronOutcomeDeduped, r.Job, r.Slot, r.Status, r.ExitCode)
		return
	}
	if r.Error != "" {
		fmt.Fprintf(stdout, "status=%s job=%s slot=%s exit_code=%d duration_ms=%d error=%q\n",
			r.Status, r.Job, r.Slot, r.ExitCode, r.DurationMS, r.Error)
	} else {
		fmt.Fprintf(stdout, "status=%s job=%s slot=%s exit_code=%d duration_ms=%d\n",
			r.Status, r.Job, r.Slot, r.ExitCode, r.DurationMS)
	}
}

func cronRunEffectiveMaxInterruptCeiling(raw string) (time.Duration, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return cronRunMaxInterruptCeiling, nil
	}
	d, err := time.ParseDuration(trimmed)
	if err != nil || d <= 0 {
		return 0, fmt.Errorf("%w: %s=%q must be a positive duration", errInvalidCronMaxInterruptCeiling, cronRunMaxInterruptCeilingEnv, raw)
	}
	return d, nil
}

func cronRunMaxInterruptCeilingFromEnv() (time.Duration, error) {
	return cronRunEffectiveMaxInterruptCeiling(os.Getenv(cronRunMaxInterruptCeilingEnv))
}

func cronRunEffectiveTimeout(requested, interruptCeiling time.Duration) (time.Duration, error) {
	if interruptCeiling <= 0 {
		return 0, errors.New("--interrupt-ceiling must be positive")
	}
	maxCeiling, err := cronRunMaxInterruptCeilingFromEnv()
	if err != nil {
		return 0, err
	}
	if interruptCeiling > maxCeiling {
		return 0, fmt.Errorf("--interrupt-ceiling must not exceed %s", maxCeiling)
	}
	if requested <= 0 {
		return 0, errors.New("--timeout must be positive")
	}
	if requested > interruptCeiling {
		return interruptCeiling, nil
	}
	return requested, nil
}

// cronChildEnvForWorkdir is the environment for a cron child that runs in
// workdir: the launcher's environment plus extra, without any PWD or OLDPWD
// (names compared case-insensitively, as Windows does), and with PWD naming
// the absolute workdir. exec.Cmd.Dir moves only the child's cwd; os/exec
// rewrites PWD only off Windows and only when Env is nil, so a Git Bash
// launcher's PWD would still name the launcher's directory. opencode trusts
// PWD over its cwd: it boots a second instance for that directory and never
// exits after its turn.
func cronChildEnvForWorkdir(workdir string, extra []string) []string {
	if abs, err := filepath.Abs(workdir); err == nil {
		workdir = abs
	}
	base := append(os.Environ(), extra...)
	env := make([]string, 0, len(base)+1)
	for _, kv := range base {
		name, _, _ := strings.Cut(kv, "=")
		if strings.EqualFold(name, "PWD") || strings.EqualFold(name, "OLDPWD") {
			continue
		}
		env = append(env, kv)
	}
	return append(env, "PWD="+workdir)
}

// runCronRun implements `fak cron run`.
func runCronRun(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("cron run", flag.ContinueOnError)
	fs.SetOutput(stderr)

	job := fs.String("job", "", "job/loop id (required)")
	ledger := fs.String("ledger", "", "witness ledger path, JSONL (required)")
	interval := fs.Duration("interval", 0, "firing cadence; tick is quantized to this slot")
	timeout := fs.Duration("timeout", 0, "command execution timeout (required, must be positive)")
	interruptCeiling := fs.Duration("interrupt-ceiling", CronHardInterruptCeiling, "hard execution ceiling; default max 30m (override via FAK_CRON_MAX_INTERRUPT_CEILING)")
	at := fs.String("at", "", "wall-clock tick time (RFC3339); default now — injectable for tests")
	slot := fs.String("slot", "", "override computed slot key directly")
	asJSON := fs.Bool("json", false, "emit outcome receipt as JSON instead of human key-value")
	until := fs.String("until", "", "expiration deadline (RFC3339); ticks after this time are marked expired")
	workdir := fs.String("workdir", "", "working directory for child command execution")
	executionLock := fs.String("execution-lock", "", "shared execution lock path; default is <ledger>.run.lock")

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

	if strings.TrimSpace(*job) == "" {
		fmt.Fprintln(stderr, "fak cron run: --job is required")
		return 2
	}
	if strings.TrimSpace(*ledger) == "" {
		fmt.Fprintln(stderr, "fak cron run: --ledger is required")
		return 2
	}
	if *interval <= 0 {
		fmt.Fprintln(stderr, "fak cron run: --interval must be positive")
		return 2
	}
	effectiveTimeout, err := cronRunEffectiveTimeout(*timeout, *interruptCeiling)
	if err != nil {
		fmt.Fprintf(stderr, "fak cron run: %v\n", err)
		return 2
	}
	if len(cmdArgs) == 0 {
		fmt.Fprintln(stderr, "fak cron run: command is required after --")
		return 2
	}

	fireAt, slotKey, ok := resolveCronTimeAndSlot(stderr, "fak cron run", *at, *slot, *interval)
	if !ok {
		return 2
	}

	if done, code := checkCronRunUntilExpired(stdout, stderr, *until, *job, *ledger, slotKey, fireAt, cmdArgs, *asJSON); done {
		return code
	}

	// Acquire dup-tick lock for CAS
	release, err := cronTickLock(*ledger+".tick.lock", cronTickWait, cronTickTTL)
	if err != nil {
		fmt.Fprintf(stderr, "fak cron run: %v\n", err)
		return 2
	}
	defer func() {
		if release != nil {
			_ = release()
		}
	}()

	fires, err := cronReadFires(*ledger)
	if err != nil {
		fmt.Fprintf(stderr, "fak cron run: read ledger: %v\n", err)
		return 2
	}

	for _, r := range fires {
		if r.Job == *job && r.Slot == slotKey && r.Outcome == cronOutcomeFired {
			// Slot already admitted (duplicate): record dedup fire event and suppress execution
			dupFireRec := cronFireRecord{
				Schema:   cronFireSchema,
				Job:      *job,
				Slot:     slotKey,
				Interval: int64(interval.Seconds()),
				Outcome:  cronOutcomeDeduped,
				FiredAt:  fireAt.Format(time.RFC3339),
			}
			_ = cronAppendFire(*ledger, dupFireRec)

			emitCronRunReceipt(stdout, *asJSON, cronRunReceipt{
				Schema:     cronRunReceiptSchema,
				Job:        *job,
				Slot:       slotKey,
				Status:     cronRunStatusSkippedDuplicate,
				Outcome:    cronRunOutcomeSkippedDuplicate,
				ExitCode:   cronExitDeduped,
				DurationMS: 0,
				Command:    strings.Join(cmdArgs, " "),
			})
			return cronExitDeduped
		}
	}

	executionLockPath := strings.TrimSpace(*executionLock)
	if executionLockPath == "" {
		executionLockPath = *ledger + ".run.lock"
	}
	releaseExecution, busy, err := cronRunExecutionLock(executionLockPath)
	if err != nil {
		fmt.Fprintf(stderr, "fak cron run: %v\n", err)
		return 2
	}
	if busy {
		attemptedAt := time.Now().UTC().Format(time.RFC3339)
		if err := cronAppendJSONL(*ledger, cronRunRecord{
			Schema: cronRunSchema, Job: *job, Slot: slotKey,
			Status: cronRunStatusSkippedBusy, Outcome: cronRunOutcomeSkippedBusy,
			ExitCode: cronRunExitBusy, DurationMS: 0,
			Command:   strings.Join(cmdArgs, " "),
			Error:     "execution lock held by another active run",
			StartedAt: attemptedAt, FinishedAt: attemptedAt,
		}); err != nil {
			fmt.Fprintf(stderr, "fak cron run: append busy record: %v\n", err)
			return 2
		}
		emitCronRunReceipt(stdout, *asJSON, cronRunReceipt{
			Schema:     cronRunReceiptSchema,
			Job:        *job,
			Slot:       slotKey,
			Status:     cronRunStatusSkippedBusy,
			Outcome:    cronRunOutcomeSkippedBusy,
			ExitCode:   cronRunExitBusy,
			DurationMS: 0,
			Command:    strings.Join(cmdArgs, " "),
			Error:      "execution lock held by another active run",
		})
		return cronRunExitBusy
	}
	defer func() { _ = releaseExecution() }()

	// Slot admitted: append fire record
	fireRec := cronFireRecord{
		Schema:   cronFireSchema,
		Job:      *job,
		Slot:     slotKey,
		Interval: int64(interval.Seconds()),
		Outcome:  cronOutcomeFired,
		FiredAt:  fireAt.Format(time.RFC3339),
	}
	if err := cronAppendFire(*ledger, fireRec); err != nil {
		fmt.Fprintf(stderr, "fak cron run: append ledger: %v\n", err)
		return 2
	}

	// Release lock prior to executing the command so long-running commands don't hold the tick lock
	if release != nil {
		_ = release()
		release = nil
	}

	return executeCronRunCommand(stdout, stderr, *job, *ledger, slotKey, *workdir, cmdArgs, *timeout, *interruptCeiling, effectiveTimeout, *asJSON)
}

func checkCronRunUntilExpired(stdout, stderr io.Writer, until, job, ledger, slotKey string, fireAt time.Time, cmdArgs []string, asJSON bool) (bool, int) {
	if strings.TrimSpace(until) == "" {
		return false, 0
	}
	untilTime, err := time.Parse(time.RFC3339, strings.TrimSpace(until))
	if err != nil {
		if d, durErr := time.ParseDuration(strings.TrimSpace(until)); durErr == nil && d > 0 {
			untilTime = fireAt.Add(d)
		} else {
			fmt.Fprintf(stderr, "fak cron run: invalid --until %q (must be RFC3339 or duration)\n", until)
			return true, 2
		}
	}
	if !fireAt.After(untilTime) {
		return false, 0
	}
	receipt := cronRunReceipt{
		Schema:     cronRunReceiptSchema,
		Job:        job,
		Slot:       slotKey,
		Status:     cronRunStatusExpired,
		Outcome:    cronRunOutcomeExpired,
		ExitCode:   0,
		DurationMS: 0,
		Command:    strings.Join(cmdArgs, " "),
	}
	rec := cronRunRecord{
		Schema:     cronRunSchema,
		Job:        job,
		Slot:       slotKey,
		Outcome:    cronRunOutcomeExpired,
		Status:     cronRunStatusExpired,
		ExitCode:   0,
		DurationMS: 0,
		Command:    strings.Join(cmdArgs, " "),
		StartedAt:  fireAt.Format(time.RFC3339),
		FinishedAt: fireAt.Format(time.RFC3339),
	}
	_ = cronAppendJSONL(ledger, rec)
	emitCronRunReceipt(stdout, asJSON, receipt)
	return true, 0
}

func executeCronRunCommand(stdout, stderr io.Writer, job, ledger, slotKey, workdir string, cmdArgs []string, timeout, interruptCeiling, effectiveTimeout time.Duration, asJSON bool) int {
	ctx, cancel := context.WithTimeout(context.Background(), effectiveTimeout)
	defer cancel()

	c := exec.CommandContext(ctx, cmdArgs[0], cmdArgs[1:]...)
	configureDispatchHelperCommand(c)
	if workdir != "" {
		c.Dir = workdir
		c.Env = cronChildEnvForWorkdir(workdir, nil)
	}
	c.Stdout = stdout
	c.Stderr = stderr
	c.WaitDelay = 5 * time.Second
	c.Cancel = func() error {
		if c.Process != nil && c.Process.Pid > 0 {
			cronRunKillTree(c.Process.Pid)
		}
		return nil
	}

	startTime := time.Now()
	runErr := c.Run()
	finishedTime := time.Now()
	durationMS := finishedTime.Sub(startTime).Milliseconds()

	outcome := cronRunOutcomeSucceeded
	status := cronRunStatusRan
	exitCode := 0
	errMsg := ""
	if runErr != nil {
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			outcome = cronRunOutcomeTimeout
			status = cronRunStatusTimeout
			exitCode = cronRunExitTimeout
			if timeout > interruptCeiling && effectiveTimeout == interruptCeiling {
				errMsg = fmt.Sprintf("execution stopped: exceeded %s hard interrupt ceiling", interruptCeiling)
			} else {
				errMsg = "execution timed out"
			}
		} else {
			outcome = cronRunOutcomeFailed
			status = cronRunStatusFailed
			var exitErr *exec.ExitError
			if errors.As(runErr, &exitErr) {
				exitCode = exitErr.ExitCode()
			} else {
				exitCode = 1
			}
			errMsg = runErr.Error()
		}
	}

	runRec := cronRunRecord{
		Schema:     cronRunSchema,
		Job:        job,
		Slot:       slotKey,
		Outcome:    outcome,
		Status:     status,
		ExitCode:   exitCode,
		DurationMS: durationMS,
		Command:    strings.Join(cmdArgs, " "),
		Error:      errMsg,
		StartedAt:  startTime.UTC().Format(time.RFC3339),
		FinishedAt: finishedTime.UTC().Format(time.RFC3339),
	}
	if err := cronAppendJSONL(ledger, runRec); err != nil {
		fmt.Fprintf(stderr, "fak cron run: append run record: %v\n", err)
		return 2
	}
	emitCronRunReceipt(stdout, asJSON, cronRunReceipt{
		Schema:     cronRunReceiptSchema,
		Job:        job,
		Slot:       slotKey,
		Status:     status,
		Outcome:    outcome,
		ExitCode:   exitCode,
		DurationMS: durationMS,
		Command:    strings.Join(cmdArgs, " "),
		Error:      errMsg,
	})
	return exitCode
}

// cronReadRuns reads well-formed run records from the ledger.
func cronReadRuns(path string) ([]cronRunRecord, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	return jsonlledger.Parse(string(b), func(r cronRunRecord) bool {
		return r.Schema == cronRunSchema && r.Job != "" && r.Slot != ""
	}), nil
}
