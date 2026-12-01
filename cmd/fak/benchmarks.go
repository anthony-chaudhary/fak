package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"text/tabwriter"

	"github.com/anthony-chaudhary/fak/internal/benchcatalog"
	"github.com/anthony-chaudhary/fak/internal/localbench"
	"github.com/anthony-chaudhary/fak/internal/strmatch"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

// `fak benchmarks`  -  the single discoverable door over every benchmark fak ships.
// Before this verb, "run a benchmark" meant already knowing which of 18 cmd/*bench*
// mains or five `fak` verbs to invoke, and which bespoke flags each took. This
// reads internal/benchcatalog (the in-binary registry) and answers the three
// questions a developer actually has:
//
//	fak benchmarks list [--offline] [--json]   what benchmarks exist, what each measures, cold-start cost
//	fak benchmarks describe <name>             the one benchmark's purpose, run command, key flags, doc
//	fak benchmarks run <name> [-- extra args]  run it (prints the resolved command; runs cmd/ benches via go run)
//
// The `run` path for a standalone cmd/<name> shells out to `go run ./cmd/<name>`
// so a developer never has to remember the path; for a `fak <verb>` bench it tells
// the developer the exact verb to type (we are already inside that binary, so we
// do not re-exec ourselves).
func cmdBenchmarks(argv []string) { os.Exit(runBenchmarks(os.Stdout, os.Stderr, argv)) }

func runBenchmarks(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		return benchmarksList(stdout, stderr, nil)
	}
	sub, rest := argv[0], argv[1:]
	switch sub {
	case "list", "ls":
		return benchmarksList(stdout, stderr, rest)
	case "describe", "show":
		return benchmarksDescribe(stdout, stderr, rest)
	case "preflight":
		return benchmarksEnvironmentCheck(stdout, stderr, rest)
	case "run":
		return benchmarksRun(stdout, stderr, rest)
	case "-h", "--help", "help":
		benchmarksUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "fak benchmarks: unknown subcommand %q\n", sub)
		benchmarksUsage(stderr)
		return 2
	}
}

func benchmarksUsage(w io.Writer) {
	fmt.Fprint(w, `fak benchmarks  -  the index of every benchmark fak ships

usage:
  fak benchmarks list [--offline] [--json]   list all benchmarks (offline = zero-asset only)
  fak benchmarks describe <name>             one benchmark: what it measures, how to run it, key flags
  fak benchmarks preflight [<name> | --requirement FILE] --receipt FILE [--json]
                                               match a task environment before model/provider spend
  fak benchmarks run <name> [--receipt FILE] [-- args...]
                                               run; typed catalog entries require a passing receipt

Start here if you have never run a fak benchmark:
  fak benchmarks list --offline              the benchmarks that run NOW with no weights, GPU, dataset, or key

LEVEL: SMOKE marks a mock/synthetic check (an offline micro/component check,
rollup, or converter). A SMOKE bench guards a boundary and does NOT produce a
headline hardware or graded-task number; only serving and e2e benches do.
`)
}

// benchLevelLabel is the short LEVEL column value. The zero value is SMOKE, so
// an unannotated bench is never shown as a headline number.
func benchLevelLabel(l benchcatalog.Level) string {
	switch l {
	case benchcatalog.LevelServing:
		return "serving"
	case benchcatalog.LevelE2E:
		return "e2e"
	default:
		return "SMOKE"
	}
}

// benchSmokeRunWarning is the stderr line `fak benchmarks run` prints before a
// LEVEL SMOKE bench. stderr keeps stdout machine-parseable for receipt verbs.
func benchSmokeRunWarning(name string) string {
	return fmt.Sprintf("WARNING: fak benchmarks run %s is LEVEL SMOKE: a mock/synthetic check. Its output is NOT a headline hardware or graded-task number.\n", name)
}

// benchLevelMeaning spells out what a level means for the reader of a result.
func benchLevelMeaning(l benchcatalog.Level) string {
	if l == benchcatalog.LevelSmoke {
		return "SMOKE (mock/synthetic check: guards a boundary, NOT a headline hardware or graded-task number)"
	}
	return benchLevelLabel(l)
}

// benchmarksList prints the catalog as a table (or JSON). The table is the
// discovery surface: name, kind, cold-start need, and the one-line "what number
// does this produce."
func benchmarksList(stdout, stderr io.Writer, argv []string) int {
	offlineOnly := false
	asJSON := false
	for _, a := range argv {
		switch a {
		case "--offline", "-offline":
			offlineOnly = true
		case "--json", "-json":
			asJSON = true
		default:
			fmt.Fprintf(stderr, "fak benchmarks list: unknown flag %q\n", a)
			return 2
		}
	}

	list := benchcatalog.All()
	if offlineOnly {
		list = benchcatalog.Offline()
	}

	if asJSON {
		_ = writeIndentedJSON(stdout, list)
		return 0
	}

	off := len(benchcatalog.Offline())
	fmt.Fprintf(stdout, "%d benchmarks (%d run offline  -  no weights, GPU, dataset, or key).\n", len(benchcatalog.All()), off)
	if !offlineOnly {
		fmt.Fprintf(stdout, "Tip: `fak benchmarks list --offline` for the zero-asset set; `fak benchmarks describe <name>` for one.\n")
	}
	smoke := 0
	for _, b := range list {
		if b.Level == benchcatalog.LevelSmoke {
			smoke++
		}
	}
	if smoke > 0 {
		fmt.Fprintf(stdout, "WARNING: %d of %d benchmarks are LEVEL SMOKE (mock/synthetic checks). They do NOT produce a headline hardware or graded-task number.\n", smoke, len(list))
	}
	fmt.Fprintln(stdout)

	tw := tabwriter.NewWriter(stdout, 0, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "NAME\tKIND\tNEEDS\tLEVEL\tWHAT IT MEASURES")
	for _, b := range list {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\n", b.Name, b.Kind, b.Need, benchLevelLabel(b.Level), truncate(b.Summary, 72))
	}
	_ = tw.Flush()
	return 0
}

// benchmarksDescribe prints the full record for one benchmark: the run command a
// developer copy-pastes, the key flags, and the methodology doc.
func benchmarksDescribe(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		fmt.Fprintln(stderr, "usage: fak benchmarks describe <name>   (see `fak benchmarks list`)")
		return 2
	}
	name := argv[0]
	b, ok := benchcatalog.Get(name)
	if !ok {
		fmt.Fprintf(stderr, "fak benchmarks: no benchmark named %q. Run `fak benchmarks list`.\n", name)
		if s := nearest(name); s != "" {
			fmt.Fprintf(stderr, "Did you mean %q?\n", s)
		}
		return 1
	}

	fmt.Fprintf(stdout, "%s  (%s, needs: %s)\n", b.Name, b.Kind, b.Need)
	fmt.Fprintf(stdout, "Level: %s\n", benchLevelMeaning(b.Level))
	fmt.Fprintf(stdout, "%s\n\n", b.Summary)
	fmt.Fprintf(stdout, "Run:\n  %s\n", b.Run)
	if len(b.Flags) > 0 {
		fmt.Fprintln(stdout, "\nKey flags:")
		for _, f := range b.Flags {
			fmt.Fprintf(stdout, "  %s\n", f)
		}
	}
	if b.Doc != "" {
		fmt.Fprintf(stdout, "\nMethodology / authority: %s\n", b.Doc)
	} else {
		fmt.Fprintf(stdout, "\nMethodology: the source comment in cmd/%s (or this binary's verb).\n", b.Name)
	}
	if b.Environment != nil {
		hash, _ := benchcatalog.RequirementHash(*b.Environment)
		fmt.Fprintf(stdout, "\nEnvironment contract: %s (%s)\n", b.Environment.Schema, hash)
		fmt.Fprintf(stdout, "Preflight: fak benchmarks preflight %s --receipt <compute-receipt.json>\n", b.Name)
	} else {
		fmt.Fprintln(stdout, "\nEnvironment contract: legacy cold-start Need only; supply --requirement and --receipt to preflight a task. A catalog preflight fails closed until this row gains a typed contract.")
	}
	if b.Need == benchcatalog.NeedNone {
		fmt.Fprintf(stdout, "\nThis benchmark runs with no external assets  -  try it now:\n  fak benchmarks run %s\n", b.Name)
	}
	return 0
}

func benchmarksEnvironmentCheck(stdout, stderr io.Writer, argv []string) int {
	var name, requirementPath, receiptPath string
	asJSON := false
	for i := 0; i < len(argv); i++ {
		switch argv[i] {
		case "--requirement":
			if i+1 >= len(argv) {
				fmt.Fprintln(stderr, "fak benchmarks preflight: --requirement needs a JSON file")
				return 2
			}
			i++
			requirementPath = argv[i]
		case "--receipt":
			if i+1 >= len(argv) {
				fmt.Fprintln(stderr, "fak benchmarks preflight: --receipt needs a JSON file")
				return 2
			}
			i++
			receiptPath = argv[i]
		case "--json":
			asJSON = true
		default:
			if strings.HasPrefix(argv[i], "-") || name != "" {
				fmt.Fprintf(stderr, "fak benchmarks preflight: unexpected argument %q\n", argv[i])
				return 2
			}
			name = argv[i]
		}
	}
	if receiptPath == "" || (name == "") == (requirementPath == "") {
		fmt.Fprintln(stderr, "usage: fak benchmarks preflight [<name> | --requirement FILE] --receipt FILE [--json]")
		return 2
	}

	receipt, err := loadComputeReceipt(receiptPath)
	if err != nil {
		fmt.Fprintf(stderr, "fak benchmarks preflight: %v\n", err)
		return 2
	}
	var admission benchcatalog.EnvironmentAdmission
	if requirementPath != "" {
		requirement, loadErr := loadTaskEnvironmentRequirement(requirementPath)
		if loadErr != nil {
			fmt.Fprintf(stderr, "fak benchmarks preflight: %v\n", loadErr)
			return 2
		}
		admission = benchcatalog.AdmitEnvironment(requirement, receipt)
	} else {
		b, ok := benchcatalog.Get(name)
		if !ok {
			fmt.Fprintf(stderr, "fak benchmarks: no benchmark named %q. Run `fak benchmarks list`.\n", name)
			return 1
		}
		admission = benchcatalog.AdmitCatalogEnvironment(b.Name, b.Environment, receipt)
	}
	if asJSON {
		_ = writeIndentedJSON(stdout, admission)
	} else {
		writeEnvironmentAdmission(stdout, admission)
	}
	if admission.Status == benchcatalog.AdmissionAccepted {
		return 0
	}
	return 1
}

func loadTaskEnvironmentRequirement(path string) (benchcatalog.TaskEnvironmentRequirement, error) {
	f, err := os.Open(path)
	if err != nil {
		return benchcatalog.TaskEnvironmentRequirement{}, fmt.Errorf("read requirement %s: %w", path, err)
	}
	defer f.Close()
	return benchcatalog.DecodeTaskEnvironmentRequirement(f)
}

func loadComputeReceipt(path string) (benchcatalog.ComputeReceipt, error) {
	f, err := os.Open(path)
	if err != nil {
		return benchcatalog.ComputeReceipt{}, fmt.Errorf("read receipt %s: %w", path, err)
	}
	defer f.Close()
	return benchcatalog.DecodeComputeReceipt(f)
}

func writeEnvironmentAdmission(w io.Writer, admission benchcatalog.EnvironmentAdmission) {
	if admission.Status == benchcatalog.AdmissionAccepted {
		fmt.Fprintf(w, "ADMIT task=%s requirement=%s receipt=%s\n", admission.TaskID, admission.RequirementHash, admission.ReceiptHash)
		return
	}
	for _, refusal := range admission.Refusals {
		fmt.Fprintf(w, "REFUSE %s axis=%s required=%q observed=%q: %s\n", refusal.Code, refusal.Axis, refusal.Required, refusal.Observed, refusal.Detail)
		if refusal.Action != "" {
			fmt.Fprintf(w, "action: %s\n", refusal.Action)
		}
	}
}

// benchmarksRun resolves the benchmark to its real command and runs it. A cmd/
// bench is launched with `go run ./cmd/<name>` (plus any developer-supplied
// trailing args after `--`); a `fak <verb>` bench is NOT re-exec'd  -  we print the
// exact verb to type, since the developer is already running this binary.
func benchmarksRun(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		fmt.Fprintln(stderr, "usage: fak benchmarks run <name> [-- args...]")
		return 2
	}
	name := argv[0]
	receiptPath, extra, ok := parseBenchmarkRunArgs(stderr, argv[1:])
	if !ok {
		return 2
	}

	b, ok := benchcatalog.Get(name)
	if !ok {
		fmt.Fprintf(stderr, "fak benchmarks: no benchmark named %q. Run `fak benchmarks list`.\n", name)
		return 1
	}
	if b.Level == benchcatalog.LevelSmoke {
		fmt.Fprint(stderr, benchSmokeRunWarning(b.Name))
	}
	if receiptPath != "" || b.Environment != nil {
		if receiptPath == "" {
			fmt.Fprintf(stderr, "fak benchmarks run %s: typed environment contract requires --receipt before launch\n", b.Name)
			return 1
		}
		receipt, err := loadComputeReceipt(receiptPath)
		if err != nil {
			fmt.Fprintf(stderr, "fak benchmarks run %s: %v\n", b.Name, err)
			return 1
		}
		admission := benchcatalog.AdmitCatalogEnvironment(b.Name, b.Environment, receipt)
		if admission.Status != benchcatalog.AdmissionAccepted {
			writeEnvironmentAdmission(stderr, admission)
			return 1
		}
		fmt.Fprintf(stderr, "fak benchmarks run %s: environment admitted requirement=%s receipt=%s\n", b.Name, admission.RequirementHash, admission.ReceiptHash)
	}

	if b.Kind == benchcatalog.KindVerb {
		if code, ok := runBuiltInBenchmark(b.Name, stdout, stderr, extra); ok {
			return code
		}
		// We are this binary; don't re-exec. Tell the developer the exact command.
		fmt.Fprintf(stdout, "`%s` is a built-in fak verb. Run it directly:\n\n  %s\n", b.Name, b.Run)
		return 0
	}

	// cmd/<name>: go run ./cmd/<name> [extra...]
	args := []string{"run", "./cmd/" + b.Name}
	args = append(args, extra...)
	fmt.Fprintf(stdout, "running: go %s\n", strings.Join(args, " "))
	if b.Need != benchcatalog.NeedNone && len(extra) == 0 {
		fmt.Fprintf(stdout, "note: %s needs %s  -  see `fak benchmarks describe %s` for the asset flags.\n", b.Name, b.Need, b.Name)
	}
	cmd := windowgate.Command("go", args...)
	windowgate.ConfigureBackgroundCommand(cmd)
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	if err := cmd.Run(); err != nil {
		fmt.Fprintf(stderr, "fak benchmarks run %s: %v\n", b.Name, err)
		return 1
	}
	return 0
}

func parseBenchmarkRunArgs(stderr io.Writer, argv []string) (receiptPath string, extra []string, ok bool) {
	for i := 0; i < len(argv); i++ {
		switch argv[i] {
		case "--":
			return receiptPath, argv[i+1:], true
		case "--receipt":
			if i+1 >= len(argv) {
				fmt.Fprintln(stderr, "fak benchmarks run: --receipt needs a JSON file")
				return "", nil, false
			}
			i++
			receiptPath = argv[i]
		default:
			fmt.Fprintf(stderr, "fak benchmarks run: unexpected argument %q (benchmark args follow --)\n", argv[i])
			return "", nil, false
		}
	}
	return receiptPath, nil, true
}

func runBuiltInBenchmark(name string, stdout, stderr io.Writer, extra []string) (int, bool) {
	switch name {
	case "v41-ep-owner":
		return localbench.RunV41EPOwnerCommand(context.Background(), stdout, stderr, extra), true
	case "vcache":
		args := []string{"bench", "--json", "--snapshot", "off"}
		args = append(args, extra...)
		return runVCache(stdout, stderr, args), true
	default:
		return 0, false
	}
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n-1] + "..."
}

// nearest returns the registered name with the longest shared prefix with q, for
// a "did you mean" hint. Cheap and deterministic  -  no edit-distance dependency.
func nearest(q string) string {
	best, bestLen := "", 0
	for _, n := range benchcatalog.Names() {
		l := commonPrefix(q, n)
		if l > bestLen {
			best, bestLen = n, l
		}
	}
	if bestLen >= 3 {
		return best
	}
	return ""
}

// commonPrefix ranks a candidate benchmark name by how many leading BYTES it shares
// with the query. strmatch.CommonPrefixLen owns the one definition; internal/quality's
// decode auditor carried a byte-identical private copy for its divergence offsets.
func commonPrefix(a, b string) int { return strmatch.CommonPrefixLen(a, b) }
