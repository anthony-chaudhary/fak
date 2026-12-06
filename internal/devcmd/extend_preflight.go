package devcmd

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

var extendStampRE = regexp.MustCompile(`\(fak [a-z0-9][a-z0-9-]*\)\s*$|^[a-z0-9][a-z0-9-]*/[a-z0-9-]+:|^v\d+\.\d+\.\d+:`)

var extendGoldenPath = []string{
	"Gate 1 - Plug in:  fak new-leaf <name> --tier <tier> --register   (or add a compute.Backend file in internal/compute/); keep architest green: .\\fak\\test.ps1 ./internal/architest/",
	"Gate 2 - Prove correct:  ship a deterministic proofs_witness_test.go; declare your CorrectnessClass (Reference=max|delta|=0, Approx=argmax-exact+cosine); .\\fak\\test.ps1 ./internal/<pkg>/",
	"Gate 3 - Prove faster:  go run ./cmd/rsicycle ...  (KEEP only on a measured strict gain; trace the number to BENCHMARK-AUTHORITY.md)",
	"Land it:  stay on main | fak commit --path <p> -m 'type(scope): ... (fak <leaf>)' | DCO + CLA on an external PR (CONTRIBUTING.md)",
}

type ExtendCheck struct {
	Name   string `json:"name"`
	Level  string `json:"level"`
	OK     bool   `json:"ok"`
	Detail string `json:"detail"`
	Fix    string `json:"fix"`
}

type ExtendSummary struct {
	OK             bool          `json:"ok"`
	FailedRequired []string      `json:"failed_required"`
	Checks         []ExtendCheck `json:"checks"`
	GoldenPath     []string      `json:"golden_path"`
	Doc            string        `json:"doc"`
}

func extendGit(root string, args ...string) string {
	cmd := windowgate.Command("git", args...)
	cmd.Dir = root
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func extendExists(root, rel string) bool {
	_, err := os.Stat(filepath.Join(root, rel))
	return err == nil
}

func extendFileHas(root, rel, needle string) bool {
	data, err := os.ReadFile(filepath.Join(root, rel))
	if err != nil {
		return false
	}
	return strings.Contains(string(data), needle)
}

func RunExtendChecks(root string) []ExtendCheck {
	var checks []ExtendCheck

	hooks := extendGit(root, "config", "--get", "core.hooksPath")
	checks = append(checks, ExtendCheck{
		Name:   "git-guards-installed",
		Level:  "error",
		OK:     hooks == ".githooks" || hooks == "tools/githooks",
		Detail: fmt.Sprintf("core.hooksPath = %q (want '.githooks': trunk guard + leak scan)", hooks),
		Fix:    "git config core.hooksPath .githooks",
	})

	branch := extendGit(root, "rev-parse", "--abbrev-ref", "HEAD")
	checks = append(checks, ExtendCheck{
		Name:   "on-master",
		Level:  "warn",
		OK:     branch == "main",
		Detail: fmt.Sprintf("on branch %q (the stay-on-main operator law; off-trunk is OFF_TRUNK)", branch),
		Fix:    "git switch main  # commit directly to main; never branch to dodge a dirty tree",
	})

	subjRaw := extendGit(root, "log", "-20", "--format=%s")
	var subjects []string
	if subjRaw != "" {
		subjects = strings.Split(subjRaw, "\n")
	}
	stamped := 0
	for _, s := range subjects {
		if extendStampRE.MatchString(s) {
			stamped++
		}
	}
	checks = append(checks, ExtendCheck{
		Name:   "ship-stamp-convention",
		Level:  "warn",
		OK:     stamped > 0,
		Detail: fmt.Sprintf("%d/%d of the last commits carry a verifiable ship-stamp", stamped, len(subjects)),
		Fix:    "stamp subjects 'type(scope): ... (fak <leaf>)' so dos verify can bind your work",
	})

	g1 := extendExists(root, "cmd/fak/newleaf.go") &&
		extendExists(root, "internal/newleaf") &&
		extendExists(root, "internal/architest") &&
		extendFileHas(root, "internal/compute/compute.go", "func Register(")
	checks = append(checks, ExtendCheck{
		Name:   "gate1-plug-in",
		Level:  "error",
		OK:     g1,
		Detail: "Register* seams present: fak new-leaf scaffold, internal/architest layering gate, compute.Register HAL seam",
		Fix:    "see fak/EXTENDING.md 'Gate 1' and fak/ARCHITECTURE.md",
	})

	witnesses, _ := filepath.Glob(filepath.Join(root, "internal", "*", "proofs_witness_test.go"))
	if len(witnesses) == 0 {
		witnesses, _ = filepath.Glob(filepath.Join(root, "fak", "internal", "*", "proofs_witness_test.go"))
	}
	g2 := len(witnesses) > 0 && extendFileHas(root, "internal/compute/compute.go", "CorrectnessClass")
	checks = append(checks, ExtendCheck{
		Name:   "gate2-prove-correct",
		Level:  "error",
		OK:     g2,
		Detail: fmt.Sprintf("%d proofs_witness_test.go witnesses; Reference/Approx correctness class wired (max|delta|=0 vs argmax-exact+cosine)", len(witnesses)),
		Fix:    "see fak/EXTENDING.md 'Gate 2' and fak/docs/proofs/00-METHOD.md",
	})

	g3 := extendExists(root, "cmd/rsicycle") && extendExists(root, "internal/shipgate/shipgate.go")
	checks = append(checks, ExtendCheck{
		Name:   "gate3-prove-faster",
		Level:  "error",
		OK:     g3,
		Detail: "keep-bit wired: cmd/rsicycle one-shot + shipgate.Evaluate (KEEP only on strict-gain AND green AND clean)",
		Fix:    "see fak/EXTENDING.md 'Gate 3' and fak/BENCHMARK-AUTHORITY.md",
	})

	checks = append(checks, ExtendCheck{
		Name:   "golden-path-docs",
		Level:  "error",
		OK:     (extendExists(root, "EXTENDING.md") || extendExists(root, "fak/EXTENDING.md")) && extendExists(root, "CONTRIBUTING.md"),
		Detail: "EXTENDING.md (on-ramp) + CONTRIBUTING.md (landing flow) present",
		Fix:    "git pull --no-rebase  # fetch the contributor docs",
	})

	snapshotDisabled := false
	if data, err := os.ReadFile(filepath.Join(root, "opencode.json")); err == nil {
		var parsed map[string]any
		if json.Unmarshal(data, &parsed) == nil {
			if v, ok := parsed["snapshot"].(bool); ok && !v {
				snapshotDisabled = true
			}
		}
	}
	snapDetail := "opencode.json missing 'snapshot': false (risk of disk and SQLite bloat in large repos)"
	if snapshotDisabled {
		snapDetail = "opencode.json has 'snapshot': false (prevents disk and SQLite bloat in large repos)"
	}
	checks = append(checks, ExtendCheck{
		Name:   "opencode-snapshot-disabled",
		Level:  "error",
		OK:     snapshotDisabled,
		Detail: snapDetail,
		Fix:    "set '\"snapshot\": false' in opencode.json",
	})

	hasTestSh := extendExists(root, "test.sh") || extendExists(root, "fak/test.sh")
	if runtime.GOOS == "windows" {
		_, err := exec.LookPath("wsl")
		hasWSL := err == nil
		checks = append(checks, ExtendCheck{
			Name:   "test-path",
			Level:  "info",
			OK:     hasWSL && hasTestSh,
			Detail: fmt.Sprintf("WSL present=%v, fak/test.sh present=%v (Go tests run via WSL on this host: .\\fak\\test.ps1)", hasWSL, hasTestSh),
			Fix:    "install WSL + a distro; `go build`/`go vet` still work natively",
		})
	} else {
		checks = append(checks, ExtendCheck{
			Name:   "test-path",
			Level:  "info",
			OK:     hasTestSh,
			Detail: fmt.Sprintf("fak/test.sh present=%v (run the suite with ./fak/test.sh)", hasTestSh),
		})
	}

	return checks
}

func SummarizeExtendChecks(checks []ExtendCheck) ExtendSummary {
	failed := []string{}
	for _, c := range checks {
		if c.Level == "error" && !c.OK {
			failed = append(failed, c.Name)
		}
	}
	return ExtendSummary{
		OK:             len(failed) == 0,
		FailedRequired: failed,
		Checks:         checks,
		GoldenPath:     extendGoldenPath,
		Doc:            "fak/EXTENDING.md",
	}
}

func RenderExtendSummary(res ExtendSummary, quiet bool) string {
	lines := []string{"fak extension preflight - are you set up to build an optimization on fak?", ""}
	for _, c := range res.Checks {
		if quiet && c.OK {
			continue
		}
		tag := "PASS"
		if !c.OK {
			switch c.Level {
			case "warn":
				tag = "WARN"
			case "info":
				tag = "info"
			default:
				tag = "FAIL"
			}
		}
		lines = append(lines, fmt.Sprintf("  [%-4s] %s: %s", tag, c.Name, c.Detail))
		if !c.OK && c.Fix != "" {
			lines = append(lines, "         fix -> "+c.Fix)
		}
	}
	lines = append(lines, "")
	if res.OK {
		lines = append(lines, "READY. The three-gate golden path:")
	} else {
		lines = append(lines, "NOT READY — required checks failed: "+strings.Join(res.FailedRequired, ", "))
		lines = append(lines, "Fix the FAILs above, then re-run. The golden path once you're ready:")
	}
	for _, step := range res.GoldenPath {
		lines = append(lines, "  - "+step)
	}
	lines = append(lines, "", "Full on-ramp: fak/EXTENDING.md")
	return strings.Join(lines, "\n")
}

func RunExtendPreflight(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak-dev extend-preflight", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "machine-readable output")
	quiet := fs.Bool("quiet", false, "print only non-passing checks")
	root := fs.String("root", "", "repository root (default: discover from cwd)")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	rRoot := strings.TrimSpace(*root)
	if rRoot == "" {
		rRoot = repoRoot()
	}
	res := SummarizeExtendChecks(RunExtendChecks(rRoot))
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(res)
	} else {
		fmt.Fprintln(stdout, RenderExtendSummary(res, *quiet))
	}
	if res.OK {
		return 0
	}
	return 1
}
