package enginecli

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/anthony-chaudhary/fak/internal/enginegallery"
	"github.com/anthony-chaudhary/fak/internal/engineinit"
	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/climb"
)

func Run(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		fmt.Fprintln(stderr, "usage: fak engine <init|gallery|selfcheck|components|upgrade|climb>")
		return 2
	}
	switch argv[0] {
	case "init":
		return runInit(stdout, stderr, argv[1:])
	case "gallery":
		return runGallery(stdout, stderr, argv[1:])
	case "selfcheck":
		return runSelfcheck(stdout, stderr, argv[1:])
	case "components":
		return engineinit.RunComponents(stdout, stderr, argv[1:])
	case "upgrade":
		return engineinit.RunUpgrade(stdout, stderr, argv[1:])
	case "climb":
		return climb.RunCLI(stdout, stderr, argv[1:])
	default:
		fmt.Fprintln(stderr, "usage: fak engine <init|gallery|selfcheck|components|upgrade|climb>")
		return 2
	}
}

func runInit(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine init", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", "", "external engine module directory")
	module := fs.String("module", "", "Go module path for the engine")
	preset := fs.String("preset", "", "engine gallery preset ID")
	version := fs.String("fak-version", engineinit.DefaultFAKVersion, "pinned fak module version")
	jsonOut := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	res, err := engineinit.Init(engineinit.Options{
		Dir:        pathutil.ExpandTilde(*dir),
		Module:     *module,
		FAKVersion: *version,
		Preset:     *preset,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak engine init: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, res)
	}
	fmt.Fprintf(stdout, "initialized engine module at %s (spec_digest=%s)\nrun: cd %s && go run ./cmd/engine --selfcheck --json\n", res.Directory, res.SpecDigest, res.Directory)
	return 0
}

func runGallery(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		fmt.Fprintln(stderr, "usage: fak engine gallery <list|show|init|selfcheck>")
		return 2
	}
	switch argv[0] {
	case "list":
		fs := flag.NewFlagSet("engine gallery list", flag.ContinueOnError)
		fs.SetOutput(stderr)
		jsonOut := fs.Bool("json", false, "emit JSON")
		if err := fs.Parse(argv[1:]); err != nil {
			return 2
		}
		presets := enginegallery.Builtins()
		if *jsonOut {
			return encodeJSON(stdout, stderr, presets)
		}
		fmt.Fprintln(stdout, "Engine gallery presets")
		for _, p := range presets {
			fmt.Fprintf(stdout, "\n%s - %s\n  For: %s\n  Better because: %s\n  Witness: %s\n", p.ID, p.Name, p.For, p.BetterBecause, p.Witness)
		}
		fmt.Fprintln(stdout, "\nNext: inspect one preset with fak engine gallery show --id <preset>")
		return 0
	case "show":
		fs := flag.NewFlagSet("engine gallery show", flag.ContinueOnError)
		fs.SetOutput(stderr)
		id := fs.String("id", "", "preset ID")
		jsonOut := fs.Bool("json", false, "emit JSON")
		if err := fs.Parse(argv[1:]); err != nil {
			return 2
		}
		p, ok := enginegallery.Find(*id)
		if !ok {
			fmt.Fprintf(stderr, "unknown engine preset %q\n", *id)
			return 1
		}
		if *jsonOut {
			return encodeJSON(stdout, stderr, p)
		}
		fmt.Fprintf(stdout, "%s (%s)\n\nFor: %s\nProblem: %s\nToday: %s\nBetter because: %s\nWitness: %s\n\nNext: fak engine gallery init --id %s --dir ./%s-pack\n",
			p.Name, p.ID, p.For, p.Problem, p.Today, p.BetterBecause, p.Witness, p.ID, p.ID)
		return 0
	case "init":
		fs := flag.NewFlagSet("engine gallery init", flag.ContinueOnError)
		fs.SetOutput(stderr)
		id := fs.String("id", "", "preset ID")
		dir := fs.String("dir", "", "starter directory")
		jsonOut := fs.Bool("json", false, "emit JSON")
		if err := fs.Parse(argv[1:]); err != nil {
			return 2
		}
		res, err := enginegallery.Init(*id, pathutil.ExpandTilde(*dir))
		if err != nil {
			fmt.Fprintf(stderr, "fak engine gallery init: %v\n", err)
			return 1
		}
		if *jsonOut {
			return encodeJSON(stdout, stderr, res)
		}
		fmt.Fprintf(stdout, "Initialized %s in %s\nCreated: %v\nPreserved: %v\n", *id, res.Directory, res.Created, res.Preserved)
		return 0
	case "selfcheck":
		fs := flag.NewFlagSet("engine gallery selfcheck", flag.ContinueOnError)
		fs.SetOutput(stderr)
		jsonOut := fs.Bool("json", false, "emit JSON")
		if err := fs.Parse(argv[1:]); err != nil {
			return 2
		}
		presets := enginegallery.Builtins()
		if err := enginegallery.Validate(presets); err != nil {
			fmt.Fprintf(stderr, "fak engine gallery selfcheck: %v\n", err)
			return 1
		}
		if *jsonOut {
			return encodeJSON(stdout, stderr, map[string]any{"ok": true, "presets": len(presets)})
		}
		fmt.Fprintf(stdout, "engine-gallery-selfcheck OK presets=%d\n", len(presets))
		return 0
	default:
		fmt.Fprintln(stderr, "usage: fak engine gallery <list|show|init|selfcheck>")
		return 2
	}
}

func runSelfcheck(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine selfcheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	repoRoot := fs.String("repo-root", "", "path to the fak repository root (defaults to auto-detect from cwd)")
	jsonOut := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	root := *repoRoot
	if root == "" {
		root = DetectFAKRepoRoot()
	}
	report, err := engineinit.Selfcheck(context.Background(), root)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine selfcheck: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, report)
	}
	fmt.Fprintf(stdout, "ENGINE SELFCHECK | PASS | preset=%s engine=%s events=%d hooks_preserved=%t floor_code=%s\n",
		report.Preset, report.EngineReport.EngineID, report.SemanticEvents, report.HooksPreserved, report.FloorEnforcedCode)
	return 0
}

func DetectFAKRepoRoot() string {
	wd, err := os.Getwd()
	if err != nil {
		return ""
	}
	dir := wd
	for {
		if _, err := os.Stat(filepath.Join(dir, "pkg", "enginekit", "enginekit.go")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return wd
		}
		dir = parent
	}
}

func encodeJSON(stdout, stderr io.Writer, v any) int {
	if err := json.NewEncoder(stdout).Encode(v); err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	return 0
}
