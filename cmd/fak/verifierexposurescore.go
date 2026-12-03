package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/anthony-chaudhary/fak/internal/antipattern"
	"github.com/anthony-chaudhary/fak/internal/safecommit"
	"github.com/anthony-chaudhary/fak/internal/verifierexposure"
)

func cmdVerifierExposureScore(argv []string) {
	os.Exit(runVerifierExposureScore(os.Stdout, os.Stderr, argv))
}

func runVerifierExposureScore(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak score verifier-exposure", flag.ContinueOnError)
	fs.SetOutput(stderr)
	workspace := fs.String("workspace", "", "workspace root (default: repo root)")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	asMarkdown := fs.Bool("markdown", false, "emit the committed-baseline markdown body")
	if !parseFlags(fs, argv) {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintf(stderr, "fak score verifier-exposure: unexpected argument %q\n", fs.Arg(0))
		return 2
	}
	root := *workspace
	if root == "" {
		root = repoRoot()
	}
	report := verifierexposure.Gather(root)
	drills := verifierexposure.RunFireDrills(verifierexposure.FireDrillHooks{
		CheckTamperedPin: func(dir, relPath string, initial, tampered []byte) (bool, string, error) {
			full := filepath.Join(dir, filepath.FromSlash(relPath))
			if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
				return false, "", err
			}
			if err := os.WriteFile(full, initial, 0o600); err != nil {
				return false, "", err
			}
			baseline, err := safecommit.PinCheckers(dir, []string{relPath})
			if err != nil {
				return false, "", err
			}
			if err := os.WriteFile(full, tampered, 0o600); err != nil {
				return false, "", err
			}
			reason, refused := safecommit.GuardCheckerPin(dir, baseline)
			return refused, reason, nil
		},
		DetectCheckerGames: func(dir string) ([]string, error) {
			findings, err := antipattern.DetectCheckerGames(dir)
			if err != nil {
				return nil, err
			}
			out := make([]string, 0, len(findings))
			for _, f := range findings {
				out = append(out, fmt.Sprintf("%s %s: %s", f.Class, f.Ref, f.Detail))
			}
			return out, nil
		},
	})
	report = verifierexposure.ApplyFireDrills(report, drills)
	switch {
	case *asJSON:
		if err := writeIndentedJSON(stdout, report); err != nil {
			fmt.Fprintf(stderr, "fak score verifier-exposure: encode json: %v\n", err)
			return 1
		}
	case *asMarkdown:
		fmt.Fprint(stdout, verifierexposure.Markdown(report))
	default:
		fmt.Fprintln(stdout, verifierexposure.Render(report))
	}
	if len(report.InventoryErrors) != 0 || len(report.FireDrillFailures) != 0 {
		return 1
	}
	return 0
}
