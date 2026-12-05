package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/trajectory"
)

func runTrajectoryAttention(stdin io.Reader, stdout, stderr io.Writer, args []string) int {
	flags := flag.NewFlagSet("fak trajectory attention", flag.ContinueOnError)
	flags.SetOutput(stderr)
	auditPath := flags.String("audit-jsonl", "", "path to fak-trajectory-audit/1 JSONL (or '-' for stdin)")
	baselinePath := flags.String("baseline-jsonl", "", "optional prior fak-trajectory-audit/1 JSONL for OOV/surprise baseline")
	top := flags.Int("top", 10, "maximum briefing items to emit")
	budgetMinutes := flags.Float64("budget-minutes", 15.0, "human reading budget in minutes")
	asJSON := flags.Bool("json", false, "emit AttentionReport as JSON")
	markdownPath := flags.String("md", "", "optional path to write markdown briefing")
	if code, ok := parseFlagsOrHelp(flags, args); !ok {
		return code
	}
	if len(flags.Args()) != 0 {
		fmt.Fprintf(stderr, "fak trajectory attention: unexpected arguments: %s\n", strings.Join(flags.Args(), " "))
		return 2
	}
	if strings.TrimSpace(*auditPath) == "" {
		fmt.Fprintln(stderr, "fak trajectory attention: --audit-jsonl is required")
		return 2
	}

	rows, intMap, err := loadAttentionAuditInput(strings.TrimSpace(*auditPath), stdin)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}

	var baseRows []trajectory.AuditTranscriptRow
	var baseInt map[string][]trajectory.IntegrityFinding
	if strings.TrimSpace(*baselinePath) != "" {
		baseRows, baseInt, err = loadAttentionAuditInput(strings.TrimSpace(*baselinePath), stdin)
		if err != nil {
			fmt.Fprintln(stderr, err)
			return 1
		}
	}

	rep := trajectory.ScoreThreadAttention(rows, intMap, trajectory.AttentionOptions{
		Baseline:          baseRows,
		BaselineIntegrity: baseInt,
		Top:               *top,
		BudgetMinutes:     *budgetMinutes,
	})

	md := trajectory.RenderAttentionMarkdown(rep)
	if strings.TrimSpace(*markdownPath) != "" {
		if err := writeTrajectoryAuditFile(strings.TrimSpace(*markdownPath), func(w io.Writer) error {
			_, writeErr := io.WriteString(w, md)
			return writeErr
		}); err != nil {
			fmt.Fprintln(stderr, err)
			return 1
		}
	}

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(rep); err != nil {
			fmt.Fprintf(stderr, "fak trajectory attention: encode: %v\n", err)
			return 1
		}
		return 0
	}

	_, _ = io.WriteString(stdout, md)
	return 0
}

func loadAttentionAuditInput(path string, stdin io.Reader) ([]trajectory.AuditTranscriptRow, map[string][]trajectory.IntegrityFinding, error) {
	if path == "-" {
		return trajectory.ReadAuditTranscripts(stdin)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, fmt.Errorf("trajectory attention: open %s: %w", path, err)
	}
	defer f.Close()
	return trajectory.ReadAuditTranscripts(f)
}
