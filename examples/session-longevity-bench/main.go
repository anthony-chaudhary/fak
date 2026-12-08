package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
)

type ArmSummary struct {
	Arm                      string  `json:"arm"`
	TranscriptPath           string  `json:"transcript_path"`
	TranscriptSHA256         string  `json:"transcript_sha256"`
	CompletedTurns           int     `json:"completed_turns"`
	TurnsToExhaustion        *int    `json:"turns_to_exhaustion"`
	InputTokens              int64   `json:"input_tokens"`
	CacheReadInputTokens     int64   `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int64   `json:"cache_creation_input_tokens"`
	CacheReadRatio           float64 `json:"cache_read_ratio"`
	UnparsedLines            int     `json:"unparsed_lines"`
}

type ComparisonReport struct {
	Schema string     `json:"schema"`
	Bare   ArmSummary `json:"bare"`
	Fak    ArmSummary `json:"fak"`
}

type transcriptLine struct {
	Type    string `json:"type"`
	Stop    string `json:"stop_reason"`
	Message struct {
		ID         string `json:"id"`
		StopReason string `json:"stop_reason"`
		Usage      struct {
			InputTokens              int64 `json:"input_tokens"`
			CacheReadInputTokens     int64 `json:"cache_read_input_tokens"`
			CacheCreationInputTokens int64 `json:"cache_creation_input_tokens"`
		} `json:"usage"`
	} `json:"message"`
	Usage struct {
		InputTokens              int64 `json:"input_tokens"`
		CacheReadInputTokens     int64 `json:"cache_read_input_tokens"`
		CacheCreationInputTokens int64 `json:"cache_creation_input_tokens"`
	} `json:"usage"`
}

func summarizeTranscript(arm, path string) (ArmSummary, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return ArmSummary{}, err
	}
	sum := sha256.Sum256(raw)
	out := ArmSummary{
		Arm:              arm,
		TranscriptPath:   path,
		TranscriptSHA256: hex.EncodeToString(sum[:]),
	}
	// stream-json repeats message.id and usage per content block; the result line holds session totals.
	seenMessages := map[string]bool{}
	sc := bufio.NewScanner(strings.NewReader(string(raw)))
	sc.Buffer(make([]byte, 0, 64*1024), 8*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var ev transcriptLine
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			out.UnparsedLines++
			continue
		}
		if ev.Type == "result" {
			continue
		}
		duplicate := ev.Message.ID != "" && seenMessages[ev.Message.ID]
		if ev.Message.ID != "" {
			seenMessages[ev.Message.ID] = true
		}
		in := ev.Message.Usage.InputTokens + ev.Usage.InputTokens
		cr := ev.Message.Usage.CacheReadInputTokens + ev.Usage.CacheReadInputTokens
		cc := ev.Message.Usage.CacheCreationInputTokens + ev.Usage.CacheCreationInputTokens
		if !duplicate && (ev.Type == "assistant" || in > 0 || cr > 0 || cc > 0) {
			out.CompletedTurns++
			out.InputTokens += in
			out.CacheReadInputTokens += cr
			out.CacheCreationInputTokens += cc
		}
		stop := ev.Message.StopReason
		if stop == "" {
			stop = ev.Stop
		}
		if (stop == "model_context_window_exceeded" || stop == "context_length_exceeded") && out.TurnsToExhaustion == nil {
			turn := out.CompletedTurns
			out.TurnsToExhaustion = &turn
		}
	}
	if err := sc.Err(); err != nil {
		return ArmSummary{}, err
	}
	denom := out.InputTokens + out.CacheReadInputTokens + out.CacheCreationInputTokens
	if denom > 0 {
		out.CacheReadRatio = float64(out.CacheReadInputTokens) / float64(denom)
	}
	return out, nil
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("session-longevity-bench", flag.ContinueOnError)
	fs.SetOutput(stderr)
	compare := fs.Bool("compare", false, "compare two captured JSONL transcripts")
	barePath := fs.String("bare", "", "path to bare claude JSONL transcript")
	fakPath := fs.String("fak", "", "path to fak guard -- claude JSONL transcript")
	jsonOut := fs.Bool("json", false, "emit JSON report")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if !*compare {
		fmt.Fprintln(stdout, "Paired benchmark commands (run on identical prompt, repo commit, model, and tools):")
		fmt.Fprintln(stdout, "  1. bare arm: claude -p \"$(cat prompt.txt)\" --output-format stream-json --verbose > bare.jsonl")
		fmt.Fprintln(stdout, "  2. fak  arm: fak guard --compact-history-budget 48000 -- claude -p \"$(cat prompt.txt)\" --output-format stream-json --verbose > fak.jsonl")
		fmt.Fprintln(stdout, "  3. compare:  go run ./examples/session-longevity-bench --compare --bare bare.jsonl --fak fak.jsonl")
		return 0
	}
	if *barePath == "" || *fakPath == "" {
		fmt.Fprintln(stderr, "--compare requires both --bare and --fak transcript paths")
		return 2
	}
	bare, err := summarizeTranscript("bare", *barePath)
	if err != nil {
		fmt.Fprintf(stderr, "bare transcript: %v\n", err)
		return 1
	}
	fak, err := summarizeTranscript("fak", *fakPath)
	if err != nil {
		fmt.Fprintf(stderr, "fak transcript: %v\n", err)
		return 1
	}
	rep := ComparisonReport{
		Schema: "fak-lightgap-session-longevity/1",
		Bare:   bare,
		Fak:    fak,
	}
	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(rep)
		return 0
	}
	fmt.Fprintf(stdout, "%-6s  turns=%-4d  exhausted=%-4s  cache_read=%-8d  cache_read_ratio=%.3f\n",
		"bare", bare.CompletedTurns, formatExhaustion(bare.TurnsToExhaustion), bare.CacheReadInputTokens, bare.CacheReadRatio)
	fmt.Fprintf(stdout, "%-6s  turns=%-4d  exhausted=%-4s  cache_read=%-8d  cache_read_ratio=%.3f\n",
		"fak", fak.CompletedTurns, formatExhaustion(fak.TurnsToExhaustion), fak.CacheReadInputTokens, fak.CacheReadRatio)
	return 0
}

func formatExhaustion(v *int) string {
	if v == nil {
		return "none"
	}
	return fmt.Sprintf("%d", *v)
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}
