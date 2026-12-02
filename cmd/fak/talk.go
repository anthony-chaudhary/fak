package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/openaibase"
)

type outcomeEntry struct {
	ID          string `json:"id"`
	Goal        string `json:"goal"`
	Status      string `json:"status"` // "open" | "verified" | "failed"
	WitnessCmd  string `json:"witness_cmd,omitempty"`
	WitnessExit int    `json:"witness_exit"`
	Turns       int    `json:"turns"`
	Summary     string `json:"summary,omitempty"`
	CreatedAt   string `json:"created_at"`
	UpdatedAt   string `json:"updated_at"`
}

func defaultTalkLedgerPath() string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return filepath.Join(".", ".fak", "talk-outcomes.jsonl")
	}
	return filepath.Join(home, ".fak", "talk-outcomes.jsonl")
}

func loadOutcomeLedger(path string) ([]outcomeEntry, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []outcomeEntry
	sc := bufio.NewScanner(bytes.NewReader(b))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var e outcomeEntry
		if err := json.Unmarshal([]byte(line), &e); err == nil {
			out = append(out, e)
		}
	}
	return out, sc.Err()
}

func appendOutcomeLedger(path string, e outcomeEntry) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	b, err := json.Marshal(e)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.Write(append(b, '\n'))
	return err
}

func runTalkWitness(ctx context.Context, cmdStr string) (int, string) {
	var cmd *exec.Cmd
	if runtime.GOOS == "windows" {
		cmd = exec.CommandContext(ctx, "powershell", "-NoProfile", "-Command", cmdStr)
	} else {
		cmd = exec.CommandContext(ctx, "sh", "-c", cmdStr)
	}
	out, err := cmd.CombinedOutput()
	if err == nil {
		return 0, string(out)
	}
	if ee, ok := err.(*exec.ExitError); ok {
		return ee.ExitCode(), string(out)
	}
	return 1, err.Error() + "\n" + string(out)
}

type talkChatMsg struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

func callTalkCompletion(ctx context.Context, client *http.Client, endpoint, apiKey, model string, msgs []talkChatMsg) (string, error) {
	url, err := openaibase.Endpoint(endpoint, "chat/completions")
	if err != nil {
		return "", err
	}
	reqBody, err := json.Marshal(map[string]any{
		"model":    model,
		"messages": msgs,
	})
	if err != nil {
		return "", err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(reqBody))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("upstream HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return "", fmt.Errorf("decode completion: %w", err)
	}
	if len(parsed.Choices) == 0 {
		return "", fmt.Errorf("empty choices from %s", url)
	}
	return strings.TrimSpace(parsed.Choices[0].Message.Content), nil
}

func cmdTalk(args []string) {
	os.Exit(runTalk(args, os.Stdin, os.Stdout, os.Stderr))
}

func runTalk(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("talk", flag.ContinueOnError)
	fs.SetOutput(stderr)
	task := fs.String("task", "", "one-shot task/message; omit for plain-text interactive chat")
	witness := fs.String("witness", "", "external deterministic command that must exit 0 before marking outcome verified")
	ledgerPath := fs.String("ledger", defaultTalkLedgerPath(), "durable JSONL outcome ledger path")
	cfgPath := fs.String("config", defaultOfftakeConfigPath(), "hosted offtake credentials JSON path")
	endpointFlag := fs.String("endpoint", "", "override hosted endpoint URL")
	keyEnv := fs.String("key-env", "", "override API key env var")
	modelFlag := fs.String("model", "", "override model id (default from config, else auto)")
	maxRetries := fs.Int("max-retries", 1, "max witness-feedback retries on failure")
	resume := fs.Bool("resume", true, "include open outcomes from ledger in context")
	asJSON := fs.Bool("json", false, "emit JSON outcome receipt")

	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}

	cfg, _ := loadOfftakeConfig(*cfgPath)
	endpoint := strings.TrimSpace(*endpointFlag)
	if endpoint == "" {
		endpoint = cfg.Endpoint
	}
	if endpoint == "" {
		endpoint = defaultOfftakeEndpoint
	}
	model := strings.TrimSpace(*modelFlag)
	if model == "" {
		model = cfg.Model
	}
	if model == "" {
		model = defaultOfftakeModel
	}
	apiKey := cfg.APIKey
	if envName := strings.TrimSpace(*keyEnv); envName != "" {
		apiKey = strings.TrimSpace(os.Getenv(envName))
	} else if apiKey == "" {
		apiKey = strings.TrimSpace(os.Getenv("FAK_API_KEY"))
	}

	sysPrompt := "You are a senior local coding teammate. Reply concisely in plain text; never claim done without passing the external witness."
	if *resume {
		if entries, err := loadOutcomeLedger(*ledgerPath); err == nil {
			var open []string
			for _, e := range entries {
				if e.Status == "open" {
					open = append(open, fmt.Sprintf("- %s: %s", e.ID, e.Goal))
				}
			}
			if len(open) > 0 {
				sysPrompt += "\nOpen outcomes from prior sessions:\n" + strings.Join(open, "\n")
			}
		}
	}

	client := &http.Client{Timeout: 2 * time.Minute}
	ctx := context.Background()

	runTurn := func(prompt string) int {
		msgs := []talkChatMsg{
			{Role: "system", Content: sysPrompt},
			{Role: "user", Content: prompt},
		}
		now := time.Now().UTC()
		entry := outcomeEntry{
			ID:         fmt.Sprintf("out_%d", now.UnixNano()),
			Goal:       prompt,
			Status:     "open",
			WitnessCmd: strings.TrimSpace(*witness),
			CreatedAt:  now.Format(time.RFC3339),
			UpdatedAt:  now.Format(time.RFC3339),
		}

		var reply string
		attempts := 1 + max(0, *maxRetries)
		if entry.WitnessCmd == "" {
			attempts = 1
		}
		for attempt := 0; attempt < attempts; attempt++ {
			entry.Turns++
			r, err := callTalkCompletion(ctx, client, endpoint, apiKey, model, msgs)
			if err != nil {
				entry.Status = "failed"
				entry.Summary = err.Error()
				entry.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
				_ = appendOutcomeLedger(*ledgerPath, entry)
				fmt.Fprintf(stderr, "fak talk: %v\n", err)
				return 1
			}
			reply = r
			msgs = append(msgs, talkChatMsg{Role: "assistant", Content: reply})

			if entry.WitnessCmd == "" {
				entry.Status = "verified"
				entry.WitnessExit = 0
				entry.Summary = reply
				entry.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
				_ = appendOutcomeLedger(*ledgerPath, entry)
				if *asJSON {
					_ = json.NewEncoder(stdout).Encode(entry)
				} else {
					fmt.Fprintln(stdout, reply)
				}
				return 0
			}

			wCode, wOut := runTalkWitness(ctx, entry.WitnessCmd)
			entry.WitnessExit = wCode
			if wCode == 0 {
				entry.Status = "verified"
				entry.Summary = reply
				entry.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
				_ = appendOutcomeLedger(*ledgerPath, entry)
				if *asJSON {
					_ = json.NewEncoder(stdout).Encode(entry)
				} else {
					fmt.Fprintln(stdout, reply)
				}
				return 0
			}
			msgs = append(msgs, talkChatMsg{
				Role:    "user",
				Content: fmt.Sprintf("Witness %q failed (exit %d):\n%s\nFix and retry.", entry.WitnessCmd, wCode, strings.TrimSpace(wOut)),
			})
		}

		// Witness still failed: keep status "open" in durable ledger; never mark verified.
		entry.Status = "open"
		entry.Summary = reply
		entry.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
		_ = appendOutcomeLedger(*ledgerPath, entry)
		if *asJSON {
			_ = json.NewEncoder(stdout).Encode(entry)
		}
		fmt.Fprintf(stderr, "fak talk: witness %q failed (exit %d); outcome left open in %s\n", entry.WitnessCmd, entry.WitnessExit, *ledgerPath)
		return 1
	}

	if strings.TrimSpace(*task) != "" {
		return runTurn(strings.TrimSpace(*task))
	}

	// Plain-text zero-UI interactive chat loop (stdin -> stdout).
	sc := bufio.NewScanner(stdin)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		if line == "exit" || line == "quit" {
			return 0
		}
		_ = runTurn(line)
	}
	return 0
}
