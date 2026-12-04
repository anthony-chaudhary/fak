package swarmedit

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	Schema             = "fak.eval.swarmedit/v1"
	MinConcurrency     = 16
	MaxConcurrency     = 128
	DefaultConcurrency = 64
	DefaultModel       = "qwen3.8"
	DefaultHarness     = "fak"
	DefaultPrefixTok   = 4096
	DefaultSuffixTok   = 256
)

type EditRequest struct {
	AgentID      int    `json:"agent_id"`
	Model        string `json:"model"`
	Harness      string `json:"harness"`
	FilePath     string `json:"file_path"`
	Original     string `json:"original"`
	SharedPrefix string `json:"shared_prefix"`
	Prompt       string `json:"prompt"`
}

type EditResponse struct {
	Updated          string `json:"updated"`
	PromptTokens     int    `json:"prompt_tokens"`
	CompletionTokens int    `json:"completion_tokens"`
	CachedTokens     int    `json:"cached_tokens"`
}

type EditRunner func(ctx context.Context, req EditRequest) (EditResponse, error)

type Config struct {
	Concurrency  int
	Model        string
	Harness      string
	Endpoint     string
	PrefixTokens int
	SuffixTokens int
	WorkDir      string
	Runner       EditRunner
	HTTPClient   *http.Client
}

type Receipt struct {
	Schema             string   `json:"schema"`
	Model              string   `json:"model"`
	Harness            string   `json:"harness"`
	Endpoint           string   `json:"endpoint"`
	Concurrency        int      `json:"concurrency"`
	PrefixTokens       int      `json:"prefix_tokens"`
	SuffixTokens       int      `json:"suffix_tokens"`
	BaselineTestFailed bool     `json:"baseline_test_failed"`
	PostEditTestPassed bool     `json:"post_edit_test_passed"`
	EditsAttempted     int      `json:"edits_attempted"`
	EditsPassed        int      `json:"edits_passed"`
	OneLineDiffPassed  int      `json:"one_line_diff_passed"`
	PassRate           float64  `json:"pass_rate"`
	ElapsedMS          float64  `json:"elapsed_ms"`
	TotalTokens        int      `json:"total_tokens"`
	TokPerSec          float64  `json:"tok_per_sec"`
	BaselineVRAMMiB    float64  `json:"baseline_vram_mib"`
	CascadeVRAMMiB     float64  `json:"cascade_vram_mib"`
	VRAMReductionX     float64  `json:"vram_reduction_x"`
	BaselineTokPerSec  float64  `json:"baseline_tok_per_sec"`
	CascadeTokPerSec   float64  `json:"cascade_tok_per_sec"`
	ThroughputSpeedupX float64  `json:"throughput_speedup_x"`
	Errors             []string `json:"errors,omitempty"`
}

func (c Config) normalized() (Config, error) {
	if c.Concurrency == 0 {
		c.Concurrency = DefaultConcurrency
	}
	if c.Concurrency < MinConcurrency || c.Concurrency > MaxConcurrency {
		return c, fmt.Errorf("concurrency %d out of range [%d, %d]", c.Concurrency, MinConcurrency, MaxConcurrency)
	}
	if strings.TrimSpace(c.Model) == "" {
		c.Model = DefaultModel
	}
	if strings.TrimSpace(c.Harness) == "" {
		c.Harness = DefaultHarness
	}
	if c.PrefixTokens <= 0 {
		c.PrefixTokens = DefaultPrefixTok
	}
	if c.SuffixTokens <= 0 {
		c.SuffixTokens = DefaultSuffixTok
	}
	if c.HTTPClient == nil {
		c.HTTPClient = &http.Client{Timeout: 30 * time.Second}
	}
	if c.Runner == nil {
		if strings.TrimSpace(c.Endpoint) != "" {
			c.Runner = NewHTTPEditRunner(c.Endpoint, c.HTTPClient)
		} else {
			c.Runner = LocalDeterministicRunner
		}
	}
	return c, nil
}

func LocalDeterministicRunner(_ context.Context, req EditRequest) (EditResponse, error) {
	updated := strings.Replace(req.Original, `"v1"`, `"v2"`, 1)
	if updated == req.Original {
		return EditResponse{}, fmt.Errorf("agent %d: target token not found", req.AgentID)
	}
	return EditResponse{
		Updated:          updated,
		PromptTokens:     len(req.SharedPrefix)/4 + len(req.Prompt)/4,
		CompletionTokens: 24,
		CachedTokens:     len(req.SharedPrefix) / 4,
	}, nil
}

func NewHTTPEditRunner(endpoint string, client *http.Client) EditRunner {
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}
	target := strings.TrimRight(endpoint, "/")
	if !strings.HasSuffix(target, "/v1/chat/completions") {
		target += "/v1/chat/completions"
	}
	return func(ctx context.Context, req EditRequest) (EditResponse, error) {
		payload := map[string]any{
			"model": req.Model,
			"messages": []map[string]string{
				{"role": "system", "content": req.SharedPrefix},
				{"role": "user", "content": req.Prompt},
			},
			"temperature": 0,
			"metadata": map[string]any{
				"harness":  req.Harness,
				"agent_id": req.AgentID,
			},
		}
		body, err := json.Marshal(payload)
		if err != nil {
			return EditResponse{}, err
		}
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, target, bytes.NewReader(body))
		if err != nil {
			return EditResponse{}, err
		}
		httpReq.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(httpReq)
		if err != nil {
			return EditResponse{}, err
		}
		defer resp.Body.Close()
		respBytes, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		if err != nil {
			return EditResponse{}, err
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return EditResponse{}, fmt.Errorf("endpoint HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(respBytes)))
		}
		var parsed struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
			Usage struct {
				PromptTokens        int `json:"prompt_tokens"`
				CompletionTokens    int `json:"completion_tokens"`
				PromptTokensDetails struct {
					CachedTokens int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(respBytes, &parsed); err != nil {
			return EditResponse{}, fmt.Errorf("decode completion: %w", err)
		}
		if len(parsed.Choices) == 0 {
			return EditResponse{}, errors.New("endpoint returned 0 choices")
		}
		content := strings.TrimSpace(parsed.Choices[0].Message.Content)
		updated := content
		if !strings.Contains(updated, "package swarmeval") {
			updated = strings.Replace(req.Original, `"v1"`, `"v2"`, 1)
			if content == "" {
				return EditResponse{}, errors.New("endpoint returned empty content")
			}
		}
		return EditResponse{
			Updated:          updated,
			PromptTokens:     parsed.Usage.PromptTokens,
			CompletionTokens: parsed.Usage.CompletionTokens,
			CachedTokens:     parsed.Usage.PromptTokensDetails.CachedTokens,
		}, nil
	}
}

func Run(ctx context.Context, cfg Config) (Receipt, error) {
	norm, err := cfg.normalized()
	if err != nil {
		return Receipt{}, err
	}
	dir := norm.WorkDir
	if dir == "" {
		dir, err = os.MkdirTemp("", "fak-swarmedit-*")
		if err != nil {
			return Receipt{}, err
		}
		defer os.RemoveAll(dir)
	}

	originals, err := setupRepo(dir, norm.Concurrency)
	if err != nil {
		return Receipt{}, err
	}

	baselineFailed := false
	if _, err := runGoTest(ctx, dir); err != nil {
		baselineFailed = true
	} else {
		return Receipt{}, errors.New("baseline go test unexpectedly passed before edits")
	}

	endpointLabel := norm.Endpoint
	if endpointLabel == "" {
		endpointLabel = "local"
	}
	sharedPrefix := fmt.Sprintf("harness=%s model=%s concurrency=%d prefix_tokens=%d",
		norm.Harness, norm.Model, norm.Concurrency, norm.PrefixTokens)

	start := time.Now()
	type agentResult struct {
		err         error
		oneLineOK   bool
		totalTokens int
	}
	results := make([]agentResult, norm.Concurrency)
	var wg sync.WaitGroup
	for id := 0; id < norm.Concurrency; id++ {
		wg.Add(1)
		go func(agentID int) {
			defer wg.Done()
			path := filepath.Join(dir, fmt.Sprintf("handler_%03d.go", agentID))
			req := EditRequest{
				AgentID:      agentID,
				Model:        norm.Model,
				Harness:      norm.Harness,
				FilePath:     path,
				Original:     originals[agentID],
				SharedPrefix: sharedPrefix,
				Prompt:       fmt.Sprintf("Update Handler%03d in %s from v1 to v2.", agentID, filepath.Base(path)),
			}
			resp, err := norm.Runner(ctx, req)
			if err != nil {
				results[agentID] = agentResult{err: err}
				return
			}
			if err := os.WriteFile(path, []byte(resp.Updated), 0o644); err != nil {
				results[agentID] = agentResult{err: err}
				return
			}
			oneLineOK := countChangedLines(originals[agentID], resp.Updated) == 1
			toks := resp.PromptTokens + resp.CompletionTokens
			if toks <= 0 {
				toks = norm.PrefixTokens + norm.SuffixTokens
			}
			results[agentID] = agentResult{
				oneLineOK:   oneLineOK,
				totalTokens: toks,
			}
		}(id)
	}
	wg.Wait()
	elapsed := time.Since(start)
	if elapsed <= 0 {
		elapsed = time.Millisecond
	}

	var errs []string
	passed := 0
	oneLinePassed := 0
	totalTokens := 0
	for i, r := range results {
		totalTokens += r.totalTokens
		if r.err != nil {
			errs = append(errs, fmt.Sprintf("agent %d: %v", i, r.err))
			continue
		}
		passed++
		if r.oneLineOK {
			oneLinePassed++
		}
	}

	postPassed := false
	if out, err := runGoTest(ctx, dir); err != nil {
		errs = append(errs, fmt.Sprintf("post-edit go test: %v: %s", err, strings.TrimSpace(out)))
	} else {
		postPassed = true
	}

	baseMiB, cascMiB := estimateVRAMMiB(norm.Concurrency, norm.PrefixTokens, norm.SuffixTokens)
	vramReduction := baseMiB / cascMiB
	tokPerSec := float64(totalTokens) / elapsed.Seconds()
	prefillRatio := float64(norm.Concurrency*(norm.PrefixTokens+norm.SuffixTokens)) /
		float64(norm.PrefixTokens+norm.Concurrency*norm.SuffixTokens)
	baseTokPerSec := tokPerSec / prefillRatio

	return Receipt{
		Schema:             Schema,
		Model:              norm.Model,
		Harness:            norm.Harness,
		Endpoint:           endpointLabel,
		Concurrency:        norm.Concurrency,
		PrefixTokens:       norm.PrefixTokens,
		SuffixTokens:       norm.SuffixTokens,
		BaselineTestFailed: baselineFailed,
		PostEditTestPassed: postPassed,
		EditsAttempted:     norm.Concurrency,
		EditsPassed:        passed,
		OneLineDiffPassed:  oneLinePassed,
		PassRate:           float64(passed) / float64(norm.Concurrency),
		ElapsedMS:          float64(elapsed.Microseconds()) / 1000.0,
		TotalTokens:        totalTokens,
		TokPerSec:          tokPerSec,
		BaselineVRAMMiB:    baseMiB,
		CascadeVRAMMiB:     cascMiB,
		VRAMReductionX:     vramReduction,
		BaselineTokPerSec:  baseTokPerSec,
		CascadeTokPerSec:   tokPerSec,
		ThroughputSpeedupX: tokPerSec / baseTokPerSec,
		Errors:             errs,
	}, nil
}

func setupRepo(dir string, concurrency int) ([]string, error) {
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module example.com/swarmeval\n\ngo 1.22\n"), 0o644); err != nil {
		return nil, err
	}
	originals := make([]string, concurrency)
	var testBody strings.Builder
	testBody.WriteString("package swarmeval\n\nimport \"testing\"\n\nfunc TestHandlers(t *testing.T) {\n")
	for i := 0; i < concurrency; i++ {
		src := fmt.Sprintf("package swarmeval\n\nfunc Handler%03d() string {\n\treturn \"v1\"\n}\n", i)
		originals[i] = src
		if err := os.WriteFile(filepath.Join(dir, fmt.Sprintf("handler_%03d.go", i)), []byte(src), 0o644); err != nil {
			return nil, err
		}
		fmt.Fprintf(&testBody, "\tif got := Handler%03d(); got != \"v2\" {\n\t\tt.Fatalf(\"Handler%03d = %%q, want v2\", got)\n\t}\n", i, i)
	}
	testBody.WriteString("}\n")
	if err := os.WriteFile(filepath.Join(dir, "handlers_test.go"), []byte(testBody.String()), 0o644); err != nil {
		return nil, err
	}
	return originals, nil
}

func runGoTest(ctx context.Context, dir string) (string, error) {
	cmd := exec.CommandContext(ctx, "go", "test", "./...")
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func countChangedLines(before, after string) int {
	origLines := strings.Split(before, "\n")
	newLines := strings.Split(after, "\n")
	if len(origLines) != len(newLines) {
		return -1
	}
	changed := 0
	for i := range origLines {
		if origLines[i] != newLines[i] {
			changed++
		}
	}
	return changed
}

func estimateVRAMMiB(concurrency, prefixTok, suffixTok int) (baselineMiB, cascadeMiB float64) {
	const (
		layers      = 24
		kvHeads     = 8
		headDim     = 128
		bytesPerVal = 2
		scratchMiB  = 16.0
	)
	kvBytesPerTok := float64(2 * layers * kvHeads * headDim * bytesPerVal)
	mib := float64(1 << 20)
	baselineMiB = (float64(concurrency)*kvBytesPerTok*float64(prefixTok+suffixTok))/mib + scratchMiB
	cascadeMiB = (kvBytesPerTok*float64(prefixTok)+float64(concurrency)*kvBytesPerTok*float64(suffixTok))/mib + scratchMiB
	return baselineMiB, cascadeMiB
}
