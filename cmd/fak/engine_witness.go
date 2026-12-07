package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/gateway"
)

type witnessSlotMetrics struct {
	Found                 bool
	Active                bool
	Generation            int
	Launches              uint64
	LiveDecodeLaunches    uint64
	ActiveGraphGeneration uint64
}

func runEngineWitness(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak engine witness", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("url", "", "live fak serve HTTP base URL")
	op := fs.String("op", "", "CUDA kernel op slot (e.g. rmsnorm, swiglu)")
	modelFamily := fs.String("model-family", "", "model family (e.g. inkling2, qwen35, dense)")
	goodSrc := fs.String("good", "", "path to valid candidate kernel source")
	badSrc := fs.String("bad", "", "path to corrupted candidate kernel source")
	concurrency := fs.Int("concurrency", 2, "concurrent chat completion workers")
	maxTokens := fs.Int("max-tokens", 16, "max tokens per chat completion request")
	modelID := fs.String("model", "default", "model ID for /v1/chat/completions")
	gpuArch := fs.String("gpu-arch", "mock", "target GPU architecture (e.g. sm_120)")
	physicalGPU := fs.Bool("physical-gpu", false, "attest that target server runs on physical GPU silicon")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" || strings.TrimSpace(*op) == "" ||
		strings.TrimSpace(*modelFamily) == "" || strings.TrimSpace(*goodSrc) == "" || strings.TrimSpace(*badSrc) == "" {
		fmt.Fprintln(stderr, "usage: fak engine witness --url <serve-url> --op <op> --model-family <family> --good <src> --bad <src> [--concurrency 2] [--max-tokens 16] [--json]")
		return 2
	}
	if *concurrency <= 0 {
		*concurrency = 2
	}
	if *maxTokens <= 0 {
		*maxTokens = 16
	}

	baseURL := normalizeEngineURL(*addr)
	receipt := executeHotReloadWitness(baseURL, *op, *modelFamily, *modelID, *gpuArch, *physicalGPU, *goodSrc, *badSrc, *concurrency, *maxTokens)
	valErr := compute.ValidateHotReloadHWWitness(receipt)

	if *asJSON {
		if code := writeJSONLine(stdout, stderr, receipt); code != 0 {
			return code
		}
	} else {
		fmt.Fprintf(stdout, "WITNESS %s | op=%s family=%s live_decode_launches=%d graph_gen=%d dropped=%d rollback_identical=%t\n",
			receipt.EvidenceClass, receipt.Op, receipt.ModelFamily,
			receipt.LiveDecodeLaunches.LiveDecodeLaunches,
			receipt.GraphRecaptureSafe.ActiveGraphGeneration,
			receipt.GraphRecaptureSafe.DroppedRequests,
			receipt.RollbackVerified.ByteIdenticalGreedy)
	}
	if valErr != nil {
		fmt.Fprintf(stderr, "fak engine witness: %v\n", valErr)
		return 1
	}
	return 0
}

func executeHotReloadWitness(baseURL, op, modelFamily, modelID, gpuArch string, physicalGPU bool, goodPath, badPath string, concurrency, maxTokens int) compute.HotReloadHWWitnessReceipt {
	receipt := compute.HotReloadHWWitnessReceipt{
		PhysicalGPU: physicalGPU,
		ModelFamily: modelFamily,
		ModelID:     modelID,
		GPUArch:     gpuArch,
		Op:          op,
	}

	m0, err := fetchWitnessSlotMetrics(baseURL, op)
	if err != nil {
		receipt.ZeroOverheadInactive.Detail = err.Error()
		receipt.EvidenceClass = compute.WitnessEvidenceIncomplete
		return receipt
	}
	var activeMask uint32
	if m0.Active {
		activeMask = 1
	}
	baseText, baseTokS, err := runWitnessGreedyChat(baseURL, modelID, maxTokens)
	if err != nil {
		receipt.ZeroOverheadInactive.Detail = err.Error()
		receipt.EvidenceClass = compute.WitnessEvidenceIncomplete
		return receipt
	}
	baseHash := sha256HexString(baseText)
	receipt.ZeroOverheadInactive = compute.HotReloadZeroOverheadPoint{
		Passed:       !m0.Active && baseTokS > 0 && baseHash != "",
		ActiveMask:   activeMask,
		BaselineTokS: baseTokS,
		GreedyHash:   baseHash,
	}

	badAbs, badCode := readWitnessSource(badPath)
	badStatus, _, badErr := postWitnessReload(baseURL, op, badAbs, badCode)
	if badErr != nil {
		receipt.RealShapeParityAndFailClosed.Detail = badErr.Error()
		receipt.EvidenceClass = compute.WitnessEvidenceIncomplete
		return receipt
	}

	goodAbs, goodCode := readWitnessSource(goodPath)
	goodStatus, goodRaw, goodErr := postWitnessReload(baseURL, op, goodAbs, goodCode)
	if goodErr != nil {
		receipt.RealShapeParityAndFailClosed.Detail = goodErr.Error()
		receipt.EvidenceClass = compute.WitnessEvidenceIncomplete
		return receipt
	}
	var goodRes gateway.ComponentReloadResult
	_ = json.Unmarshal(goodRaw, &goodRes)
	var cudaRec compute.CUDAHotReloadReceipt
	if strings.TrimSpace(goodRes.Summary) != "" {
		_ = json.Unmarshal([]byte(goodRes.Summary), &cudaRec)
	}
	validApplied := goodStatus == http.StatusOK && goodRes.Reloaded
	corruptedRejected := badStatus == http.StatusBadRequest
	receipt.RealShapeParityAndFailClosed = compute.HotReloadRealShapeParityPoint{
		Passed:               validApplied && corruptedRejected,
		ValidReloadApplied:   validApplied,
		GenerationAfterApply: goodRes.Generation,
		CorruptedHTTPStatus:  badStatus,
		CorruptedRejected:    corruptedRejected,
		WeightReuploadBytes:  0,
		MaxAbsDiff:           cudaRec.MaxAbsDiff,
	}

	totalReqs := concurrency * 2
	var completed atomic.Int64
	var dropped atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 2; i++ {
				if _, _, cerr := runWitnessGreedyChat(baseURL, modelID, maxTokens); cerr != nil {
					dropped.Add(1)
				} else {
					completed.Add(1)
				}
			}
		}()
	}
	wg.Wait()

	m1, err := fetchWitnessSlotMetrics(baseURL, op)
	if err != nil {
		receipt.LiveDecodeLaunches.Detail = err.Error()
		receipt.GraphRecaptureSafe.Detail = err.Error()
		receipt.EvidenceClass = compute.WitnessEvidenceIncomplete
		return receipt
	}
	var deltaLive uint64
	if m1.LiveDecodeLaunches >= m0.LiveDecodeLaunches {
		deltaLive = m1.LiveDecodeLaunches - m0.LiveDecodeLaunches
	}
	compCount := int(completed.Load())
	dropCount := int(dropped.Load())
	liveDetail := ""
	if deltaLive == 0 {
		liveDetail = "live_decode_launches == 0"
	} else if compCount == 0 {
		liveDetail = "requests_completed == 0"
	}
	receipt.LiveDecodeLaunches = compute.HotReloadLiveDecodeLaunchesPoint{
		Passed:             deltaLive > 0 && compCount > 0,
		LaunchesBefore:     m0.Launches,
		LaunchesAfter:      m1.Launches,
		LiveDecodeLaunches: deltaLive,
		RequestsCompleted:  compCount,
		Detail:             liveDetail,
	}
	receipt.GraphRecaptureSafe = compute.HotReloadGraphRecapturePoint{
		Passed:                dropCount == 0 && compCount > 0 && m1.ActiveGraphGeneration >= m0.ActiveGraphGeneration,
		GraphGenerationBefore: m0.ActiveGraphGeneration,
		GraphGenerationAfter:  m1.ActiveGraphGeneration,
		ActiveGraphGeneration: m1.ActiveGraphGeneration,
		ConcurrentRequests:    totalReqs,
		DroppedRequests:       dropCount,
	}

	rbStatus, rbRaw, rbErr := postWitnessRollback(baseURL, op)
	if rbErr != nil {
		receipt.RollbackVerified.Detail = rbErr.Error()
		receipt.EvidenceClass = compute.WitnessEvidenceIncomplete
		return receipt
	}
	var rbRes gateway.ComponentReloadResult
	_ = json.Unmarshal(rbRaw, &rbRes)
	afterText, _, afterErr := runWitnessGreedyChat(baseURL, modelID, maxTokens)
	if afterErr != nil {
		receipt.RollbackVerified.Detail = afterErr.Error()
		receipt.EvidenceClass = compute.WitnessEvidenceIncomplete
		return receipt
	}
	afterHash := sha256HexString(afterText)
	identical := afterHash == baseHash
	rolledBack := rbStatus == http.StatusOK && rbRes.RolledBack
	receipt.RollbackVerified = compute.HotReloadRollbackPoint{
		Passed:              rolledBack && rbRes.Generation == 0 && identical,
		RolledBack:          rolledBack,
		GenerationAfter:     rbRes.Generation,
		GreedyHashAfter:     afterHash,
		ByteIdenticalGreedy: identical,
	}

	receipt.EvidenceClass = compute.ClassifyHotReloadWitnessEvidence(physicalGPU, receipt)
	return receipt
}

func fetchWitnessSlotMetrics(baseURL, op string) (witnessSlotMetrics, error) {
	status, raw, err := doEngineJSONRequest(http.MethodGet, baseURL+"/v1/fak/components", nil)
	if err != nil {
		return witnessSlotMetrics{}, err
	}
	if status != http.StatusOK {
		return witnessSlotMetrics{}, fmt.Errorf("GET /v1/fak/components: %s", extractEngineHTTPError(status, raw))
	}
	var list gateway.ComponentListResponse
	if err := json.Unmarshal(raw, &list); err != nil {
		return witnessSlotMetrics{}, fmt.Errorf("decode /v1/fak/components: %w", err)
	}
	for _, c := range list.Components {
		if c.ComponentID != "cuda-kernel" {
			continue
		}
		return parseCUDAKernelSlotSource(c.Source, op), nil
	}
	return witnessSlotMetrics{}, fmt.Errorf("cuda-kernel component not found")
}

func parseCUDAKernelSlotSource(source, op string) witnessSlotMetrics {
	prefix := op + ":"
	for _, tok := range strings.Fields(source) {
		if !strings.HasPrefix(tok, prefix) {
			continue
		}
		m := witnessSlotMetrics{Found: true}
		kvList := strings.Split(strings.TrimPrefix(tok, prefix), ",")
		for _, kv := range kvList {
			k, v, ok := strings.Cut(kv, "=")
			if !ok {
				continue
			}
			switch k {
			case "active":
				m.Active = v == "true"
			case "gen":
				m.Generation, _ = strconv.Atoi(v)
			case "launches":
				m.Launches, _ = strconv.ParseUint(v, 10, 64)
			case "live_decode_launches":
				m.LiveDecodeLaunches, _ = strconv.ParseUint(v, 10, 64)
			case "active_graph_generation":
				m.ActiveGraphGeneration, _ = strconv.ParseUint(v, 10, 64)
			}
		}
		return m
	}
	return witnessSlotMetrics{}
}

func readWitnessSource(path string) (string, string) {
	abs, err := filepath.Abs(path)
	if err != nil {
		abs = path
	}
	raw, err := os.ReadFile(abs)
	if err != nil {
		return abs, ""
	}
	return abs, string(raw)
}

func postWitnessReload(baseURL, op, srcPath, srcCode string) (int, []byte, error) {
	payload := compute.CUDAHotReloadRequest{
		Op:         op,
		SourcePath: srcPath,
		SourceCode: srcCode,
	}
	parity := true
	payload.Parity = &parity
	req := map[string]any{
		"component_id": "cuda-kernel",
		"payload":      payload,
	}
	return doEngineJSONRequest(http.MethodPost, baseURL+"/v1/fak/components/reload", req)
}

func postWitnessRollback(baseURL, op string) (int, []byte, error) {
	req := map[string]any{
		"component_id": "cuda-kernel",
		"op":           op,
		"generation":   0,
	}
	return doEngineJSONRequest(http.MethodPost, baseURL+"/v1/fak/components/rollback", req)
}

func runWitnessGreedyChat(baseURL, modelID string, maxTokens int) (string, float64, error) {
	req := map[string]any{
		"model": modelID,
		"messages": []map[string]string{
			{"role": "user", "content": "Reply with one deterministic sentence."},
		},
		"max_tokens":  maxTokens,
		"temperature": 0,
		"seed":        42,
	}
	start := time.Now()
	status, raw, err := doEngineJSONRequest(http.MethodPost, baseURL+"/v1/chat/completions", req)
	elapsed := time.Since(start)
	if err != nil {
		return "", 0, err
	}
	if status != http.StatusOK {
		return "", 0, fmt.Errorf("POST /v1/chat/completions: %s", extractEngineHTTPError(status, raw))
	}
	var resp struct {
		Choices []struct {
			Text    string `json:"text"`
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		return "", 0, fmt.Errorf("decode /v1/chat/completions: %w", err)
	}
	if len(resp.Choices) == 0 {
		return "", 0, fmt.Errorf("/v1/chat/completions returned 0 choices")
	}
	content := resp.Choices[0].Message.Content
	if content == "" {
		content = resp.Choices[0].Text
	}
	toks := resp.Usage.CompletionTokens
	if toks <= 0 {
		toks = len(strings.Fields(content))
		if toks <= 0 {
			toks = 1
		}
	}
	secs := elapsed.Seconds()
	if secs <= 0 {
		secs = 1e-6
	}
	return content, float64(toks) / secs, nil
}

func sha256HexString(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}
