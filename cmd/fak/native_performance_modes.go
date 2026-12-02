package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/nativeperf"
)

const nativePerformanceVisionGateRequestSchema = "fak-native-performance-vision-gate-request/v1"

type nativePerformanceVisionGateRequest struct {
	Schema     string                          `json:"schema"`
	Vision     nativeperf.VisionQualityRequest `json:"vision"`
	L2Evidence string                          `json:"l2_evidence"`
}

type nativePerformanceVisionGateResult struct {
	Schema        string                          `json:"schema"`
	EvidenceScope string                          `json:"evidence_scope"`
	ModelExecuted bool                            `json:"model_executed"`
	Vision        nativeperf.VisionQualityReceipt `json:"vision"`
}

func runNativePerformanceGate(stdout, stderr io.Writer, path string) int {
	data, err := os.ReadFile(path)
	if err != nil {
		fmt.Fprintf(stderr, "fak native-performance: read gate request: %v\n", err)
		return 1
	}
	var header struct {
		Schema string `json:"schema"`
	}
	if json.NewDecoder(strings.NewReader(string(data))).Decode(&header) == nil && header.Schema == nativePerformanceVisionGateRequestSchema {
		return runNativePerformanceVisionGate(stdout, stderr, path, data)
	}
	var request nativeperf.GateRequest
	decoder := json.NewDecoder(strings.NewReader(string(data)))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&request); err != nil {
		fmt.Fprintf(stderr, "fak native-performance: decode gate request: %v\n", err)
		return 1
	}
	verdict, err := nativeperf.Gate(request)
	if err != nil {
		fmt.Fprintf(stderr, "fak native-performance: gate: %v\n", err)
		return 1
	}
	if code := encodeNativePerformanceJSON(stdout, stderr, verdict); code != 0 {
		return code
	}
	if verdict.Classification == nativeperf.GateRegression {
		return 3
	}
	return 0
}

func runNativePerformanceVisionGate(stdout, stderr io.Writer, requestPath string, data []byte) int {
	var request nativePerformanceVisionGateRequest
	if err := decodeNativePerformanceVisionJSON(data, &request); err != nil {
		fmt.Fprintf(stderr, "fak native-performance: decode vision gate request: %v\n", err)
		return 1
	}
	if request.Schema != nativePerformanceVisionGateRequestSchema {
		fmt.Fprintf(stderr, "fak native-performance: vision gate schema must be %q\n", nativePerformanceVisionGateRequestSchema)
		return 1
	}
	baseDir := filepath.Dir(requestPath)
	manifestPath, err := resolveNativePerformanceVisionPath(baseDir, request.Vision.ManifestPath)
	if err != nil {
		fmt.Fprintf(stderr, "fak native-performance: vision manifest path: %v\n", err)
		return 1
	}
	if err := validateNativePerformanceVisionRelativePath(request.L2Evidence); err != nil {
		fmt.Fprintf(stderr, "fak native-performance: vision l2_evidence path: %v\n", err)
		return 1
	}
	request.Vision.ManifestPath = manifestPath
	receipt, qualifyErr := nativeperf.QualifyVisionQuantization(context.Background(), request.Vision, func(context.Context) (nativeperf.VisionL2Metrics, error) {
		l2Path, err := resolveNativePerformanceVisionPath(baseDir, request.L2Evidence)
		if err != nil {
			return nativeperf.VisionL2Metrics{}, fmt.Errorf("resolve l2_evidence: %w", err)
		}
		raw, err := os.ReadFile(l2Path)
		if err != nil {
			return nativeperf.VisionL2Metrics{}, fmt.Errorf("read l2_evidence: %w", err)
		}
		var metrics nativeperf.VisionL2Metrics
		if err := decodeNativePerformanceVisionJSON(raw, &metrics); err != nil {
			return nativeperf.VisionL2Metrics{}, fmt.Errorf("decode l2_evidence: %w", err)
		}
		return metrics, nil
	})
	result := nativePerformanceVisionGateResult{Schema: "fak-native-performance-vision-gate-result/v1", EvidenceScope: "supplied-files", Vision: receipt}
	if code := encodeNativePerformanceJSON(stdout, stderr, result); code != 0 {
		return code
	}
	if qualifyErr == nil {
		return 0
	}
	fmt.Fprintf(stderr, "fak native-performance: vision gate: %v\n", qualifyErr)
	var typed *nativeperf.VisionQualityError
	if errors.As(qualifyErr, &typed) && typed.Refusal.Code == "l1_below_threshold" {
		return 3
	}
	return 1
}

func decodeNativePerformanceVisionJSON(raw []byte, output any) error {
	decoder := json.NewDecoder(strings.NewReader(string(raw)))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(output); err != nil {
		return err
	}
	var trailing json.RawMessage
	if err := decoder.Decode(&trailing); err != io.EOF {
		if err == nil {
			return errors.New("multiple JSON values")
		}
		return err
	}
	return nil
}

func validateNativePerformanceVisionRelativePath(relative string) error {
	if strings.TrimSpace(relative) == "" {
		return errors.New("path is required")
	}
	if filepath.IsAbs(relative) || filepath.VolumeName(relative) != "" {
		return errors.New("path must be relative to the gate request")
	}
	clean := filepath.Clean(relative)
	if clean == "." || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return errors.New("path escapes the gate request directory")
	}
	return nil
}

func resolveNativePerformanceVisionPath(baseDir, relative string) (string, error) {
	if err := validateNativePerformanceVisionRelativePath(relative); err != nil {
		return "", err
	}
	base, err := filepath.Abs(baseDir)
	if err != nil {
		return "", err
	}
	base, err = filepath.EvalSymlinks(base)
	if err != nil {
		return "", err
	}
	target, err := filepath.EvalSymlinks(filepath.Join(base, filepath.Clean(relative)))
	if err != nil {
		return "", err
	}
	within, err := filepath.Rel(base, target)
	if err != nil {
		return "", err
	}
	if within == ".." || strings.HasPrefix(within, ".."+string(filepath.Separator)) || filepath.IsAbs(within) {
		return "", errors.New("resolved path escapes the gate request directory")
	}
	return target, nil
}

func runNativePerformanceProfile(stdout, stderr io.Writer, graph nativeperf.Graph, path string, next bool) int {
	data, err := os.ReadFile(path)
	if err != nil {
		fmt.Fprintf(stderr, "fak native-performance: read profile: %v\n", err)
		return 1
	}
	profile, err := nativeperf.DecodeProfile(data)
	if err != nil {
		fmt.Fprintf(stderr, "fak native-performance: %v\n", err)
		return 1
	}
	if next {
		lever, classification, err := nativeperf.NextLeverFromProfile(graph, profile)
		if err != nil {
			fmt.Fprintf(stderr, "fak native-performance: profile next: %v\n", err)
			return 1
		}
		return encodeNativePerformanceJSON(stdout, stderr, struct {
			Classification nativeperf.BottleneckClassification `json:"classification"`
			Lever          nativeperf.Lever                    `json:"lever"`
			Override       *nativeperf.SelectionOverride       `json:"selection_override,omitempty"`
		}{classification, *lever, profile.Override})
	}
	classification, err := nativeperf.ClassifyProfile(graph, profile)
	if err != nil {
		fmt.Fprintf(stderr, "fak native-performance: classify profile: %v\n", err)
		return 1
	}
	return encodeNativePerformanceJSON(stdout, stderr, classification)
}

func runNativePerformanceCompare(stdout, stderr io.Writer, graph nativeperf.Graph, baselinePath, candidatePath string) int {
	baselineData, err := os.ReadFile(baselinePath)
	if err != nil {
		fmt.Fprintf(stderr, "fak native-performance: read baseline: %v\n", err)
		return 1
	}
	candidateData, err := os.ReadFile(candidatePath)
	if err != nil {
		fmt.Fprintf(stderr, "fak native-performance: read candidate: %v\n", err)
		return 1
	}
	baseline, err := nativeperf.DecodeReceipt(baselineData)
	if err != nil {
		fmt.Fprintf(stderr, "fak native-performance: %v\n", err)
		return 1
	}
	candidate, err := nativeperf.DecodeReceipt(candidateData)
	if err != nil {
		fmt.Fprintf(stderr, "fak native-performance: %v\n", err)
		return 1
	}
	comparison, err := nativeperf.CompareReceipts(graph, baseline, candidate)
	if err != nil {
		fmt.Fprintf(stderr, "fak native-performance: compare: %v\n", err)
		return 1
	}
	return encodeNativePerformanceJSON(stdout, stderr, comparison)
}
