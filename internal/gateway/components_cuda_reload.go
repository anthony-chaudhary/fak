package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type cudaKernelComponentReloader struct {
	mu           sync.Mutex
	generation   int
	reloads      int64
	rollbacks    int64
	lastOp       string
	lastStatus   string
	lastReloadAt string
	lastError    string
	rollbackFn   func(context.Context, string, int) (compute.CUDAHotReloadReceipt, error)
}

func NewCUDAKernelComponentReloader() ComponentReloader {
	return &cudaKernelComponentReloader{}
}

func (r *cudaKernelComponentReloader) ID() string    { return "cuda-kernel" }
func (r *cudaKernelComponentReloader) Plane() string { return "hardware" }

func (r *cudaKernelComponentReloader) Status() ComponentReloadStatus {
	avail, slots := compute.CUDAHotReloadStatus()
	parts := make([]string, 0, len(slots))
	for _, s := range slots {
		parts = append(parts, fmt.Sprintf("%s:gen=%d,active=%t,launches=%d,active_graph_generation=%d,nvrtc_compile_ms=%.3f,live_decode_launches=%d,witness_scope=%s,model_families=%s", s.Op, s.Generation, s.Active, s.Launches, s.ActiveGraphGeneration, s.NVRTCCompileMs, s.LiveDecodeLaunches, s.WitnessScope, strings.Join(s.ModelFamilies, "|")))
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	return ComponentReloadStatus{
		ComponentID:  r.ID(),
		Plane:        r.Plane(),
		Configured:   avail,
		Generation:   r.generation,
		Reloads:      r.reloads,
		Rollbacks:    r.rollbacks,
		Source:       strings.Join(parts, " "),
		LastStatus:   r.lastStatus,
		LastReloadAt: r.lastReloadAt,
		LastError:    r.lastError,
	}
}

func (r *cudaKernelComponentReloader) Reload(ctx context.Context, payload json.RawMessage) (ComponentReloadResult, error) {
	if len(strings.TrimSpace(string(payload))) == 0 {
		return ComponentReloadResult{}, errors.New("cuda-kernel reload payload is required")
	}
	var probe struct {
		Candidates json.RawMessage `json:"candidates"`
	}
	if err := json.Unmarshal(payload, &probe); err != nil {
		return ComponentReloadResult{}, fmt.Errorf("invalid cuda-kernel payload: %w", err)
	}
	if len(probe.Candidates) > 0 && string(bytes.TrimSpace(probe.Candidates)) != "null" {
		var batchReq compute.CUDAHotReloadBatchRequest
		if err := json.Unmarshal(payload, &batchReq); err != nil {
			return ComponentReloadResult{}, fmt.Errorf("invalid cuda-kernel batch payload: %w", err)
		}
		batchReceipt, err := compute.HotReloadCUDABatch(ctx, batchReq)
		now := time.Now().UTC().Format(time.RFC3339)

		r.mu.Lock()
		defer r.mu.Unlock()
		r.lastReloadAt = now
		if err != nil {
			r.lastStatus = "rejected"
			r.lastError = err.Error()
			return ComponentReloadResult{}, err
		}

		r.reloads++
		r.generation++
		r.lastOp = batchReceipt.Op
		r.lastStatus = "applied"
		r.lastError = ""
		winSymbol := ""
		winDigest := ""
		if batchReceipt.WinnerIndex >= 0 && batchReceipt.WinnerIndex < len(batchReceipt.Results) {
			winSymbol = batchReceipt.Results[batchReceipt.WinnerIndex].Symbol
			winDigest = batchReceipt.Results[batchReceipt.WinnerIndex].ArtifactDigest
		}
		summaryBytes, _ := json.Marshal(batchReceipt)
		return ComponentReloadResult{
			ComponentID: r.ID(),
			Plane:       r.Plane(),
			Generation:  r.generation,
			Reloaded:    true,
			Source:      batchReceipt.Op + ":" + winSymbol,
			Summary:     string(summaryBytes),
			Digest:      winDigest,
		}, nil
	}

	var req compute.CUDAHotReloadRequest
	if err := json.Unmarshal(payload, &req); err != nil {
		return ComponentReloadResult{}, fmt.Errorf("invalid cuda-kernel payload: %w", err)
	}

	receipt, err := compute.HotReloadCUDAKernel(ctx, req)
	now := time.Now().UTC().Format(time.RFC3339)

	r.mu.Lock()
	defer r.mu.Unlock()
	r.lastReloadAt = now
	if err != nil {
		r.lastStatus = "rejected"
		r.lastError = err.Error()
		return ComponentReloadResult{}, err
	}

	r.reloads++
	r.generation++
	r.lastOp = receipt.Op
	r.lastStatus = "applied"
	r.lastError = ""
	summaryBytes, _ := json.Marshal(receipt)
	return ComponentReloadResult{
		ComponentID: r.ID(),
		Plane:       r.Plane(),
		Generation:  r.generation,
		Reloaded:    true,
		Source:      receipt.Op + ":" + receipt.Symbol,
		Summary:     string(summaryBytes),
		Digest:      receipt.ArtifactDigest,
	}, nil
}

func (r *cudaKernelComponentReloader) Rollback(ctx context.Context, generation int) (ComponentReloadResult, error) {
	return r.RollbackOp(ctx, "", generation)
}

func (r *cudaKernelComponentReloader) RollbackOp(ctx context.Context, op string, generation int) (ComponentReloadResult, error) {
	op = strings.TrimSpace(op)
	r.mu.Lock()
	if op == "" {
		op = r.lastOp
	}
	rollbackFn := r.rollbackFn
	r.mu.Unlock()
	if op == "" {
		op = "rmsnorm"
	}
	if rollbackFn == nil {
		rollbackFn = compute.RollbackCUDAKernel
	}

	receipt, err := rollbackFn(ctx, op, generation)
	now := time.Now().UTC().Format(time.RFC3339)

	r.mu.Lock()
	defer r.mu.Unlock()
	r.lastReloadAt = now
	if err != nil {
		r.lastStatus = "rollback_failed"
		r.lastError = err.Error()
		return ComponentReloadResult{}, err
	}

	r.rollbacks++
	r.generation = receipt.Generation
	r.lastStatus = "rolled_back"
	r.lastError = ""
	summaryBytes, _ := json.Marshal(receipt)
	return ComponentReloadResult{
		ComponentID: r.ID(),
		Plane:       r.Plane(),
		Generation:  receipt.Generation,
		RolledBack:  true,
		Source:      receipt.Op + ":" + receipt.Symbol,
		Summary:     string(summaryBytes),
		Digest:      receipt.ArtifactDigest,
	}, nil
}
