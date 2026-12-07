package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestCUDAKernelComponentReloaderSurface(t *testing.T) {
	srv, err := New(Config{EngineID: "mock", ExposeProfile: "headless"})
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	srv.RegisterComponentReloader(NewCUDAKernelComponentReloader())

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/v1/fak/components")
	if err != nil {
		t.Fatalf("GET /v1/fak/components: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/fak/components status=%d, want 200", resp.StatusCode)
	}
	var list ComponentListResponse
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		t.Fatalf("decode components list: %v", err)
	}
	found := false
	for _, c := range list.Components {
		if c.ComponentID == "cuda-kernel" && c.Plane == "hardware" {
			found = true
			if !strings.Contains(c.Source, "rmsnorm:") {
				t.Fatalf("expected rmsnorm slot summary in Source, got %q", c.Source)
			}
			for _, field := range []string{"active_graph_generation=", "nvrtc_compile_ms=", "live_decode_launches=", "witness_scope=", "model_families=", "inkling2", "qwen35"} {
				if !strings.Contains(c.Source, field) {
					t.Fatalf("expected %q in cuda-kernel Source, got %q", field, c.Source)
				}
			}
		}
	}
	if !found {
		t.Fatalf("cuda-kernel component missing from %+v", list.Components)
	}

	badResp, err := http.Post(ts.URL+"/v1/fak/components/reload", "application/json", strings.NewReader(`{"component_id":"cuda-kernel","payload":{}}`))
	if err != nil {
		t.Fatalf("POST /v1/fak/components/reload: %v", err)
	}
	badResp.Body.Close()
	if badResp.StatusCode == http.StatusOK {
		t.Fatalf("expected non-200 when CUDA hot-reload unavailable or payload invalid, got %d", badResp.StatusCode)
	}

	batchResp, err := http.Post(ts.URL+"/v1/fak/components/reload", "application/json", strings.NewReader(`{"component_id":"cuda-kernel","payload":{"op":"rmsnorm","candidates":[{"source_code":"__global__ void k(){}"}]}}`))
	if err != nil {
		t.Fatalf("POST batch /v1/fak/components/reload: %v", err)
	}
	batchResp.Body.Close()
	if batchResp.StatusCode == http.StatusOK {
		t.Fatalf("expected non-200 for batch reload when CUDA hot-reload unavailable, got %d", batchResp.StatusCode)
	}
}

func TestCUDAKernelComponentReloaderRollbackOp(t *testing.T) {
	type call struct {
		op  string
		gen int
	}
	var calls []call

	reloader := &cudaKernelComponentReloader{
		lastOp: "swiglu",
		rollbackFn: func(_ context.Context, op string, gen int) (compute.CUDAHotReloadReceipt, error) {
			calls = append(calls, call{op: op, gen: gen})
			return compute.CUDAHotReloadReceipt{
				Op:             op,
				Symbol:         "builtin_" + op,
				Generation:     gen,
				ArtifactDigest: "sha256:" + op,
				Status:         "rolled_back",
			}, nil
		},
	}

	srv, err := New(Config{EngineID: "mock", ExposeProfile: "headless"})
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	srv.RegisterComponentReloader(reloader)

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	respExplicit, err := http.Post(ts.URL+"/v1/fak/components/rollback", "application/json", strings.NewReader(`{"component_id":"cuda-kernel","op":"rmsnorm","generation":1}`))
	if err != nil {
		t.Fatalf("POST explicit op rollback: %v", err)
	}
	defer respExplicit.Body.Close()
	if respExplicit.StatusCode != http.StatusOK {
		t.Fatalf("explicit op rollback status=%d, want 200", respExplicit.StatusCode)
	}
	var resExplicit ComponentReloadResult
	if err := json.NewDecoder(respExplicit.Body).Decode(&resExplicit); err != nil {
		t.Fatalf("decode explicit op rollback: %v", err)
	}
	if !resExplicit.RolledBack || resExplicit.Generation != 1 || resExplicit.Source != "rmsnorm:builtin_rmsnorm" || resExplicit.Digest != "sha256:rmsnorm" {
		t.Fatalf("unexpected explicit op rollback result: %+v", resExplicit)
	}

	respLegacy, err := http.Post(ts.URL+"/v1/fak/components/rollback", "application/json", strings.NewReader(`{"component_id":"cuda-kernel","generation":2}`))
	if err != nil {
		t.Fatalf("POST legacy rollback: %v", err)
	}
	defer respLegacy.Body.Close()
	if respLegacy.StatusCode != http.StatusOK {
		t.Fatalf("legacy rollback status=%d, want 200", respLegacy.StatusCode)
	}
	var resLegacy ComponentReloadResult
	if err := json.NewDecoder(respLegacy.Body).Decode(&resLegacy); err != nil {
		t.Fatalf("decode legacy rollback: %v", err)
	}
	if !resLegacy.RolledBack || resLegacy.Generation != 2 || resLegacy.Source != "swiglu:builtin_swiglu" || resLegacy.Digest != "sha256:swiglu" {
		t.Fatalf("unexpected legacy rollback result: %+v", resLegacy)
	}

	if len(calls) != 2 || calls[0] != (call{op: "rmsnorm", gen: 1}) || calls[1] != (call{op: "swiglu", gen: 2}) {
		t.Fatalf("unexpected rollback calls: %+v", calls)
	}

	reloader.mu.Lock()
	reloader.lastOp = ""
	reloader.mu.Unlock()

	respDefault, err := http.Post(ts.URL+"/v1/fak/components/rollback", "application/json", strings.NewReader(`{"component_id":"cuda-kernel","generation":0}`))
	if err != nil {
		t.Fatalf("POST default op rollback: %v", err)
	}
	defer respDefault.Body.Close()
	if respDefault.StatusCode != http.StatusOK {
		t.Fatalf("default op rollback status=%d, want 200", respDefault.StatusCode)
	}
	if len(calls) != 3 || calls[2] != (call{op: "rmsnorm", gen: 0}) {
		t.Fatalf("expected default fallback to rmsnorm, got calls=%+v", calls)
	}
}
