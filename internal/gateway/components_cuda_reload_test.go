package gateway

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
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
			for _, field := range []string{"active_graph_generation=", "nvrtc_compile_ms=", "live_decode_launches="} {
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
