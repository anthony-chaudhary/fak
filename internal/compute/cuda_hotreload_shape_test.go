package compute

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestResolveCUDAHotReloadShapeDefaults(t *testing.T) {
	got, err := ResolveCUDAHotReloadShape(nil)
	if err != nil {
		t.Fatalf("nil shape: unexpected error %v", err)
	}
	if want := DefaultCUDAHotReloadShape(); got != want {
		t.Fatalf("nil shape resolved to %+v, want defaults %+v", got, want)
	}
	if got.RMSNormDim != 1024 || got.ElementwiseLen != 4096 || got.GEMVInDim != 256 || got.GEMVOutRows != 32 {
		t.Fatalf("defaults drifted from the bench constants: %+v", got)
	}
}

func TestResolveCUDAHotReloadShapeOverridesAndFillsUnset(t *testing.T) {
	got, err := ResolveCUDAHotReloadShape(&CUDAHotReloadShape{RMSNormDim: 4096, GEMVInDim: 5120, AttnHeads: 32, AttnKVHeads: 8, AttnHeadDim: 128})
	if err != nil {
		t.Fatalf("override shape: unexpected error %v", err)
	}
	if got.RMSNormDim != 4096 || got.GEMVInDim != 5120 || got.AttnHeads != 32 || got.AttnKVHeads != 8 || got.AttnHeadDim != 128 {
		t.Fatalf("overrides not applied: %+v", got)
	}
	if got.RMSNormRows != 4 || got.GEMVOutRows != 32 || got.AttnPositions != 16 {
		t.Fatalf("unset fields did not keep defaults: %+v", got)
	}
}

func TestResolveCUDAHotReloadShapeRejectsInvalid(t *testing.T) {
	cases := []struct {
		name    string
		in      CUDAHotReloadShape
		wantSub string
	}{
		{"negative rows", CUDAHotReloadShape{RMSNormRows: -1}, "rmsnorm_rows must be positive"},
		{"over max", CUDAHotReloadShape{ElementwiseLen: 1 << 21}, "elementwise_len"},
		{"gemv not block multiple", CUDAHotReloadShape{GEMVInDim: 100}, "multiple of 256"},
		{"heads not gqa multiple", CUDAHotReloadShape{AttnHeads: 6, AttnKVHeads: 4}, "multiple of attn_kv_heads"},
		{"elementwise below argmax spike", CUDAHotReloadShape{ElementwiseLen: 1337}, "elementwise_len 1337 must exceed 1337"},
		{"head dim over flash accumulator", CUDAHotReloadShape{AttnHeadDim: 1025}, "attn_head_dim 1025 exceeds max 1024"},
		{"rmsnorm buffer too large", CUDAHotReloadShape{RMSNormRows: 1 << 20, RMSNormDim: 1 << 20}, "rmsnorm_rows*rmsnorm_dim"},
		{"gemv buffer too large", CUDAHotReloadShape{GEMVOutRows: 1 << 20, GEMVInDim: 1 << 10}, "gemv_out_rows*gemv_in_dim"},
		{"attention buffer too large", CUDAHotReloadShape{AttnPositions: 1 << 20, AttnHeads: 64, AttnKVHeads: 64, AttnHeadDim: 1024}, "attn_positions*attn_heads*attn_head_dim"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			in := tc.in
			_, err := ResolveCUDAHotReloadShape(&in)
			if err == nil {
				t.Fatalf("expected error for %+v", tc.in)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("error %q does not contain %q", err.Error(), tc.wantSub)
			}
		})
	}
}

func TestCUDAHotReloadRequestShapeJSON(t *testing.T) {
	var req CUDAHotReloadRequest
	if err := json.Unmarshal([]byte(`{"op":"rmsnorm","shape":{"rmsnorm_dim":2048,"gemv_in_dim":512}}`), &req); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	got, err := ResolveCUDAHotReloadShape(req.Shape)
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if got.RMSNormDim != 2048 || got.GEMVInDim != 512 {
		t.Fatalf("shape JSON not decoded: %+v", got)
	}
}
