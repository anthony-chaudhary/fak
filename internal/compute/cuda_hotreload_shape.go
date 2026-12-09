package compute

import (
	"fmt"
)

type CUDAHotReloadShape struct {
	RMSNormRows    int `json:"rmsnorm_rows,omitempty"`
	RMSNormDim     int `json:"rmsnorm_dim,omitempty"`
	ElementwiseLen int `json:"elementwise_len,omitempty"`
	GEMVInDim      int `json:"gemv_in_dim,omitempty"`
	GEMVOutRows    int `json:"gemv_out_rows,omitempty"`
	AttnPositions  int `json:"attn_positions,omitempty"`
	AttnHeads      int `json:"attn_heads,omitempty"`
	AttnKVHeads    int `json:"attn_kv_heads,omitempty"`
	AttnHeadDim    int `json:"attn_head_dim,omitempty"`
}

const (
	cudaHRShapeMaxDim       = 1 << 20
	cudaHRShapeBlock        = 256
	cudaHRShapeArgmaxSpike  = 1337
	cudaHRShapeMaxHeadDim   = 1024
	cudaHRShapeMaxBufferLen = 1 << 26
)

func DefaultCUDAHotReloadShape() CUDAHotReloadShape {
	return CUDAHotReloadShape{
		RMSNormRows:    4,
		RMSNormDim:     1024,
		ElementwiseLen: 4096,
		GEMVInDim:      256,
		GEMVOutRows:    32,
		AttnPositions:  16,
		AttnHeads:      4,
		AttnKVHeads:    2,
		AttnHeadDim:    64,
	}
}

func ResolveCUDAHotReloadShape(in *CUDAHotReloadShape) (CUDAHotReloadShape, error) {
	out := DefaultCUDAHotReloadShape()
	if in != nil {
		fill := func(dst *int, v int) {
			if v != 0 {
				*dst = v
			}
		}
		fill(&out.RMSNormRows, in.RMSNormRows)
		fill(&out.RMSNormDim, in.RMSNormDim)
		fill(&out.ElementwiseLen, in.ElementwiseLen)
		fill(&out.GEMVInDim, in.GEMVInDim)
		fill(&out.GEMVOutRows, in.GEMVOutRows)
		fill(&out.AttnPositions, in.AttnPositions)
		fill(&out.AttnHeads, in.AttnHeads)
		fill(&out.AttnKVHeads, in.AttnKVHeads)
		fill(&out.AttnHeadDim, in.AttnHeadDim)
	}
	if err := out.Validate(); err != nil {
		return CUDAHotReloadShape{}, err
	}
	return out, nil
}

func (s CUDAHotReloadShape) Validate() error {
	dims := []struct {
		name string
		v    int
	}{
		{"rmsnorm_rows", s.RMSNormRows},
		{"rmsnorm_dim", s.RMSNormDim},
		{"elementwise_len", s.ElementwiseLen},
		{"gemv_in_dim", s.GEMVInDim},
		{"gemv_out_rows", s.GEMVOutRows},
		{"attn_positions", s.AttnPositions},
		{"attn_heads", s.AttnHeads},
		{"attn_kv_heads", s.AttnKVHeads},
		{"attn_head_dim", s.AttnHeadDim},
	}
	for _, d := range dims {
		if d.v <= 0 {
			return fmt.Errorf("cuda hot reload shape: %s must be positive, got %d", d.name, d.v)
		}
		if d.v > cudaHRShapeMaxDim {
			return fmt.Errorf("cuda hot reload shape: %s %d exceeds max %d", d.name, d.v, cudaHRShapeMaxDim)
		}
	}
	if s.GEMVInDim%cudaHRShapeBlock != 0 {
		return fmt.Errorf("cuda hot reload shape: gemv_in_dim %d must be a multiple of %d", s.GEMVInDim, cudaHRShapeBlock)
	}
	if s.AttnHeads%s.AttnKVHeads != 0 {
		return fmt.Errorf("cuda hot reload shape: attn_heads %d must be a multiple of attn_kv_heads %d", s.AttnHeads, s.AttnKVHeads)
	}
	if s.ElementwiseLen <= cudaHRShapeArgmaxSpike {
		return fmt.Errorf("cuda hot reload shape: elementwise_len %d must exceed %d", s.ElementwiseLen, cudaHRShapeArgmaxSpike)
	}
	if s.AttnHeadDim > cudaHRShapeMaxHeadDim {
		return fmt.Errorf("cuda hot reload shape: attn_head_dim %d exceeds max %d", s.AttnHeadDim, cudaHRShapeMaxHeadDim)
	}
	buffers := []struct {
		name string
		n    int64
	}{
		{"rmsnorm_rows*rmsnorm_dim", int64(s.RMSNormRows) * int64(s.RMSNormDim)},
		{"gemv_out_rows*gemv_in_dim", int64(s.GEMVOutRows) * int64(s.GEMVInDim)},
		{"attn_positions*attn_heads*attn_head_dim", int64(s.AttnPositions) * int64(s.AttnHeads) * int64(s.AttnHeadDim)},
		{"attn_positions*attn_kv_heads*attn_head_dim", int64(s.AttnPositions) * int64(s.AttnKVHeads) * int64(s.AttnHeadDim)},
	}
	for _, b := range buffers {
		if b.n > cudaHRShapeMaxBufferLen {
			return fmt.Errorf("cuda hot reload shape: %s = %d exceeds max %d elements", b.name, b.n, cudaHRShapeMaxBufferLen)
		}
	}
	return nil
}
