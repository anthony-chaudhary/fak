package ggufload

import (
	"fmt"
	"strings"
)

// ServeKVDType is the resident global KV-cache dtype selected for model serving.
type ServeKVDType uint8

const (
	ServeKVF32 ServeKVDType = iota
	ServeKVF16
	ServeKVQ8_0
	ServeKVFP8
	ServeKVNVFP4
	ServeKVAsym
	ServeKVK2V1
	ServeKVQ4_0
)

// String returns the canonical KV dtype selector token for d.
func (d ServeKVDType) String() string {
	switch d {
	case ServeKVF16:
		return "f16"
	case ServeKVQ8_0:
		return "q8_0"
	case ServeKVFP8:
		return "fp8"
	case ServeKVNVFP4:
		return "nvfp4"
	case ServeKVAsym:
		return "fp8k_nvfp4v"
	case ServeKVK2V1:
		return "k2v1"
	case ServeKVQ4_0:
		return "q4_0"
	default:
		return "f32"
	}
}

func (d ServeKVDType) BytesPerElement() float64 {
	switch d {
	case ServeKVF16:
		return 2.0
	case ServeKVQ8_0:
		return 36.0 / 32.0
	case ServeKVQ4_0:
		return 24.0 / 32.0
	case ServeKVFP8:
		return 1.0
	case ServeKVNVFP4:
		return 9.0 / 16.0
	case ServeKVAsym:
		return (1.0 + 9.0/16.0) / 2.0
	case ServeKVK2V1:
		return 0.1875
	default:
		return 4.0
	}
}

// ParseServeKVDType parses a KV dtype selector string (empty defaults to f32).
func ParseServeKVDType(raw string) (ServeKVDType, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "k2v1":
		return ServeKVK2V1, nil
	case "fp8k_nvfp4v", "k8v4":
		return ServeKVAsym, nil
	case "nvfp4", "fp4", "e2m1":
		return ServeKVNVFP4, nil
	case "fp8", "e4m3", "e4m3fn":
		return ServeKVFP8, nil
	case "q8_0", "q8":
		return ServeKVQ8_0, nil
	case "q4_0", "q4":
		return ServeKVQ4_0, nil
	case "f16", "fp16":
		return ServeKVF16, nil
	case "", "f32", "fp32":
		return ServeKVF32, nil
	default:
		return ServeKVF32, fmt.Errorf("serve: KV dtype %q is not f32, f16, q8_0, q4_0, fp8, nvfp4, fp8k_nvfp4v, or k2v1", raw)
	}
}

// ParseServeKVDTypeToken parses a non-empty KV dtype selector token.
func ParseServeKVDTypeToken(raw string) (ServeKVDType, bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ServeKVF32, false
	}
	dt, err := ParseServeKVDType(trimmed)
	if err != nil {
		return ServeKVF32, false
	}
	return dt, true
}
