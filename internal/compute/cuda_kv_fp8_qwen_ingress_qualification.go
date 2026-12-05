//go:build cuda && cgo && fak_cuda_fp8_kv_qualification

package compute

/*
#include "cuda_kv_fp8_qwen_ingress.h"
#include "cuda_kv_fp8_attention_owner.h"
*/
import "C"

import "math"
