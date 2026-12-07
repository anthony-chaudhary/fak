package targets

import (
	"bytes"
	"encoding/binary"
	"go/parser"
	"go/token"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/gokernel"
)

const vectorAddKernelSrc = `package kernel

func VectorAdd(a []float32, b []float32, out []float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = a[gid] + b[gid]
	}
}
`

const saxpyKernelSrc = `package kernel

func Saxpy(a float32, x []float32, y []float32, out []float32, n uint32) {
	gid := BlockIdx.X*BlockDim.X + ThreadIdx.X
	if gid < n {
		out[gid] = float32(a*x[gid]) + y[gid]
	}
}
`

const siluMulKernelSrc = `package kernel

func silu(x float32) float32 {
	return x / (1.0 + Exp32(-x))
}

func SiLUMul(gate []float32, up []float32, out []float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = silu(gate[gid]) * up[gid]
	}
}
`

const vector4BiasAddKernelSrc = `package kernel

func Vector4BiasAdd(ctx GridCtx, a []float32, b []float32, out []float32, bias [4]float32, nVec uint32) {
	gid := ctx.Gid()
	if gid < nVec {
		va := Load4(a, gid)
		vb := Load4(b, gid)
		var vc [4]float32
		for i := 0; i < 4; i++ {
			vc[i] = va[i] + vb[i] + bias[i]
		}
		Store4(out, gid, vc)
	}
}
`

func TestEmitMSL(t *testing.T) {
	cases := []struct {
		name     string
		src      string
		required []string
	}{
		{
			name: "VectorAdd",
			src:  vectorAddKernelSrc,
			required: []string{
				"#include <metal_stdlib>",
				"using namespace metal;",
				"kernel void VectorAdd(",
				"device float* a [[buffer(0)]]",
				"device float* b [[buffer(1)]]",
				"device float* out [[buffer(2)]]",
				"constant uint& n [[buffer(3)]]",
				"uint3 _gid [[thread_position_in_grid]]",
				"uint gid = _gid.x;",
				"if (gid < n)",
				"out[gid] = a[gid] + b[gid];",
			},
		},
		{
			name: "Saxpy",
			src:  saxpyKernelSrc,
			required: []string{
				"#include <metal_stdlib>",
				"kernel void Saxpy(",
				"constant float& a [[buffer(0)]]",
				"device float* x [[buffer(1)]]",
				"device float* y [[buffer(2)]]",
				"device float* out [[buffer(3)]]",
				"constant uint& n [[buffer(4)]]",
				"uint3 _gid [[thread_position_in_grid]]",
				"uint3 _tid [[thread_position_in_threadgroup]]",
				"uint3 _bid [[threadgroup_position_in_grid]]",
				"uint3 _bdim [[threads_per_threadgroup]]",
				"out[gid] = float(a * x[gid]) + y[gid];",
			},
		},
		{
			name: "SiLUMul",
			src:  siluMulKernelSrc,
			required: []string{
				"inline float silu(float x)",
				"return x / (1.0f + exp(-x));",
				"kernel void SiLUMul(",
				"device float* gate [[buffer(0)]]",
				"device float* up [[buffer(1)]]",
				"device float* out [[buffer(2)]]",
				"uint3 _gid [[thread_position_in_grid]]",
				"out[gid] = silu(gate[gid]) * up[gid];",
			},
		},
		{
			name: "Vector4BiasAdd",
			src:  vector4BiasAddKernelSrc,
			required: []string{
				"kernel void Vector4BiasAdd(",
				"device float* a [[buffer(0)]]",
				"device float* b [[buffer(1)]]",
				"device float* out [[buffer(2)]]",
				"constant float4& bias [[buffer(3)]]",
				"constant uint& nVec [[buffer(4)]]",
				"uint3 _gid [[thread_position_in_grid]]",
				"float4 va = ((device const float4*)(a))[gid];",
				"float4 vb = ((device const float4*)(b))[gid];",
				"float4 vc = float4(0.0f);",
				"for (int i = 0; i < 4; i++)",
				"vc[i] = va[i] + vb[i] + bias[i];",
				"((device float4*)(out))[gid] = vc;",
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ir, err := gokernel.ParseAndValidate(tc.src)
			if err != nil {
				t.Fatalf("ParseAndValidate(%s) failed: %v", tc.name, err)
			}
			msl1, err := EmitMSL(ir)
			if err != nil {
				t.Fatalf("EmitMSL(%s) failed: %v", tc.name, err)
			}
			msl2, err := EmitMSL(ir)
			if err != nil {
				t.Fatalf("EmitMSL(%s) second call failed: %v", tc.name, err)
			}
			if msl1 != msl2 {
				t.Fatalf("EmitMSL(%s) is non-deterministic", tc.name)
			}
			for _, sub := range tc.required {
				if !strings.Contains(msl1, sub) {
					t.Fatalf("EmitMSL(%s) missing %q in:\n%s", tc.name, sub, msl1)
				}
			}
		})
	}

	t.Run("NilIR", func(t *testing.T) {
		if _, err := EmitMSL(nil); err == nil {
			t.Fatal("expected error for nil KernelIR")
		}
	})
}

type spirvInst struct {
	opcode   uint16
	operands []uint32
}

func decodeSPIRV(t *testing.T, raw []byte) (header [5]uint32, insts []spirvInst) {
	t.Helper()
	if len(raw) < 20 {
		t.Fatalf("SPIR-V binary too short: %d bytes", len(raw))
	}
	if len(raw)%4 != 0 {
		t.Fatalf("SPIR-V binary length %d is not 4-byte aligned", len(raw))
	}
	words := make([]uint32, len(raw)/4)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(raw[i*4:])
	}
	copy(header[:], words[:5])
	i := 5
	for i < len(words) {
		wc := int(words[i] >> 16)
		op := uint16(words[i] & 0xffff)
		if wc < 1 || i+wc > len(words) {
			t.Fatalf("invalid SPIR-V instruction at word %d: wordCount=%d opcode=%d totalWords=%d", i, wc, op, len(words))
		}
		insts = append(insts, spirvInst{
			opcode:   op,
			operands: words[i+1 : i+wc],
		})
		i += wc
	}
	return header, insts
}

func decodeSPIRVString(words []uint32) string {
	raw := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(raw[i*4:], w)
	}
	if idx := bytes.IndexByte(raw, 0); idx >= 0 {
		return string(raw[:idx])
	}
	return string(raw)
}

func TestEmitSPIRV(t *testing.T) {
	cases := []struct {
		name      string
		src       string
		entryName string
	}{
		{name: "VectorAdd", src: vectorAddKernelSrc, entryName: "VectorAdd"},
		{name: "Saxpy", src: saxpyKernelSrc, entryName: "Saxpy"},
		{name: "Vector4BiasAdd", src: vector4BiasAddKernelSrc, entryName: "Vector4BiasAdd"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ir, err := gokernel.ParseAndValidate(tc.src)
			if err != nil {
				t.Fatalf("ParseAndValidate(%s) failed: %v", tc.name, err)
			}
			bin1, err := EmitSPIRV(ir)
			if err != nil {
				t.Fatalf("EmitSPIRV(%s) failed: %v", tc.name, err)
			}
			bin2, err := EmitSPIRV(ir)
			if err != nil {
				t.Fatalf("EmitSPIRV(%s) second call failed: %v", tc.name, err)
			}
			if !bytes.Equal(bin1, bin2) {
				t.Fatalf("EmitSPIRV(%s) is non-deterministic", tc.name)
			}

			header, insts := decodeSPIRV(t, bin1)
			if header[0] != SPIRVMagic {
				t.Fatalf("magic = 0x%08x, want 0x%08x", header[0], SPIRVMagic)
			}
			if header[1] != SPIRVVersion13 {
				t.Fatalf("version = 0x%08x, want 0x%08x", header[1], SPIRVVersion13)
			}
			if header[3] == 0 {
				t.Fatal("bound must be > 0")
			}
			if header[4] != 0 {
				t.Fatalf("schema = %d, want 0", header[4])
			}

			var hasCapShader, hasMemModel, hasEntryPoint, hasExecMode, hasFn, hasFnEnd bool
			for _, inst := range insts {
				switch inst.opcode {
				case OpCapability:
					if len(inst.operands) == 1 && inst.operands[0] == CapabilityShader {
						hasCapShader = true
					}
				case OpMemoryModel:
					if len(inst.operands) == 2 && inst.operands[0] == AddressingModelLogical && inst.operands[1] == MemoryModelGLSL450 {
						hasMemModel = true
					}
				case OpEntryPoint:
					if len(inst.operands) >= 3 && inst.operands[0] == ExecutionModelGLCompute {
						gotName := decodeSPIRVString(inst.operands[2:])
						if gotName == tc.entryName {
							hasEntryPoint = true
						}
					}
				case OpExecutionMode:
					if len(inst.operands) == 5 && inst.operands[1] == ExecutionModeLocalSize && inst.operands[2] == 64 && inst.operands[3] == 1 && inst.operands[4] == 1 { //boundarylint:ignore CHANGE_DETECTOR_TEST SPIR-V OpExecutionMode LocalSize is a fixed 5-word instruction
						hasExecMode = true
					}
				case OpFunction:
					hasFn = true
				case OpFunctionEnd:
					hasFnEnd = true
				}
			}

			if !hasCapShader {
				t.Fatal("missing OpCapability Shader")
			}
			if !hasMemModel {
				t.Fatal("missing OpMemoryModel Logical GLSL450")
			}
			if !hasEntryPoint {
				t.Fatalf("missing OpEntryPoint GLCompute for %q", tc.entryName)
			}
			if !hasExecMode {
				t.Fatal("missing OpExecutionMode LocalSize 64 1 1")
			}
			if !hasFn || !hasFnEnd {
				t.Fatalf("missing OpFunction (%v) or OpFunctionEnd (%v)", hasFn, hasFnEnd)
			}
		})
	}

	t.Run("CustomLocalSize", func(t *testing.T) {
		ir, err := gokernel.ParseAndValidate(vectorAddKernelSrc)
		if err != nil {
			t.Fatalf("ParseAndValidate failed: %v", err)
		}
		bin, err := EmitSPIRVWithOptions(ir, SPIRVOptions{LocalSize: [3]uint32{128, 2, 1}})
		if err != nil {
			t.Fatalf("EmitSPIRVWithOptions failed: %v", err)
		}
		_, insts := decodeSPIRV(t, bin)
		found := false
		for _, inst := range insts {
			if inst.opcode == OpExecutionMode && len(inst.operands) == 5 && inst.operands[1] == ExecutionModeLocalSize && inst.operands[2] == 128 && inst.operands[3] == 2 && inst.operands[4] == 1 { //boundarylint:ignore CHANGE_DETECTOR_TEST SPIR-V OpExecutionMode LocalSize is a fixed 5-word instruction
				found = true
			}
		}
		if !found {
			t.Fatal("missing custom LocalSize 128 2 1")
		}
	})

	t.Run("NilIR", func(t *testing.T) {
		if _, err := EmitSPIRV(nil); err == nil {
			t.Fatal("expected error for nil KernelIR")
		}
	})
}

func TestEmitCPUFallback(t *testing.T) {
	cases := []struct {
		name     string
		src      string
		required []string
	}{
		{
			name: "VectorAdd",
			src:  vectorAddKernelSrc,
			required: []string{
				"func RunVectorAddCPU(",
				"gokernel.RunCPUGrid(grid, block, func(_ctx gokernel.GridCtx)",
				"_ctx.Gid()",
			},
		},
		{
			name: "Saxpy",
			src:  saxpyKernelSrc,
			required: []string{
				"func RunSaxpyCPU(",
				"gokernel.RunCPUGrid(grid, block, func(_ctx gokernel.GridCtx)",
				"_ctx.BlockIdx.X*_ctx.BlockDim.X + _ctx.ThreadIdx.X",
			},
		},
		{
			name: "SiLUMul",
			src:  siluMulKernelSrc,
			required: []string{
				"func silu(x float32) float32",
				"gokernel.Exp32(-x)",
				"func RunSiLUMulCPU(",
			},
		},
		{
			name: "Vector4BiasAdd",
			src:  vector4BiasAddKernelSrc,
			required: []string{
				"func RunVector4BiasAddCPU(",
				"gokernel.RunCPUGrid(grid, block, func(ctx gokernel.GridCtx)",
				"gokernel.Load4(a, gid)",
				"gokernel.Store4(out, gid, vc)",
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ir, err := gokernel.ParseAndValidate(tc.src)
			if err != nil {
				t.Fatalf("ParseAndValidate(%s) failed: %v", tc.name, err)
			}
			src1, err := EmitCPUFallback(ir)
			if err != nil {
				t.Fatalf("EmitCPUFallback(%s) failed: %v", tc.name, err)
			}
			src2, err := EmitCPUFallback(ir)
			if err != nil {
				t.Fatalf("EmitCPUFallback(%s) second call failed: %v", tc.name, err)
			}
			if src1 != src2 {
				t.Fatalf("EmitCPUFallback(%s) is non-deterministic", tc.name)
			}
			fset := token.NewFileSet()
			if _, err := parser.ParseFile(fset, tc.name+"_cpu.go", src1, 0); err != nil {
				t.Fatalf("EmitCPUFallback(%s) produced invalid Go syntax: %v\n%s", tc.name, err, src1)
			}
			for _, sub := range tc.required {
				if !strings.Contains(src1, sub) {
					t.Fatalf("EmitCPUFallback(%s) missing %q in:\n%s", tc.name, sub, src1)
				}
			}
		})
	}

	t.Run("NilIR", func(t *testing.T) {
		if _, err := EmitCPUFallback(nil); err == nil {
			t.Fatal("expected error for nil KernelIR")
		}
	})
}
