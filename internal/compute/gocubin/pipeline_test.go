package gocubin

import (
	"encoding/binary"
	"errors"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/gocubin/opt"
	"github.com/anthony-chaudhary/fak/internal/compute/gokernel/targets"
)

const saxpyKernelSrc = `package kernels

func Saxpy(x, y, out []float32, alpha float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = alpha*x[gid] + y[gid]
	}
}
`

const biasStageSrc = `package kernels

func BiasAdd(x, bias, tmp []float32, n uint32) {
	gid := Gid()
	if gid < n {
		tmp[gid] = x[gid] + bias[gid]
	}
}
`

const reluStageSrc = `package kernels

func Relu(tmp, out []float32, n uint32) {
	gid := Gid()
	if gid < n {
		v := tmp[gid]
		if v < float32(0) {
			v = float32(0)
		}
		out[gid] = v
	}
}
`

func TestCompileGoKernelPipeline(t *testing.T) {
	artMSL, err := CompileGoKernel(saxpyKernelSrc, CompileOptions{Target: TargetMSL})
	if err != nil {
		t.Fatalf("CompileGoKernel(MSL): %v", err)
	}
	if !artMSL.Vectorized || artMSL.Vectorize == nil || artMSL.Vectorize.Stats.Load4Count == 0 {
		t.Fatalf("expected vectorized artifact, got vectorized=%v stats=%+v", artMSL.Vectorized, artMSL.Vectorize)
	}
	if !strings.Contains(artMSL.MSL, "kernel void Saxpy") || !strings.Contains(artMSL.MSL, "float4") {
		t.Fatalf("expected MSL float4 kernel, got:\n%s", artMSL.MSL)
	}

	artSPV, err := CompileGoKernel(saxpyKernelSrc, CompileOptions{
		Target: TargetSPIRV,
		SPIRV:  targets.SPIRVOptions{LocalSize: [3]uint32{128, 1, 1}},
	})
	if err != nil {
		t.Fatalf("CompileGoKernel(SPIRV): %v", err)
	}
	if len(artSPV.SPIRV) < 20 || binary.LittleEndian.Uint32(artSPV.SPIRV[:4]) != targets.SPIRVMagic {
		t.Fatalf("invalid SPIR-V output length=%d", len(artSPV.SPIRV))
	}

	artCPU, err := CompileGoKernel(saxpyKernelSrc, CompileOptions{Target: TargetCPU})
	if err != nil {
		t.Fatalf("CompileGoKernel(CPU): %v", err)
	}
	if !strings.Contains(artCPU.CPUSource, "gokernel.Load4(") || !strings.Contains(artCPU.CPUSource, "gokernel.Store4(") {
		t.Fatalf("expected CPU fallback with Load4/Store4, got:\n%s", artCPU.CPUSource)
	}

	if _, err := CompileGoKernel(saxpyKernelSrc, CompileOptions{Target: TargetKind("invalid")}); !errors.Is(err, ErrUnsupportedTarget) {
		t.Fatalf("expected ErrUnsupportedTarget, got %v", err)
	}
}

func TestCompileGoKernelChainFusesAndEmits(t *testing.T) {
	if _, err := CompileGoKernelChain(nil, CompileOptions{}); !errors.Is(err, ErrEmptyStages) {
		t.Fatalf("expected ErrEmptyStages, got %v", err)
	}

	art, err := CompileGoKernelChain([]string{biasStageSrc, reluStageSrc}, CompileOptions{
		Target: TargetMSL,
		Fuse:   opt.FuseOptions{FusedName: "BiasRelu"},
	})
	if err != nil {
		t.Fatalf("CompileGoKernelChain: %v", err)
	}
	if art.Fused == nil || len(art.Fused.EliminatedBuffers) != 1 || art.Fused.EliminatedBuffers[0] != "tmp" {
		t.Fatalf("expected tmp buffer eliminated, got %+v", art.Fused)
	}
	if !art.Vectorized {
		t.Fatalf("expected fused kernel to be vectorized")
	}
	if !strings.Contains(art.MSL, "kernel void BiasRelu") {
		t.Fatalf("expected fused MSL entry point BiasRelu, got:\n%s", art.MSL)
	}
}
