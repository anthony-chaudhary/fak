package gocubin

import (
	"errors"
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute/gocubin/opt"
	"github.com/anthony-chaudhary/fak/internal/compute/gokernel"
	"github.com/anthony-chaudhary/fak/internal/compute/gokernel/targets"
)

type TargetKind string

const (
	TargetMSL   TargetKind = "msl"
	TargetSPIRV TargetKind = "spirv"
	TargetCPU   TargetKind = "cpu"
)

var (
	ErrUnsupportedTarget = errors.New("gocubin: unsupported compilation target")
	ErrEmptyStages       = errors.New("gocubin: no kernel stages provided")
)

type CompileOptions struct {
	Target           TargetKind
	DisableVectorize bool
	Vectorize        opt.VectorizeOptions
	Fuse             opt.FuseOptions
	SPIRV            targets.SPIRVOptions
}

type CompileArtifact struct {
	Target     TargetKind
	IR         *gokernel.KernelIR
	Fused      *opt.FuseResult
	Vectorize  *opt.VectorizeResult
	Vectorized bool
	MSL        string
	SPIRV      []byte
	CPUSource  string
}

func CompileGoKernel(src string, opts CompileOptions) (*CompileArtifact, error) {
	ir, err := gokernel.ParseAndValidate(src)
	if err != nil {
		return nil, err
	}
	return compileIR(ir, nil, opts)
}

func CompileGoKernelChain(stages []string, opts CompileOptions) (*CompileArtifact, error) {
	if len(stages) == 0 {
		return nil, ErrEmptyStages
	}
	if len(stages) == 1 {
		return CompileGoKernel(stages[0], opts)
	}
	irs := make([]*gokernel.KernelIR, 0, len(stages))
	for i, src := range stages {
		ir, err := gokernel.ParseAndValidate(src)
		if err != nil {
			return nil, fmt.Errorf("gocubin: stage %d: %w", i, err)
		}
		irs = append(irs, ir)
	}
	fused, err := opt.FuseChain(irs, opts.Fuse)
	if err != nil {
		return nil, err
	}
	return compileIR(fused.IR, fused, opts)
}

func compileIR(ir *gokernel.KernelIR, fused *opt.FuseResult, opts CompileOptions) (*CompileArtifact, error) {
	target := opts.Target
	if target == "" {
		target = TargetMSL
	}

	art := &CompileArtifact{
		Target: target,
		IR:     ir,
		Fused:  fused,
	}

	if !opts.DisableVectorize {
		vecRes, err := opt.Vectorize(ir, opts.Vectorize)
		if err == nil {
			art.IR = vecRes.IR
			art.Vectorize = vecRes
			art.Vectorized = vecRes.Vectorized
		} else if !errors.Is(err, opt.ErrNotVectorizable) && !errors.Is(err, opt.ErrAlreadyVectorized) {
			return nil, err
		}
	}

	switch target {
	case TargetMSL:
		msl, err := targets.EmitMSL(art.IR)
		if err != nil {
			return nil, err
		}
		art.MSL = msl
	case TargetSPIRV:
		spv, err := targets.EmitSPIRVWithOptions(art.IR, opts.SPIRV)
		if err != nil {
			return nil, err
		}
		art.SPIRV = spv
	case TargetCPU:
		cpuSrc, err := targets.EmitCPUFallback(art.IR)
		if err != nil {
			return nil, err
		}
		art.CPUSource = cpuSrc
	default:
		return nil, fmt.Errorf("%w: %q", ErrUnsupportedTarget, target)
	}
	return art, nil
}
