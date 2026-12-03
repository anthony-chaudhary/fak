package metalgemm

import (
	"fmt"
	"math"
)

// ProducerPrologueKind selects the producer activation/norm prologue fused into
// the block-diagonal FWHT read.
type ProducerPrologueKind string

const (
	ProducerPrologueSwiGLU      ProducerPrologueKind = "swiglu"
	ProducerPrologueSigmoidGate ProducerPrologueKind = "sigmoid_gate"
	ProducerPrologueGDNGated    ProducerPrologueKind = "gdn_gated_norm"
)

// ProducerFusedFWHTConfig configures a producer-fused signed block-diagonal
// Walsh-Hadamard rotation.
type ProducerFusedFWHTConfig struct {
	Rows       int
	Width      int
	BlockSize  int
	Eps        float32
	Prologue   ProducerPrologueKind
	StoreDtype BoundaryStoreDtype
}

// ProducerFusedFWHTReceipt summarizes one producer-fused FWHT rotation pass.
type ProducerFusedFWHTReceipt struct {
	Prologue            ProducerPrologueKind
	Rows                int
	Width               int
	BlockSize           int
	NumBlocks           int
	StoreDtype          BoundaryStoreDtype
	SavedLaunches       int
	EliminatedDRAMBytes int64
}

// ProducerFusedFWHT executes a producer-fused prologue (SwiGLU, sigmoid gate,
// or GDN gated RMSNorm) directly in the FWHT read pass, applies pre-rotation
// signs, runs natural-order block-diagonal FWHT scaled by 1/sqrt(BlockSize),
// and stores in cfg.StoreDtype.
//
// Input semantics by Prologue:
//   - ProducerPrologueSwiGLU: primary=gate, secondary=up, normWeight=nil
//   - ProducerPrologueSigmoidGate: primary=x, secondary=gate, normWeight=nil
//   - ProducerPrologueGDNGated: primary=x, secondary=gate (z), normWeight=weight
func ProducerFusedFWHT(
	cfg ProducerFusedFWHTConfig,
	primary, secondary, normWeight, signs []float32,
) (FusedBoundaryOutput, ProducerFusedFWHTReceipt, error) {
	var out FusedBoundaryOutput
	var receipt ProducerFusedFWHTReceipt

	if cfg.Rows <= 0 || cfg.Width <= 0 {
		return out, receipt, fmt.Errorf("metalgemm: producer FWHT rows and width must be positive: rows=%d width=%d", cfg.Rows, cfg.Width)
	}
	if cfg.BlockSize <= 0 || cfg.BlockSize&(cfg.BlockSize-1) != 0 {
		return out, receipt, fmt.Errorf("metalgemm: producer FWHT block size must be positive power of two, got %d", cfg.BlockSize)
	}
	if cfg.Width%cfg.BlockSize != 0 {
		return out, receipt, fmt.Errorf("metalgemm: producer FWHT width %d must be divisible by block size %d", cfg.Width, cfg.BlockSize)
	}
	switch cfg.StoreDtype {
	case BoundaryStoreF32, BoundaryStoreF16, BoundaryStoreBF16:
	default:
		return out, receipt, fmt.Errorf("metalgemm: unsupported producer FWHT store dtype %q", cfg.StoreDtype)
	}

	total := cfg.Rows * cfg.Width
	if len(primary) != total || len(secondary) != total {
		return out, receipt, fmt.Errorf("metalgemm: producer FWHT primary/secondary len mismatch: want %d", total)
	}
	if len(signs) != cfg.Width {
		return out, receipt, fmt.Errorf("metalgemm: producer FWHT signs len %d != width %d", len(signs), cfg.Width)
	}

	switch cfg.Prologue {
	case ProducerPrologueSwiGLU, ProducerPrologueSigmoidGate:
	case ProducerPrologueGDNGated:
		if len(normWeight) != cfg.Width {
			return out, receipt, fmt.Errorf("metalgemm: producer FWHT normWeight len %d != width %d", len(normWeight), cfg.Width)
		}
		if cfg.Eps <= 0 || math.IsNaN(float64(cfg.Eps)) || math.IsInf(float64(cfg.Eps), 0) {
			return out, receipt, fmt.Errorf("metalgemm: producer FWHT invalid epsilon %v", cfg.Eps)
		}
	default:
		return out, receipt, fmt.Errorf("metalgemm: unsupported producer prologue %q", cfg.Prologue)
	}

	switch cfg.StoreDtype {
	case BoundaryStoreF32:
		out.F32 = make([]float32, total)
	case BoundaryStoreF16:
		out.F16 = make([]uint16, total)
	case BoundaryStoreBF16:
		out.BF16 = make([]uint16, total)
	}

	rowBuf := make([]float32, cfg.Width)
	scale := float32(1.0 / math.Sqrt(float64(cfg.BlockSize)))
	numBlocks := cfg.Width / cfg.BlockSize

	for r := 0; r < cfg.Rows; r++ {
		base := r * cfg.Width
		switch cfg.Prologue {
		case ProducerPrologueSwiGLU:
			for i := 0; i < cfg.Width; i++ {
				g := primary[base+i]
				u := secondary[base+i]
				if err := checkFinitePair(g, u, base+i); err != nil {
					return FusedBoundaryOutput{}, receipt, err
				}
				siluG := g * sigmoidF32(g)
				rowBuf[i] = siluG * u * signs[i]
			}
		case ProducerPrologueSigmoidGate:
			for i := 0; i < cfg.Width; i++ {
				x := primary[base+i]
				g := secondary[base+i]
				if err := checkFinitePair(x, g, base+i); err != nil {
					return FusedBoundaryOutput{}, receipt, err
				}
				rowBuf[i] = x * sigmoidF32(g) * signs[i]
			}
		case ProducerPrologueGDNGated:
			var sumSq float64
			for i := 0; i < cfg.Width; i++ {
				x := primary[base+i]
				g := secondary[base+i]
				if err := checkFinitePair(x, g, base+i); err != nil {
					return FusedBoundaryOutput{}, receipt, err
				}
				sumSq += float64(x) * float64(x)
			}
			invRMS := float32(1.0 / math.Sqrt(sumSq/float64(cfg.Width)+float64(cfg.Eps)))
			for i := 0; i < cfg.Width; i++ {
				x := primary[base+i]
				g := secondary[base+i]
				normed := x * invRMS * normWeight[i]
				siluG := g * sigmoidF32(g)
				rowBuf[i] = normed * siluG * signs[i]
			}
		}

		for b := 0; b < numBlocks; b++ {
			chunk := rowBuf[b*cfg.BlockSize : (b+1)*cfg.BlockSize]
			for span := 1; span < cfg.BlockSize; span *= 2 {
				for pos := 0; pos < cfg.BlockSize; pos += span * 2 {
					for j := pos; j < pos+span; j++ {
						u := chunk[j]
						v := chunk[j+span]
						chunk[j] = u + v
						chunk[j+span] = u - v
					}
				}
			}
			for j := range chunk {
				chunk[j] *= scale
			}
		}

		switch cfg.StoreDtype {
		case BoundaryStoreF32:
			copy(out.F32[base:base+cfg.Width], rowBuf)
		case BoundaryStoreF16:
			for i := 0; i < cfg.Width; i++ {
				out.F16[base+i] = float32ToF16Bits(rowBuf[i])
			}
		case BoundaryStoreBF16:
			for i := 0; i < cfg.Width; i++ {
				out.BF16[base+i] = float32ToBF16Bits(rowBuf[i])
			}
		}
	}

	// Fuses activation/gated-norm + sign multiply into the FWHT read, saving 1 launch and 1 DRAM round-trip.
	receipt = ProducerFusedFWHTReceipt{
		Prologue:            cfg.Prologue,
		Rows:                cfg.Rows,
		Width:               cfg.Width,
		BlockSize:           cfg.BlockSize,
		NumBlocks:           numBlocks,
		StoreDtype:          cfg.StoreDtype,
		SavedLaunches:       1,
		EliminatedDRAMBytes: int64(total) * 4 * 2,
	}
	return out, receipt, nil
}

func sigmoidF32(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}

func checkFinitePair(a, b float32, idx int) error {
	if math.IsNaN(float64(a)) || math.IsInf(float64(a), 0) ||
		math.IsNaN(float64(b)) || math.IsInf(float64(b), 0) {
		return fmt.Errorf("metalgemm: non-finite producer input at index %d", idx)
	}
	return nil
}
