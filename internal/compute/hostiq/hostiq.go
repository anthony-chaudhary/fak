// Package hostiq is the host CPU kernel for routed expert rows in the IQ1_M,
// IQ2_XXS and IQ2_XS GGUF formats (256-weight super-blocks).
//
// Two modes share one grouped entry point, MulMatID:
//
//   - ModeExact takes f32 activations. Each row is dequantized and reduced in the
//     order of mathx.FDot, so it is bit-identical to the Go reference and to the
//     packed host GEMV in internal/model (kQuantPackedRowsInto). Only time changes.
//   - ModeQ8K quantizes each token's activations to q8_K once (llama.cpp style)
//     and runs integer group dots. It is faster, but it is not bit-identical to
//     the f32 path; any default use needs an agreement gate (see CompareLogits).
//
// Rows are split into chunks across a persistent Pool. Activations for a token are
// quantized once and shared by every expert slot that the token routes to.
//
// Attribution: the kernel structure follows the llama.cpp CPU mul_mat_id design
// (MIT, ggml/src/ggml-cpu) and its IQ2/IQ1 vector dot layout. The grid and sign
// tables are copied from the existing fak dequant tables (tables_gen.go). Nothing
// is copied from the llama.cpp source files themselves.
package hostiq

import (
	"fmt"
	"math"
	"os"
)

// BlockWeights is the number of weights in one GGUF super-block and in one q8_K block.
const BlockWeights = 256

// Format selects the GGUF block layout of a weight matrix.
type Format int

const (
	// IQ2XXS is 2.06 bpw: 66-byte blocks (f16 d, 64 bytes of grid indices and signs).
	IQ2XXS Format = iota
	// IQ2XS is 2.31 bpw: 74-byte blocks (f16 d, 32 uint16 indices, 8 scale bytes).
	IQ2XS
	// IQ1M is 1.75 bpw: 56-byte blocks (32 qs bytes, 16 qh bytes, 8 scale bytes).
	IQ1M
)

// BlockBytes returns the byte size of one super-block of f.
func (f Format) BlockBytes() int {
	switch f {
	case IQ2XXS:
		return 66
	case IQ2XS:
		return 74
	case IQ1M:
		return 56
	}
	return 0
}

// String names the format as the GGUF tensor type does.
func (f Format) String() string {
	switch f {
	case IQ2XXS:
		return "IQ2_XXS"
	case IQ2XS:
		return "IQ2_XS"
	case IQ1M:
		return "IQ1_M"
	}
	return fmt.Sprintf("Format(%d)", int(f))
}

// Mode selects the activation path.
type Mode int

const (
	// ModeExact uses f32 activations and reproduces the FDot reduction order bit for bit.
	ModeExact Mode = iota
	// ModeQ8K quantizes activations to q8_K once per token and uses integer group dots.
	ModeQ8K
)

// Matrix is a row-major quantized weight matrix: Rows output rows, each Cols
// inputs wide, stored as Cols/256 super-blocks per row.
type Matrix struct {
	Format Format
	Rows   int
	Cols   int
	Raw    []byte
}

// RowBytes returns the byte stride of one row.
func (m Matrix) RowBytes() int { return m.Cols / BlockWeights * m.Format.BlockBytes() }

// Validate checks the shape and the byte length of m.
func (m Matrix) Validate() error {
	if m.Format.BlockBytes() == 0 {
		return fmt.Errorf("hostiq: unsupported format %d", int(m.Format))
	}
	if m.Rows <= 0 || m.Cols <= 0 || m.Cols%BlockWeights != 0 {
		return fmt.Errorf("hostiq: shape rows=%d cols=%d must be positive with cols a multiple of %d", m.Rows, m.Cols, BlockWeights)
	}
	if want := m.Rows * m.RowBytes(); len(m.Raw) != want {
		return fmt.Errorf("hostiq: %s raw bytes=%d want %d", m.Format, len(m.Raw), want)
	}
	return nil
}

// Q8KBlock is one q8_K activation block. Its layout matches hostiq_q8k in hostiq.h.
type Q8KBlock struct {
	D  float32
	Qs [BlockWeights]int8
}

// haveAVX2 is set once at init by kernels_cgo.go. Without cgo it stays false and the
// pure-Go reference kernels in kernels_nocgo.go run instead.
var haveAVX2 bool

// HaveAVX2 reports whether the AVX2 kernels are in use.
func HaveAVX2() bool { return haveAVX2 }

// haveVNNI is set once at init by kernels_cgo.go: the AVX-512 VNNI q8_K kernels.
var haveVNNI bool

// HaveVNNI reports whether the AVX-512 VNNI kernels are in use.
func HaveVNNI() bool { return haveVNNI }

// Instruction levels for the q8_K kernels. They match HOSTIQ_ISA_* in hostiq.h.
const (
	isaScalar = 0
	isaAVX2   = 1
	isaVNNI   = 2
)

// bestISA is the highest instruction level in use.
func bestISA() int {
	if haveVNNI {
		return isaVNNI
	}
	if haveAVX2 {
		return isaAVX2
	}
	return isaScalar
}

// iq2VNNI is set by FAK_HOSTIQ_IQ2_VNNI=1 and sends the IQ2 families to the VNNI
// kernels. Off by default: on the Zen5 workstation the AVX2 whole-sub-block kernels
// are faster for IQ2_XXS and IQ2_XS, while IQ1_M is faster with VNNI.
var iq2VNNI = os.Getenv("FAK_HOSTIQ_IQ2_VNNI") == "1"

// isaFor is the instruction level for one format, given the best level in use.
func isaFor(f Format, best int) int {
	if f == IQ1M || iq2VNNI {
		return best
	}
	if best == isaVNNI {
		return isaAVX2
	}
	return best
}

// QuantizeQ8K writes the q8_K form of x into dst: len(x) must equal len(dst)*256.
// The rounding is llama.cpp's: scale = -127/max|x| (signed max), round to nearest
// even, clamp to [-127,127]; D = 1/scale. Zero blocks get D = 0.
func QuantizeQ8K(dst []Q8KBlock, x []float32) error {
	if len(x) != len(dst)*BlockWeights {
		return fmt.Errorf("hostiq: QuantizeQ8K len(x)=%d want %d", len(x), len(dst)*BlockWeights)
	}
	for b := range dst {
		xb := x[b*BlockWeights : (b+1)*BlockWeights]
		blk := &dst[b]
		var amax, maxv float32
		for _, v := range xb {
			av := v
			if av < 0 {
				av = -av
			}
			if av > amax {
				amax = av
				maxv = v
			}
		}
		if amax == 0 {
			blk.D = 0
			blk.Qs = [BlockWeights]int8{}
			continue
		}
		iscale := float32(-127) / maxv
		for j, v := range xb {
			q := math.RoundToEven(float64(iscale * v))
			if q > 127 {
				q = 127
			}
			if q < -127 {
				q = -127
			}
			blk.Qs[j] = int8(q)
		}
		blk.D = 1 / iscale
	}
	return nil
}
