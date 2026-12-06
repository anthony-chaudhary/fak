// Package ggufload parses GGUF metadata and tensor directories for off-path model loading.
package ggufload

import (
	"fmt"
	"io"

	"github.com/anthony-chaudhary/fak/internal/model"
)

const (
	Magic          = "GGUF"
	Version        = 3
	defaultAlign   = 32
	maxStringBytes = 1 << 30
	qk4            = 32
	qk5            = 32
	qk8_0          = 32
	qkMXFP4        = 32
	qkK            = 256
	kScaleSize     = 12
	blockQ4_0Bytes = 2 + qk4/2
	blockQ4_1Bytes = 2 + 2 + qk4/2
	blockQ5_0Bytes = 2 + 4 + qk5/2
	blockQ5_1Bytes = 2 + 2 + 4 + qk5/2
	blockQ8_0Bytes = 2 + qk8_0
	blockQ2KBytes  = qkK/16 + qkK/4 + 2 + 2
	blockQ3KBytes  = qkK/8 + qkK/4 + kScaleSize + 2
	blockQ4KBytes  = 2 + 2 + kScaleSize + qkK/2
	blockQ5KBytes  = 2 + 2 + kScaleSize + qkK/8 + qkK/2
	blockQ6KBytes  = qkK/2 + qkK/4 + qkK/16 + 2
	// The IQ1/IQ2 K-block layouts below are the canonical GGML layouts at
	blockIQ2XXSBytes = 2 + qkK/8*2
	blockIQ2XSBytes  = 2 + qkK/8*2 + qkK/32
	blockIQ2SBytes   = 2 + qkK/4 + qkK/32 + qkK/32
	blockIQ1SBytes   = 2 + qkK/8 + qkK/32*2
	blockIQ1MBytes   = qkK/8 + qkK/16 + qkK/32
	// MXFP4 (gpt-oss): a 1-byte E8M0 shared scale + qkMXFP4/2 bytes of packed
	// 4-bit E2M1 codes (two per byte) = 17 bytes per 32-element block.
	blockMXFP4Bytes = 1 + qkMXFP4/2
	// IQ4_NL: a non-linear-codebook 4-bit quant — a single f16 scale d shared by
	// a 32-element block, then qkIQ4NL/2 bytes of packed 4-bit codes (two per
	// byte) that index the 16-entry kvaluesIQ4NL codebook = 18 bytes per block.
	qkIQ4NL         = 32
	blockIQ4NLBytes = 2 + qkIQ4NL/2
	// IQ3_S: one f16 scale, 64 grid bytes, 8 high-index bytes, 32 sign bytes,
	// and four packed subscale bytes for 256 elements = 110 bytes.
	qkIQ3S         = 256
	blockIQ3SBytes = 2 + qkIQ3S/4 + qkIQ3S/32 + qkIQ3S/8 + qkIQ3S/64
	// IQ4_XS: the super-block sibling of IQ4_NL over a 256-element block — one
	// f16 super-scale d, a u16 high-bit scale field, qkK/64 low-bit scale bytes,
	// then qkK/2 bytes of packed 4-bit codes = 136 bytes per super-block. Each of
	// the eight 32-element sub-blocks carries a 6-bit scale ls (4 low bits from
	// scales_l, 2 high bits from scales_h) applied as d*(ls-32).
	blockIQ4XSBytes = 2 + 2 + qkK/64 + qkK/2
	// IQ3_XXS: a 256-element super-block = one f16 super-scale d, then 3*qkK/8 = 96
	// bytes split as qkK/4 = 64 grid-index bytes (8 per 32-element sub-block, indexing
	// iq3xxsGrid) followed by qkK/8 = 32 scale/sign bytes (one u32 per sub-block: top
	// 4 bits = scale, low 28 bits = four 7-bit sign selectors). 98 bytes per super-block.
	blockIQ3XXSBytes = 2 + 3*qkK/8
	blockQ2_0Bytes   = 34 // 128 elements: f16 scale + 2-bit codes
	// Upstream ggml Q2_0 (QK2_0 = 64): f16 scale + 16 code bytes per 64 elements.
	blockQ2_0G64Bytes = 18
	// PrismML llama.cpp adfffbe41b2c ggml-common.h declares PQ2_0 as the same
	// group-128 block geometry; the external GGUF tag remains distinct.
	blockPQ2_0Bytes = blockQ2_0Bytes
	// Q1_0 (g128): the 1-bit binary sibling of Q2_0 for the Bonsai-27B 1-bit build
	// (#4871) — one f16 scale + 128 contiguous 1-bit codes (16 B) per 128-element
	// group = 18 bytes per block, ~1.125 bpw.
	blockQ1_0Bytes = 18
	// HQQ 4-bit (Bonsai VLM vision tower, #4876): Half-Quadratic Quantization is a
	// distinct scheme from the ggml k-quants — its reconstruction is affine in the
	// QUANTIZED domain, y = scale*(q - zero), with an fp16 scale AND an fp16 zero-point
	// per group (Q4_1 folds a min in the DEQUANTIZED domain instead, and Q4_0/Q4_K
	// re-center codes by a fixed offset, not a learned per-group zero). Group size is
	// the HQQ 4-bit default of 64; the block packs one f16 scale, one f16 zero, then
	// qkHQQ4/2 bytes of split-half interleaved 4-bit codes (byte j low nibble = element
	// j, high nibble = element j+qkHQQ4/2) = 36 bytes per 64-element group ≈ 4.5 bpw
	// (4 code bits + 2×16/64 metadata bits). See dequantHQQ4Scalar for the math.
	qkHQQ4         = 64
	blockHQQ4Bytes = 2 + 2 + qkHQQ4/2
)

// ValueType is the GGUF metadata value type tag (uint8/int32/string/array/... per the
// GGUF spec) that prefixes each metadata value in the header.
type ValueType uint32

const (
	TypeUint8   ValueType = 0
	TypeInt8    ValueType = 1
	TypeUint16  ValueType = 2
	TypeInt16   ValueType = 3
	TypeUint32  ValueType = 4
	TypeInt32   ValueType = 5
	TypeFloat32 ValueType = 6
	TypeBool    ValueType = 7
	TypeString  ValueType = 8
	TypeArray   ValueType = 9
	TypeUint64  ValueType = 10
	TypeInt64   ValueType = 11
	TypeFloat64 ValueType = 12
)

// TensorType is the GGUF tensor element/quantization encoding (F32, F16, the Q*_0/Q*_1
// and K-quant blocks, the IQ4 non-linear-codebook quants, BF16, MXFP4) that fixes a
// tensor's on-disk block layout.
type TensorType uint32

const (
	TensorF32     TensorType = 0
	TensorF16     TensorType = 1
	TensorQ4_0    TensorType = 2
	TensorQ4_1    TensorType = 3
	TensorQ5_0    TensorType = 6
	TensorQ5_1    TensorType = 7
	TensorQ8_0    TensorType = 8
	TensorQ2_K    TensorType = 10
	TensorQ3_K    TensorType = 11
	TensorQ4_K    TensorType = 12
	TensorQ5_K    TensorType = 13
	TensorQ6_K    TensorType = 14
	TensorIQ2_XXS TensorType = 16
	TensorIQ2_XS  TensorType = 17
	TensorIQ3_XXS TensorType = 18
	TensorIQ1_S   TensorType = 19
	TensorIQ4_NL  TensorType = 20
	TensorIQ3_S   TensorType = 21
	TensorIQ2_S   TensorType = 22
	TensorIQ4_XS  TensorType = 23
	TensorIQ1_M   TensorType = 29
	TensorBF16    TensorType = 30
	TensorMXFP4   TensorType = 39
	// TensorNVFP4 is ggml's NVFP4: 64-value blocks of four UE4M3 sub-block scales
	// then 32 bytes of packed E2M1 values. Inkling-2-Mini GGUFs keep the released
	// NVFP4 experts in it, with a per-expert F32 ".scale" tensor beside.
	TensorNVFP4 TensorType = 40
	TensorQ2_0  TensorType = 42
	// PQ2_0 is Prism's Bonsai-2 ternary group-128 format (GGUF type 142).
	// It shares Q2_0's decode, but is a separate on-disk format identifier.
	TensorPQ2_0 TensorType = 142
	// TensorQ2_0G64 is upstream ggml's Q2_0 (QK2_0 = 64, 18-byte blocks), which shares
	// GGUF type id 42 with the group-128 PrismML Q2_0 above. The header reader retypes a
	// type-42 tensor to this internal tag when its on-disk extent holds 64-element blocks
	// (Ora Inkling-2-Mini GGUFs); converters write it back as 42.
	TensorQ2_0G64 TensorType = 242
	// TensorQ1_0 is the 1-bit group-128 binary quant (Bonsai-27B 1-bit build,
	// ~1.125 bpw). 43 is the next tag after the PrismML llama.cpp branch's Q2_0
	// (ggml type 42, fidan/q2_0-b9587); confirm against a real Q1_0_g128 file
	// header when one is in hand.
	TensorQ1_0 TensorType = 43
	// TensorHQQ4 is the 4-bit HQQ (Half-Quadratic Quantization) vision-tower quant
	// shipped by the Bonsai VLM mmproj (#4876). ggml has no HQQ enum, so this tag is
	// a fak-local assignment (next after Q1_0=43); confirm the real tag against a
	// live Bonsai mmproj header before treating it as canonical — the same
	// confirm-when-a-file-is-in-hand caveat Q1_0 carries.
	TensorHQQ4 TensorType = 44
)

// Value is one decoded GGUF metadata value: its ValueType tag and the Go value it
// decoded to (a scalar, a string, or a slice for an array).
type Value struct {
	Type  ValueType
	Value any
}

// TensorInfo is one tensor's directory entry from the GGUF header: its name, dims,
// quant type, and offsets (the in-file data offset and the offset within the tensor
// data section).
type TensorInfo struct {
	Name       string
	Dims       []uint64
	Type       TensorType
	Offset     uint64
	FileOffset int64
}

// String renders the TensorType as its GGUF type name (e.g. "F32", "Q4_K", "IQ4_XS",
// "MXFP4"), falling back to "TensorType(n)" for an unrecognized code.
func (t TensorType) String() string {
	switch t {
	case TensorF32:
		return "F32"
	case TensorF16:
		return "F16"
	case TensorQ4_0:
		return "Q4_0"
	case TensorQ4_1:
		return "Q4_1"
	case TensorQ5_0:
		return "Q5_0"
	case TensorQ5_1:
		return "Q5_1"
	case TensorQ8_0:
		return "Q8_0"
	case TensorQ2_K:
		return "Q2_K"
	case TensorQ3_K:
		return "Q3_K"
	case TensorQ4_K:
		return "Q4_K"
	case TensorQ5_K:
		return "Q5_K"
	case TensorQ6_K:
		return "Q6_K"
	case TensorIQ2_XXS:
		return "IQ2_XXS"
	case TensorIQ2_XS:
		return "IQ2_XS"
	case TensorIQ3_XXS:
		return "IQ3_XXS"
	case TensorIQ1_S:
		return "IQ1_S"
	case TensorIQ4_NL:
		return "IQ4_NL"
	case TensorIQ3_S:
		return "IQ3_S"
	case TensorIQ2_S:
		return "IQ2_S"
	case TensorIQ4_XS:
		return "IQ4_XS"
	case TensorIQ1_M:
		return "IQ1_M"
	case TensorBF16:
		return "BF16"
	case TensorMXFP4:
		return "MXFP4"
	case TensorQ2_0:
		return "Q2_0"
	case TensorPQ2_0:
		return "PQ2_0"
	case TensorQ2_0G64:
		return "Q2_0_G64"
	case TensorQ1_0:
		return "Q1_0"
	case TensorHQQ4:
		return "HQQ4"
	default:
		return fmt.Sprintf("TensorType(%d)", t)
	}
}

// File is a parsed GGUF header: the format version, the metadata key/value map, the
// tensor directory, the data alignment, and the file offset where the tensor data
// section begins.
type File struct {
	Version          uint32
	Metadata         map[string]Value
	Tensors          []TensorInfo
	Alignment        uint64
	TensorDataOffset int64
	// DeepSeek41Engram retains the DeepSeek-V4.1-Flash Engram metadata read by
	// applyDeepSeek41Config (deepseek41.go). model.Config has no Engram fields, so
	// the axes live here; nil for every non-deepseek41 file.
	DeepSeek41Engram *DeepSeek41Engram
	// KimiK31Tokenizer retains the pinned K3-inherited tokenizer contract read by
	// applyKimiK31Config (kimik31.go, leaf L3). model.Config has no
	// tokenizer-family fields, so the pin lives here; nil for every non-kimik31
	// file and on a refused header.
	KimiK31Tokenizer *KimiK31Tokenizer
	// Bound only by a WeightSource; a header-only File never reads payloads.
	readEngramAux func(*File, string, *model.Config) (*File, error)
	// keyReads, when non-nil, records every metadata key a reader looks up, so the
	// manifest preflight can name keys no reader consumes (KEY_UNREAD).
	keyReads *keyReadTrace
}

// WeightSource binds a parsed File to the readers that hold its tensor bytes, routing
// each tensor to the shard file that actually contains it (single-file or split
// checkpoint) and owning the open shard files so Close releases them all.
// A WeightSource must not be copied after first use.
type WeightSource struct {
	readLife weightSourceReadLifetime
	// Set only after every retained shard matches the trusted manifest.
	authenticatedArtifact *model.AuthenticatedArtifactIdentity
	File                  *File
	r                     io.ReaderAt
	// readerFor (parallel to File.Tensors) routes tensor i's bytes to the shard
	// file that actually holds them. A nil entry falls back to r, which preserves
	// the original single-file behaviour. sizeFor[i] is readerFor[i]'s file size,
	// used for the overrun bounds check.
	readerFor []io.ReaderAt
	sizeFor   []int64
	// data is r's mapped region when the retained reader is a FAK_GGUF_MMAP memory
	// map (gguf_mmap.go); dataFor (parallel to readerFor, same fallback-to-ws-level
	// semantics) is the per-shard analogue for split checkpoints. Nil on the default
	// os.Open path. Both are wired but deliberately unread for now: TensorBytes
	// still copies via ReadAt so `defer ws.Close()` stays sound; the later
	// SSD-offload aliasing slice (#2726/#2722) will serve tensor payloads as
	// sub-slices of these maps instead of heap copies.
	data    []byte
	dataFor [][]byte
	// closers holds every open shard file; Close shuts them all. For a single-file
	// checkpoint this is exactly one entry.
	closers []io.Closer
	size    int64
	byName  map[string]int
}

func (s *WeightSource) ParallelReader() *ParallelGGUFReader {
	if s == nil {
		return nil
	}
	pr, _ := s.r.(*ParallelGGUFReader)
	return pr
}

func (s *WeightSource) ParallelReaders() []*ParallelGGUFReader {
	if s == nil {
		return nil
	}
	seen := make(map[*ParallelGGUFReader]struct{})
	var out []*ParallelGGUFReader
	if pr, ok := s.r.(*ParallelGGUFReader); ok && pr != nil {
		seen[pr] = struct{}{}
		out = append(out, pr)
	}
	for _, r := range s.readerFor {
		if pr, ok := r.(*ParallelGGUFReader); ok && pr != nil {
			if _, dup := seen[pr]; !dup {
				seen[pr] = struct{}{}
				out = append(out, pr)
			}
		}
	}
	return out
}
