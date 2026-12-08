package compute

import (
	"fmt"
	"math"
	"strings"
	"unsafe"
)

// ExpertXShared as xStride makes every routed slot read the same inCols-wide x.
const ExpertXShared = -1

func NewPackedHostTensor(be Backend, dt Dtype, shape []int, raw []byte) (Tensor, bool) {
	switch dt {
	case Q4_K:
		return NewQ4K(be, shape, raw), true
	case Q5_K:
		return NewQ5K(be, shape, raw), true
	case Q6_K:
		return NewQ6K(be, shape, raw), true
	case Q2_K:
		return NewQ2K(be, shape, raw), true
	case Q3_K:
		return NewQ3K(be, shape, raw), true
	case IQ2_XXS:
		return NewIQ2XXS(be, shape, raw), true
	}
	if _, ok := rawIQFormats[dt]; ok {
		return NewRawIQ(be, dt, shape, raw), true
	}
	return Tensor{}, false
}

// ExpertPtrBackendKind identifies a compute backend family for indirect
// expert-pointer table and bulk-DMA slot-pool capabilities.
type ExpertPtrBackendKind string

const (
	ExpertPtrBackendCPU    ExpertPtrBackendKind = "cpu-ref"
	ExpertPtrBackendCUDA   ExpertPtrBackendKind = "cuda"
	ExpertPtrBackendROCm   ExpertPtrBackendKind = "rocm"
	ExpertPtrBackendVulkan ExpertPtrBackendKind = "vulkan"
	ExpertPtrBackendMetal  ExpertPtrBackendKind = "metal"
)

// ExpertPtrAddressingMode describes how a backend indexes per-expert weight
// payloads inside an indirect pointer table.
type ExpertPtrAddressingMode string

const (
	ExpertAddrHostSlice       ExpertPtrAddressingMode = "host-slice"
	ExpertAddrDevicePtr       ExpertPtrAddressingMode = "device-ptr"
	ExpertAddrVulkanBDA       ExpertPtrAddressingMode = "vulkan-bda"
	ExpertAddrVulkanDescTable ExpertPtrAddressingMode = "vulkan-descriptor-table"
	ExpertAddrMetalArgBuffer  ExpertPtrAddressingMode = "metal-argument-buffer"
)

// ExpertPtrCaps describes a backend's capability contract for indirect
// per-expert pointer tables and bulk-DMA LRU slot refills.
type ExpertPtrCaps struct {
	Backend                ExpertPtrBackendKind
	Supported              bool
	AddressingMode         ExpertPtrAddressingMode
	FallbackAddressingMode ExpertPtrAddressingMode
	AsyncBulkDMA           bool
	MappedHostFallback     bool
	GraphReplaySafe        bool
	AlignmentBytes         int
	Notes                  string
}

// ExpertPtrCapsForBackend returns the canonical indirect expert-pointer
// capability contract for the named backend family.
func ExpertPtrCapsForBackend(kind ExpertPtrBackendKind) ExpertPtrCaps {
	switch kind {
	case ExpertPtrBackendCUDA:
		return ExpertPtrCaps{
			Backend:            ExpertPtrBackendCUDA,
			Supported:          true,
			AddressingMode:     ExpertAddrDevicePtr,
			AsyncBulkDMA:       true,
			MappedHostFallback: true,
			GraphReplaySafe:    true,
			AlignmentBytes:     256,
			Notes:              "64-bit device pointer array (**uint8_t) with cudaMemcpyAsync slot refills and UVA mapped-host fallback; graph-replay safe",
		}
	case ExpertPtrBackendROCm:
		return ExpertPtrCaps{
			Backend:            ExpertPtrBackendROCm,
			Supported:          true,
			AddressingMode:     ExpertAddrDevicePtr,
			AsyncBulkDMA:       true,
			MappedHostFallback: true,
			GraphReplaySafe:    true,
			AlignmentBytes:     256,
			Notes:              "64-bit hipDeviceptr_t array with hipMemcpyAsync/SDMA bulk-DMA slot refills and HMM/mapped-host fallback; HIP graph safe",
		}
	case ExpertPtrBackendVulkan:
		return ExpertPtrCaps{
			Backend:                ExpertPtrBackendVulkan,
			Supported:              true,
			AddressingMode:         ExpertAddrVulkanBDA,
			FallbackAddressingMode: ExpertAddrVulkanDescTable,
			AsyncBulkDMA:           true,
			MappedHostFallback:     true,
			GraphReplaySafe:        true,
			AlignmentBytes:         256,
			Notes:                  "VK_KHR_buffer_device_address 64-bit BDA table (descriptor-table fallback) with transfer-queue staging/ReBAR bulk-DMA",
		}
	case ExpertPtrBackendMetal:
		return ExpertPtrCaps{
			Backend:            ExpertPtrBackendMetal,
			Supported:          true,
			AddressingMode:     ExpertAddrMetalArgBuffer,
			AsyncBulkDMA:       true,
			MappedHostFallback: true,
			GraphReplaySafe:    true,
			AlignmentBytes:     256,
			Notes:              "MTLBuffer argument buffer / indirect GPUVA table with MTLBlitCommandEncoder async copy and unified-memory shared fallback",
		}
	case ExpertPtrBackendCPU:
		return ExpertPtrCaps{
			Backend:            ExpertPtrBackendCPU,
			Supported:          true,
			AddressingMode:     ExpertAddrHostSlice,
			AsyncBulkDMA:       false,
			MappedHostFallback: true,
			GraphReplaySafe:    true,
			AlignmentBytes:     1,
			Notes:              "cpu-ref software oracle over host-addressable Tensor views and synchronous slot copies",
		}
	default:
		return ExpertPtrCaps{
			Backend:   kind,
			Supported: false,
		}
	}
}

// DefaultExpertPtrCaps resolves the ExpertPtrCaps for a compute.Backend
// based on its registered Name().
func DefaultExpertPtrCaps(be Backend) ExpertPtrCaps {
	if be == nil {
		return ExpertPtrCaps{}
	}
	name := strings.ToLower(be.Name())
	switch {
	case name == "cpu-ref" || strings.HasPrefix(name, "cpu"):
		return ExpertPtrCapsForBackend(ExpertPtrBackendCPU)
	case strings.Contains(name, "cuda"):
		return ExpertPtrCapsForBackend(ExpertPtrBackendCUDA)
	case strings.Contains(name, "rocm") || strings.Contains(name, "hip") || strings.Contains(name, "strix"):
		return ExpertPtrCapsForBackend(ExpertPtrBackendROCm)
	case strings.Contains(name, "vulkan"):
		return ExpertPtrCapsForBackend(ExpertPtrBackendVulkan)
	case strings.Contains(name, "metal"):
		return ExpertPtrCapsForBackend(ExpertPtrBackendMetal)
	default:
		return ExpertPtrCaps{Backend: ExpertPtrBackendKind(name)}
	}
}

// ExpertSlotAddr identifies the storage location of one expert's weight slice,
// either in a resident device LRU slot or in mapped-host fallback memory.
type ExpertSlotAddr struct {
	Addr        uint64
	Backing     Tensor
	OffsetBytes int
	Resident    bool
}

// ExpertPtrHALTable holds the per-expert indirection table for one MoE layer.
type ExpertPtrHALTable struct {
	Backend        ExpertPtrBackendKind
	AddressingMode ExpertPtrAddressingMode
	Entries        []ExpertSlotAddr
	Freed          bool
}

// ExpertPtrHAL is the backend-agnostic hardware abstraction contract for
// indirect per-expert pointer tables and bulk-DMA LRU slot refills across
// CUDA, ROCm/HIP, Vulkan, Metal, and the cpu-ref software oracle.
type ExpertPtrHAL interface {
	ExpertPtrCaps() ExpertPtrCaps
	AllocPtrTable(nExperts int) (*ExpertPtrHALTable, error)
	FreePtrTable(tbl *ExpertPtrHALTable)
	WritePtrTable(tbl *ExpertPtrHALTable, entries []ExpertSlotAddr) error
	CopyExpertSlotAsync(dst, src ExpertSlotAddr, nbytes int) error
	SyncExpertStream() error
	ExpertMatVecIndirect(tbl *ExpertPtrHALTable, expertRows, inCols int, dtype Dtype, ids []int32, x []float32, xStride int, y []float32, k int, scale []float32, situ *Ink2Situ) error
}

// ExpertPtrReLU2MLPHAL keeps routed up activations on the device between the up and down GEMVs.
type ExpertPtrReLU2MLPHAL interface {
	CanReLU2MLP() bool
	ExpertReLU2MLPIndirect(up, down *ExpertPtrHALTable, upDtype, downDtype Dtype, inter, hidden int, ids []int32, x, y []float32, k int) (handled bool, err error)
}

type Ink2ReLU2Device interface {
	Ink2ReLU2(x Ink2Ref, n int) error
}

// CPUExpertPtrOracle is the cpu-ref software oracle implementing ExpertPtrHAL
// using synchronous host-memory slot copies and cpuBackend.MatMul.
type CPUExpertPtrOracle struct {
	be *cpuBackend
}

// NewCPUExpertPtrOracle returns a cpu-ref software oracle for ExpertPtrHAL.
func NewCPUExpertPtrOracle() *CPUExpertPtrOracle {
	return &CPUExpertPtrOracle{be: &cpuBackend{}}
}

func (o *CPUExpertPtrOracle) ExpertPtrCaps() ExpertPtrCaps {
	return ExpertPtrCapsForBackend(ExpertPtrBackendCPU)
}

func (o *CPUExpertPtrOracle) AllocPtrTable(nExperts int) (*ExpertPtrHALTable, error) {
	if nExperts <= 0 {
		return nil, fmt.Errorf("expert_ptr_hal: nExperts must be positive, got %d", nExperts)
	}
	return &ExpertPtrHALTable{
		Backend:        ExpertPtrBackendCPU,
		AddressingMode: ExpertAddrHostSlice,
		Entries:        make([]ExpertSlotAddr, nExperts),
	}, nil
}

func (o *CPUExpertPtrOracle) FreePtrTable(tbl *ExpertPtrHALTable) {
	if tbl == nil {
		return
	}
	tbl.Freed = true
	tbl.Entries = nil
}

func (o *CPUExpertPtrOracle) WritePtrTable(tbl *ExpertPtrHALTable, entries []ExpertSlotAddr) error {
	if tbl == nil {
		return fmt.Errorf("expert_ptr_hal: nil pointer table")
	}
	if tbl.Freed {
		return fmt.Errorf("expert_ptr_hal: pointer table already freed")
	}
	if len(entries) != len(tbl.Entries) {
		return fmt.Errorf("expert_ptr_hal: entry count %d does not match table size %d", len(entries), len(tbl.Entries))
	}
	copy(tbl.Entries, entries)
	return nil
}

func (o *CPUExpertPtrOracle) CopyExpertSlotAsync(dst, src ExpertSlotAddr, nbytes int) error {
	if nbytes <= 0 {
		return fmt.Errorf("expert_ptr_hal: copy nbytes must be positive, got %d", nbytes)
	}
	dstHB, okDst := dst.Backing.buf.(HostBuffer)
	srcHB, okSrc := src.Backing.buf.(HostBuffer)
	if !okDst || !okSrc {
		return fmt.Errorf("expert_ptr_hal: cpu-ref slot copy requires HostBuffer backing")
	}
	if dst.OffsetBytes < 0 || src.OffsetBytes < 0 {
		return fmt.Errorf("expert_ptr_hal: negative slot offset (dst=%d, src=%d)", dst.OffsetBytes, src.OffsetBytes)
	}

	if srcF := srcHB.F32(); len(srcF) > 0 {
		dstF := dstHB.F32()
		if nbytes%4 != 0 || dst.OffsetBytes%4 != 0 || src.OffsetBytes%4 != 0 {
			return fmt.Errorf("expert_ptr_hal: f32 slot copy requires 4-byte aligned nbytes/offsets")
		}
		nElem := nbytes / 4
		srcOff := src.OffsetBytes / 4
		dstOff := dst.OffsetBytes / 4
		if srcOff+nElem > len(srcF) || dstOff+nElem > len(dstF) {
			return fmt.Errorf("expert_ptr_hal: f32 slot copy out of bounds (nElem=%d, src=%d/%d, dst=%d/%d)", nElem, srcOff+nElem, len(srcF), dstOff+nElem, len(dstF))
		}
		copy(dstF[dstOff:dstOff+nElem], srcF[srcOff:srcOff+nElem])
		return nil
	}

	srcI8 := srcHB.I8()
	dstI8 := dstHB.I8()
	if len(srcI8) == 0 || len(dstI8) == 0 {
		return fmt.Errorf("expert_ptr_hal: empty host buffer for slot copy")
	}
	if src.OffsetBytes+nbytes > len(srcI8) || dst.OffsetBytes+nbytes > len(dstI8) {
		return fmt.Errorf("expert_ptr_hal: i8 slot copy out of bounds (nbytes=%d, src=%d/%d, dst=%d/%d)", nbytes, src.OffsetBytes+nbytes, len(srcI8), dst.OffsetBytes+nbytes, len(dstI8))
	}
	copy(dstI8[dst.OffsetBytes:dst.OffsetBytes+nbytes], srcI8[src.OffsetBytes:src.OffsetBytes+nbytes])

	// Mirror per-block Quant scales when copying quantized expert payloads.
	if sq := src.Backing.Quant; sq != nil && dst.Backing.Quant != nil && sq.Block > 0 && len(sq.Scale) > 0 && len(dst.Backing.Quant.Scale) > 0 {
		srcScaleOff := src.OffsetBytes / sq.Block
		dstScaleOff := dst.OffsetBytes / sq.Block
		nScales := nbytes / sq.Block
		if srcScaleOff+nScales <= len(sq.Scale) && dstScaleOff+nScales <= len(dst.Backing.Quant.Scale) {
			copy(dst.Backing.Quant.Scale[dstScaleOff:dstScaleOff+nScales], sq.Scale[srcScaleOff:srcScaleOff+nScales])
		}
	}
	return nil
}

func (o *CPUExpertPtrOracle) SyncExpertStream() error {
	return nil
}

func (o *CPUExpertPtrOracle) ExpertMatVecIndirect(
	tbl *ExpertPtrHALTable,
	expertRows, inCols int,
	dtype Dtype,
	ids []int32,
	x []float32,
	xStride int,
	y []float32,
	k int,
	scale []float32,
	situ *Ink2Situ,
) error {
	if tbl == nil || tbl.Freed {
		return fmt.Errorf("expert_ptr_hal: invalid or freed pointer table")
	}
	if k < 0 {
		return fmt.Errorf("expert_ptr_hal: negative k=%d", k)
	}
	if k == 0 {
		return nil
	}
	if expertRows <= 0 || inCols <= 0 {
		return fmt.Errorf("expert_ptr_hal: invalid expert shape [%d, %d]", expertRows, inCols)
	}
	if len(ids) < k {
		return fmt.Errorf("expert_ptr_hal: ids len %d < k %d", len(ids), k)
	}
	if len(y) < k*expertRows {
		return fmt.Errorf("expert_ptr_hal: y len %d < k*expertRows %d", len(y), k*expertRows)
	}
	if xStride == ExpertXShared {
		xStride = 0
	} else if xStride <= 0 {
		xStride = inCols
	}

	for s := 0; s < k; s++ {
		eid := int(ids[s])
		if eid < 0 || eid >= len(tbl.Entries) {
			return fmt.Errorf("expert_ptr_hal: expert id %d out of range [0, %d)", eid, len(tbl.Entries))
		}
		entry := tbl.Entries[eid]
		expertW, err := sliceExpertTensor(o.be, entry, expertRows, inCols, dtype)
		if err != nil {
			return fmt.Errorf("expert_ptr_hal: slot %d (expert %d): %w", s, eid, err)
		}

		xOff := s * xStride
		var xVec []float32
		if situ != nil {
			if xOff+2*situ.Width > len(x) {
				return fmt.Errorf("expert_ptr_hal: x len %d too small for situ slot %d", len(x), s)
			}
			if situ.Width != inCols {
				return fmt.Errorf("expert_ptr_hal: situ width %d != inCols %d", situ.Width, inCols)
			}
			xVec = make([]float32, inCols)
			for j := 0; j < situ.Width; j++ {
				g := float64(x[xOff+j])
				u := float64(x[xOff+situ.Width+j])
				a := situ.Beta * math.Tanh(g/situ.Beta) * (1.0 / (1.0 + math.Exp(-g)))
				if situ.LinearBeta > 0 {
					u = situ.LinearBeta * math.Tanh(u/situ.LinearBeta)
				}
				xVec[j] = float32(a * u)
			}
		} else {
			if xOff+inCols > len(x) {
				return fmt.Errorf("expert_ptr_hal: x len %d too small for slot %d", len(x), s)
			}
			xVec = x[xOff : xOff+inCols]
		}

		xT := NewF32(o.be, []int{inCols}, xVec)
		outT := o.be.MatMul(expertW, xT)
		outF := o.be.Read(outT)
		yOff := s * expertRows
		if len(scale) > 0 {
			if eid >= len(scale) {
				return fmt.Errorf("expert_ptr_hal: scale len %d <= expert %d", len(scale), eid)
			}
			sc := scale[eid]
			for r := 0; r < expertRows; r++ {
				y[yOff+r] = outF[r] * sc
			}
		} else {
			copy(y[yOff:yOff+expertRows], outF[:expertRows])
		}
	}
	return nil
}

func sliceExpertTensor(be Backend, entry ExpertSlotAddr, expertRows, inCols int, dtype Dtype) (Tensor, error) {
	hb, ok := entry.Backing.buf.(HostBuffer)
	if !ok {
		return Tensor{}, fmt.Errorf("backing tensor has no HostBuffer")
	}
	if entry.Backing.Dtype != dtype {
		return Tensor{}, fmt.Errorf("backing dtype %v != expected %v", entry.Backing.Dtype, dtype)
	}
	elems := expertRows * inCols
	switch dtype {
	case F32:
		if entry.OffsetBytes%4 != 0 {
			return Tensor{}, fmt.Errorf("unaligned f32 offset %d", entry.OffsetBytes)
		}
		off := entry.OffsetBytes / 4
		f := hb.F32()
		if off < 0 || off+elems > len(f) {
			return Tensor{}, fmt.Errorf("f32 slice [%d:%d] out of bounds (len=%d)", off, off+elems, len(f))
		}
		return NewF32(be, []int{expertRows, inCols}, f[off:off+elems]), nil
	case Q8_0:
		q := entry.Backing.Quant
		if q == nil || q.Block <= 0 {
			return Tensor{}, fmt.Errorf("q8_0 backing missing QuantSpec")
		}
		codes := hb.I8()
		off := entry.OffsetBytes
		if off < 0 || off+elems > len(codes) {
			return Tensor{}, fmt.Errorf("q8_0 slice [%d:%d] out of bounds (len=%d)", off, off+elems, len(codes))
		}
		scaleOff := off / q.Block
		nScales := elems / q.Block
		if scaleOff+nScales > len(q.Scale) {
			return Tensor{}, fmt.Errorf("q8_0 scale slice [%d:%d] out of bounds (len=%d)", scaleOff, scaleOff+nScales, len(q.Scale))
		}
		return NewQ8(be, []int{expertRows, inCols}, codes[off:off+elems], q.Scale[scaleOff:scaleOff+nScales], q.Block), nil
	default:
		codes := hb.I8()
		rows := 0
		if len(entry.Backing.Shape) == 2 {
			rows = entry.Backing.Shape[0]
		}
		if rows <= 0 || len(codes)%rows != 0 {
			return Tensor{}, fmt.Errorf("unsupported oracle dtype %v", dtype)
		}
		n := expertRows * (len(codes) / rows)
		off := entry.OffsetBytes
		if off < 0 || off+n > len(codes) {
			return Tensor{}, fmt.Errorf("%v slice [%d:%d] out of bounds (len=%d)", dtype, off, off+n, len(codes))
		}
		raw := unsafe.Slice((*byte)(unsafe.Pointer(&codes[off])), n)
		t, ok := NewPackedHostTensor(be, dtype, []int{expertRows, inCols}, raw)
		if !ok {
			return Tensor{}, fmt.Errorf("unsupported oracle dtype %v", dtype)
		}
		return t, nil
	}
}
