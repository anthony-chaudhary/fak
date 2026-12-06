//go:build vulkan && (windows || linux) && cgo

package compute

import (
	"github.com/anthony-chaudhary/fak/internal/compute/strix"
	"log"
	"os"
	"strconv"
	"strings"
	"unsafe"
)

func (v *vulkanBackend) homeCapLocked() int64 {
	if v.budgetBytes <= 0 {
		return 0
	}
	capBytes := v.budgetBytes / 4
	const maxHomeCap = int64(512 << 20)
	if capBytes > maxHomeCap {
		capBytes = maxHomeCap
	}
	return capBytes
}

func (v *vulkanBackend) configureVulkanQ4K(profile, stage bool) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	v.q4kProfile = profile
	v.q4kStage = stage
}

// selectQ4KFusionLocked selects unchanged Q4_K composition unless P=1, both pipelines exist, and opt-in is set.
func (v *vulkanBackend) selectQ4KFusionLocked(P int) bool {
	if v.forceScalarQ4K {
		return false
	}
	if P != 1 {
		return false
	}
	if !v.haveQ4KFusedRMSNormMatMul2 || !v.haveQ4KFusedSwiGLUMatMulAdd {
		return false
	}
	return q4kFusionOptIn()
}

func (v *vulkanBackend) VulkanDebugTransientSnapshot() (buffers int, bytes int64) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	for _, b := range v.transient {
		if b != nil && b.ptr != nil {
			buffers++
			bytes += int64(b.n)
		}
	}
	return buffers, bytes
}

type vulkanGDNConfigurer interface {
	configureVulkanGDN(disableVector bool)
}

func ConfigureVulkanGDN(backend Backend, disableVector bool) bool {
	cfg, ok := backend.(vulkanGDNConfigurer)
	if !ok {
		return false
	}
	cfg.configureVulkanGDN(disableVector)
	return true
}

func (v *vulkanBackend) configureVulkanGDN(disableVector bool) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	v.disableVectorGDN = disableVector
}

func vulkanBudgetBytes(totalDeviceLocal int64) int64 {
	return resolveGPUBudgetBytes(os.Getenv("FAK_GPU_BUDGET_MB"), totalDeviceLocal, totalDeviceLocal > 0)
}

type VulkanWeightArenaStats struct {
	MemoryAllocations uint64 `json:"memory_allocations"`
	BufferBindings    uint64 `json:"buffer_bindings"`
	ReservedBytes     uint64 `json:"reserved_bytes"`
	LiveBytes         uint64 `json:"live_bytes"`
	PeakReservedBytes uint64 `json:"peak_reserved_bytes"`
}

func (v *vulkanBackend) VulkanWeightArenaStats() VulkanWeightArenaStats {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	return v.weightArenaStatsLocked()
}

func (v *vulkanBackend) VulkanWeightArenaCounters() (memoryAllocations, bufferBindings, reservedBytes, liveBytes, peakReservedBytes uint64) {
	stats := v.VulkanWeightArenaStats()
	return stats.MemoryAllocations, stats.BufferBindings, stats.ReservedBytes, stats.LiveBytes, stats.PeakReservedBytes
}

func (b *vulkanBuf) Ready() bool { return true }

var _ TensorCloner = (*vulkanBackend)(nil)

const vulkanGoPoolBucketCap = 64

func (v *vulkanBackend) Recycle() {
	v.RetireRequestResources()
}

func (v *vulkanBackend) Name() string { return v.name }

func (v *vulkanBackend) Tier() string { return v.tier }

func (v *vulkanBackend) Class() CorrectnessClass { return Approx }

func (v *vulkanBackend) Caps() Caps {
	hostKnown := hostMemoryProbeKnown()
	return Caps{DeviceMemory: true, UploadDtype: v.haveQ8, CapacityProbe: v.totalMem > 0, HostCapacityProbe: hostKnown, BatchedPrefill: true, FusedAttn: true}
}

func (v *vulkanBackend) DeviceLocalCeiling() (ceiling int64, known bool) {
	if v == nil || v.totalMem <= 0 {
		return 0, false
	}
	return v.totalMem, true
}

func (v *vulkanBackend) MaxWeightBufferBytes() int64 {
	if v == nil {
		return 0
	}
	return v.maxBufferBytes
}

func (v *vulkanBackend) DeviceWeightBudget() (int64, bool) {
	if v == nil || v.budgetBytes <= 0 {
		return 0, false
	}
	return v.budgetBytes, true
}

func (v *vulkanBackend) HostMemory() (total, free int64, known bool) {
	return hostSystemMemory()
}

func (v *vulkanBackend) DedicatedVRAMCarveout() (int64, bool) {
	if v == nil {
		return 0, false
	}
	return hostDedicatedVRAMCarveout(v)
}

func (v *vulkanBackend) FlushBatch() {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	v.flushBatchLocked(false)
}

func (v *vulkanBackend) CycleBatch() {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	v.flushBatchLocked(true)
	v.batchNodeSeq = 0
	vulkanBatchLedger().begin()
}

func (v *vulkanBackend) bufferIdentity(t Tensor) int64 {
	if t.buf == nil {
		return 0
	}
	b, ok := t.buf.(*vulkanBuf)
	if !ok || b == nil || b.ptr == nil {
		return 0
	}
	return int64(uintptr(b.ptr))
}

func (v *vulkanBackend) checkResourceCap(nbytes int, what string) {
	if what == "" {
		what = "storage buffer"
	}
	if singleResourceCapExceeded(nbytes, v.maxBufferBytes) {
		panic(formatVulkanResourceCapError(what, nbytes, v.maxBufferBytes, v.maxStorageBufferRange, v.maxMemoryAllocationSize))
	}
}

func (v *vulkanBackend) dalloc(nbytes int) *vulkanBuf {
	return v.dallocFor(nbytes, "storage buffer")
}

func (v *vulkanBackend) dallocFor(nbytes int, what string) *vulkanBuf {
	return v.dallocForClass(nbytes, memoryClassForVulkanAlloc(what), what)
}

func (v *vulkanBackend) dallocHostVis(nbytes int) *vulkanBuf {
	return v.dallocHostVisFor(nbytes, "host-visible storage buffer")
}

func (v *vulkanBackend) dallocWeight(nbytes int) *vulkanBuf {
	return v.dallocWeightFor(nbytes, "weight buffer")
}

func (v *vulkanBackend) dallocKVFor(nbytes int, what string) *vulkanBuf {
	if what == "" {
		what = "KV cache buffer"
	}
	return v.dallocForClass(nbytes, MemoryKVCache, what)
}

func memoryClassForVulkanAlloc(what string) MemoryClass {
	what = strings.ToLower(what)
	switch {
	case strings.Contains(what, "kv"):
		return MemoryKVCache
	case strings.Contains(what, "transient"):
		return MemoryScratchpad
	case strings.Contains(what, "weight"):
		return MemoryWeights
	case strings.Contains(what, "host-visible"):
		return MemoryOffload
	default:
		return MemoryUnknown
	}
}

func (v *vulkanBackend) accountWeightPlacement(buf *vulkanBuf, nbytes int) {
	if v.budgetBytes == 0 || buf == nil || buf.ptr == nil {
		return
	}
	if v.debugBufferDeviceLocal(buf) {
		v.dlUsed += int64(nbytes)
		buf.budgetedWeightBytes = int64(nbytes)
		return
	}
	v.hostvisN++
	buf.hostVisibleWeight = true
}

func (v *vulkanBackend) dev(shape []int, dt Dtype) (Tensor, *vulkanBuf) {
	n := 1
	for _, d := range shape {
		n *= d
	}
	buf := v.dallocFor(n*dt.Bytes(), dt.String()+" tensor "+shapeText(shape))
	return makeTensor(v, dt, RowMajor, append([]int(nil), shape...), nil, buf), buf
}

func (v *vulkanBackend) devTr(shape []int, dt Dtype) (Tensor, *vulkanBuf) {
	n := 1
	for _, d := range shape {
		n *= d
	}
	b := v.dallocTransient(n * dt.Bytes())
	t := makeTensor(v, dt, RowMajor, append([]int(nil), shape...), nil, b)
	v.transient = append(v.transient, b)
	return t, b
}

func (v *vulkanBackend) Upload(t Tensor, as Dtype) Tensor {
	return v.uploadClass(t, as, MemoryWeights, "F32 weight tensor "+shapeText(t.Shape))
}

func (v *vulkanBackend) UploadClass(t Tensor, as Dtype, class MemoryClass, what string) Tensor {
	if class == "" {
		class = MemoryUnknown
	}
	if what == "" {
		what = "F32 " + string(class) + " tensor " + shapeText(t.Shape)
	}
	return v.uploadClass(t, as, class, what)
}

func (v *vulkanBackend) uploadQ8WithOperations(shape []int, codes []int8, scales []float32, block int, allocate func(int, string) *vulkanBuf, upload func(unsafe.Pointer, unsafe.Pointer, int), release func(unsafe.Pointer)) Tensor {
	if !v.haveQ8 {
		panic("compute: vulkan Q8 upload requested but device lacks int8/8-bit-storage support")
	}
	if len(shape) != 2 {
		panic("compute: vulkan Q8 upload expects a 2D weight tensor")
	}
	out, in := shape[0], shape[1]
	if block != 32 || in%block != 0 {
		panic("compute: vulkan Q8 upload supports only Q8_0 block=32 with divisible input dim")
	}
	if len(codes) != out*in {
		panic("compute: vulkan Q8 code length does not match shape")
	}
	if len(scales) != out*(in/block) {
		panic("compute: vulkan Q8 scale length does not match shape")
	}
	chunks, chunked, ok := q8RowChunksForCap(out, in, block, v.maxBufferBytes)
	if !ok {
		rowBytes := in
		if scaleRowBytes := (in / block) * F32.Bytes(); scaleRowBytes > rowBytes {
			rowBytes = scaleRowBytes
		}
		panic(formatVulkanResourceCapError("Q8_0 weight row "+shapeText(shape), rowBytes, v.maxBufferBytes, v.maxStorageBufferRange, v.maxMemoryAllocationSize))
	}
	ownerCount := 2
	if chunked {
		ownerCount = 2 * len(chunks)
	}
	owners := make([]*vulkanBuf, 0, ownerCount)
	published := false
	defer func() {
		if published {
			return
		}
		for _, owner := range owners {
			ptr := owner.ptr
			owner.ptr = nil
			v.dlUsed -= owner.budgetedWeightBytes
			owner.budgetedWeightBytes = 0
			if owner.hostVisibleWeight {
				v.hostvisN--
				owner.hostVisibleWeight = false
			}
			if ptr != nil {
				func() {
					defer func() { _ = recover() }()
					release(ptr)
				}()
			}
		}
	}()
	alloc := func(bytes int, site string) *vulkanBuf {
		owner := allocate(bytes, site)
		owners = append(owners, owner)
		return owner
	}
	if chunked {
		result := v.uploadQ8ChunksWithOperations(shape, codes, scales, block, chunks, alloc, upload)
		published = true
		return result
	}
	shapeName := shapeText(shape)
	codeBuf := alloc(len(codes), "Q8_0 weight code buffer "+shapeName)
	scaleBuf := alloc(len(scales)*F32.Bytes(), "Q8_0 weight scale buffer "+shapeName)
	if len(codes) > 0 {
		upload(codeBuf.ptr, unsafe.Pointer(&codes[0]), len(codes))
	}
	if len(scales) > 0 {
		upload(scaleBuf.ptr, unsafe.Pointer(&scales[0]), len(scales)*F32.Bytes())
	}
	q := &QuantSpec{Block: block, Axis: 2, Bits: 8, Symmetric: true}
	buf := &vulkanBuf{
		ptr:                 codeBuf.ptr,
		n:                   codeBuf.n,
		class:               codeBuf.class,
		scalePtr:            scaleBuf.ptr,
		scaleN:              scaleBuf.n,
		budgetedWeightBytes: codeBuf.budgetedWeightBytes,
		hostVisibleWeight:   codeBuf.hostVisibleWeight,
		scaleBudgetedBytes:  scaleBuf.budgetedWeightBytes,
		scaleHostVisible:    scaleBuf.hostVisibleWeight,
	}
	result := makeTensor(v, Q8_0, RowMajor, append([]int(nil), shape...), q, buf)
	published = true
	return result
}

func (v *vulkanBackend) uploadQ8ChunksWithOperations(shape []int, codes []int8, scales []float32, block int, chunks []q8RowChunk, alloc func(int, string) *vulkanBuf, upload func(unsafe.Pointer, unsafe.Pointer, int)) Tensor {
	out, in := shape[0], shape[1]
	scaleCols := in / block
	shapeName := shapeText(shape)
	buf := &vulkanBuf{q8Chunks: make([]vulkanQ8Chunk, 0, len(chunks))}
	for i, chunk := range chunks {
		codeStart := chunk.start * in
		codeEnd := codeStart + chunk.rows*in
		scaleStart := chunk.start * scaleCols
		scaleEnd := scaleStart + chunk.rows*scaleCols
		codeLabel := "Q8_0 weight code chunk " + strconv.Itoa(i) + " rows " + strconv.Itoa(chunk.start) + ":" + strconv.Itoa(chunk.start+chunk.rows) + " " + shapeName
		scaleLabel := "Q8_0 weight scale chunk " + strconv.Itoa(i) + " rows " + strconv.Itoa(chunk.start) + ":" + strconv.Itoa(chunk.start+chunk.rows) + " " + shapeName
		codeBuf := alloc(codeEnd-codeStart, codeLabel)
		scaleBuf := alloc((scaleEnd-scaleStart)*F32.Bytes(), scaleLabel)
		if codeEnd > codeStart {
			upload(codeBuf.ptr, unsafe.Pointer(&codes[codeStart]), codeEnd-codeStart)
		}
		if scaleEnd > scaleStart {
			upload(scaleBuf.ptr, unsafe.Pointer(&scales[scaleStart]), (scaleEnd-scaleStart)*F32.Bytes())
		}
		buf.q8Chunks = append(buf.q8Chunks, vulkanQ8Chunk{
			rowStart:            chunk.start,
			rows:                chunk.rows,
			ptr:                 codeBuf.ptr,
			n:                   codeBuf.n,
			scalePtr:            scaleBuf.ptr,
			scaleN:              scaleBuf.n,
			budgetedWeightBytes: codeBuf.budgetedWeightBytes,
			hostVisibleWeight:   codeBuf.hostVisibleWeight,
			scaleBudgetedBytes:  scaleBuf.budgetedWeightBytes,
			scaleHostVisible:    scaleBuf.hostVisibleWeight,
		})
	}
	if out > 0 && len(buf.q8Chunks) == 0 {
		panic("compute: vulkan Q8 chunk upload produced no chunks")
	}
	q := &QuantSpec{Block: block, Axis: 2, Bits: 8, Symmetric: true}
	return makeTensor(v, Q8_0, RowMajor, append([]int(nil), shape...), q, buf)
}

func (v *vulkanBackend) Host(t Tensor) ([]float32, bool) {
	return hostF32(t)
}

func (v *vulkanBackend) freeQ8ChunksWithOperation(db *vulkanBuf, release func(unsafe.Pointer)) {
	for i := range db.q8Chunks {
		chunk := &db.q8Chunks[i]
		if chunk.scalePtr != nil {
			release(chunk.scalePtr)
			chunk.scalePtr = nil
			chunk.scaleN = 0
			if chunk.scaleBudgetedBytes > 0 {
				v.dlUsed -= chunk.scaleBudgetedBytes
				chunk.scaleBudgetedBytes = 0
			}
			if chunk.scaleHostVisible {
				if v.hostvisN > 0 {
					v.hostvisN--
				}
				chunk.scaleHostVisible = false
			}
		}
		if chunk.ptr != nil {
			release(chunk.ptr)
			chunk.ptr = nil
			chunk.n = 0
		}
		if chunk.budgetedWeightBytes > 0 {
			v.dlUsed -= chunk.budgetedWeightBytes
			if v.dlUsed < 0 {
				v.dlUsed = 0
			}
			chunk.budgetedWeightBytes = 0
		}
		if chunk.hostVisibleWeight {
			if v.hostvisN > 0 {
				v.hostvisN--
			}
			chunk.hostVisibleWeight = false
		}
	}
	db.q8Chunks = nil
}

func (v *vulkanBackend) vp(t Tensor) unsafe.Pointer { return t.buf.(*vulkanBuf).ptr }

func vulkanQ4KProfileHostVisible(hostVisibleWeight, deviceLocal bool) bool {
	return hostVisibleWeight || !deviceLocal
}

func (v *vulkanBackend) profileQ4KMatMulLocked(packedBytes int, hostVisibleWeight, deviceLocal bool) {
	if !v.q4kProfile {
		return
	}
	if vulkanQ4KProfileHostVisible(hostVisibleWeight, deviceLocal) {
		v.q4kHostVisibleCalls++
		v.q4kHostVisiblePackedBytes += int64(packedBytes)
	} else {
		v.q4kDeviceCalls++
		v.q4kDevicePackedBytes += int64(packedBytes)
	}
	if (v.q4kDeviceCalls+v.q4kHostVisibleCalls)%256 == 0 {
		log.Printf("compute: vulkan Q4_K profile device_calls=%d device_packed_bytes=%d host_visible_calls=%d host_visible_packed_bytes=%d",
			v.q4kDeviceCalls, v.q4kDevicePackedBytes, v.q4kHostVisibleCalls, v.q4kHostVisiblePackedBytes)
	}
}

func (v *vulkanBackend) VulkanDebugQ4KStageSnapshot() (enabled bool, capacity, calls, bytes, fallbacks int64) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	return v.q4kStage, v.q4kStageBytes, v.q4kStagedCalls, v.q4kStagedBytes, v.q4kStageFallbacks
}

func (v *vulkanBackend) VulkanDebugQ4KTensorHomeSnapshot() (hits, misses, bypasses int64, entries int, residentBytes, copiedBytes int64) {
	vulkanMu.Lock()
	defer vulkanMu.Unlock()
	return v.homeHits, v.homeMisses, v.homeBypasses, len(v.homes), v.homeBytes, v.homeCopied
}

const vulkanQ6KMaxIndex = uint64(1<<32 - 1)

const vulkanQ6KMaxCInt = uint64(1<<31 - 1)

func vulkanQ6KByteSizes(out, in int) (payload, resident int) {
	if out <= 0 || in <= 0 || in%256 != 0 {
		panic("compute: vulkan Q6_K requires positive [out,in] with in divisible by 256")
	}
	if uint64(out) > vulkanQ6KMaxCInt || uint64(in) > vulkanQ6KMaxCInt {
		panic("compute: vulkan Q6_K dimensions exceed the C int ABI")
	}
	blocksPerRow := uint64(in / 256)
	if uint64(out) > (vulkanQ6KMaxIndex/210)/blocksPerRow {
		panic("compute: vulkan Q6_K packed weight exceeds uint32 shader byte indexing")
	}
	blocks := uint64(out) * blocksPerRow
	payload64 := blocks * 210
	resident64 := (payload64 + 3) &^ 3
	if resident64 > vulkanQ6KMaxIndex {
		panic("compute: vulkan Q6_K padded weight exceeds uint32 shader byte indexing")
	}
	return int(payload64), int(resident64)
}

const vulkanQ5KMaxIndex = uint64(1<<32 - 1)

const vulkanQ5KMaxCInt = uint64(1<<31 - 1)

func vulkanQ5KByteSizes(out, in int) (payload, resident int) {
	if out <= 0 || in <= 0 || in%256 != 0 {
		panic("compute: vulkan Q5_K requires positive [out,in] with in divisible by 256")
	}
	if uint64(out) > vulkanQ5KMaxCInt || uint64(in) > vulkanQ5KMaxCInt {
		panic("compute: vulkan Q5_K dimensions exceed the C int ABI")
	}
	blocksPerRow := uint64(in / 256)
	if uint64(out) > (vulkanQ5KMaxIndex/176)/blocksPerRow {
		panic("compute: vulkan Q5_K packed weight exceeds uint32 shader byte indexing")
	}
	blocks := uint64(out) * blocksPerRow
	payload64 := blocks * 176
	resident64 := (payload64 + 3) &^ 3
	if resident64 > vulkanQ5KMaxIndex {
		panic("compute: vulkan Q5_K padded weight exceeds uint32 shader byte indexing")
	}
	return int(payload64), int(resident64)
}

const vulkanQ3KMaxIndex = uint64(1<<32 - 1)

const vulkanQ3KMaxCInt = uint64(1<<31 - 1)

func vulkanQ3KByteSizes(out, in int) (payload, resident int) {
	if out <= 0 || in <= 0 || in%q3kSuper != 0 {
		panic("compute: vulkan Q3_K requires positive [out,in] with in divisible by 256")
	}
	if uint64(out) > vulkanQ3KMaxCInt || uint64(in) > vulkanQ3KMaxCInt {
		panic("compute: vulkan Q3_K dimensions exceed the C int ABI")
	}
	blocksPerRow := uint64(in / q3kSuper)
	if uint64(out) > (vulkanQ3KMaxIndex/q3kSuperBlock)/blocksPerRow {
		panic("compute: vulkan Q3_K packed weight exceeds uint32 shader byte indexing")
	}
	blocks := uint64(out) * blocksPerRow
	payload64 := blocks * q3kSuperBlock
	resident64 := (payload64 + 3) &^ 3
	if resident64 > vulkanQ3KMaxIndex {
		panic("compute: vulkan Q3_K padded weight exceeds uint32 shader byte indexing")
	}
	return int(payload64), int(resident64)
}

func (v *vulkanBackend) SupportsDeviceWeightDtype(dt Dtype) bool {
	switch dt {
	case F32, Q8_0, Q4_K, Q6_K, Q5_K, Q3_K, Q2_K:
		return true
	default:
		return isRawIQ(dt)
	}
}

func (v *vulkanBackend) strixWave32DecodeGEMVRequested() bool {
	return strix.StrixDecodeGEMVDeviceRequested()
}

func (v *vulkanBackend) requireStrixWave32DecodeGEMV() error {
	if !isStrixHaloArch(v.tier) {
		return strix.ErrWave32GEMVDecodeUnavailable
	}
	toggle, kernel := strix.ResolveStrixDecodeGEMVDevice()
	if err := strix.RequireDecodeGEMVDevice(toggle); err != nil {
		return err
	}
	v.strixGEMVKernel = kernel
	return nil
}

func (v *vulkanBackend) strixWave32GEMVDecodeLocked(w, x, y Tensor, out, in int) {
	if v.strixGEMVKernel == nil || !v.strixGEMVKernel.Available() {
		panic("compute: vulkan " + strix.ErrWave32GEMVUnavailable.Error())
	}
	panic("compute: vulkan gfx1151 Wave32 decode GEMV launch path not wired in this build (see follow-on)")
}

func (v *vulkanBackend) q8WeightBufLocked(w Tensor, in int, op string) *vulkanBuf {
	if !v.haveQ8 {
		panic("compute: vulkan " + op + " requested but device lacks int8/8-bit-storage support")
	}
	if w.Dtype != Q8_0 || w.Quant == nil || w.Quant.Block != 32 || in%32 != 0 {
		panic("compute: vulkan " + op + " supports only Q8_0 block=32 with divisible input dim")
	}
	wb := w.buf.(*vulkanBuf)
	if len(wb.q8Chunks) > 0 {
		for _, chunk := range wb.q8Chunks {
			if chunk.ptr == nil || chunk.scalePtr == nil {
				panic("compute: vulkan " + op + " missing Q8 chunk device buffers")
			}
		}
		return wb
	}
	if wb.ptr == nil || wb.scalePtr == nil {
		panic("compute: vulkan " + op + " missing device scale buffer")
	}
	return wb
}
