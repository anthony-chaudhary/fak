// Package compute is the hardware-abstraction seam (HAL) for the in-kernel forward
// pass. Today the model in internal/model calls matRows / parMatRows / qMatRows /
// qGemm8 / rmsnorm / applyRopeRow / softmaxInPlace / silu / argmaxF32 as concrete
// package-level functions, over bare []float32, gated for non-x86 by a //go:build
// fork and for Q8 by a `bool`. That bakes seven hardware assumptions into the math
// itself (see HARDWARE-PORTABILITY in docs/explainers): float32-only, host-pointer
// aliasing, x86 build-tag dispatch, synchronous return-by-value, goroutine-only
// parallelism, row-major layout, eager full-RAM weight residency.
//
// This package lifts all seven *in the type system* so that adding a GPU / XPU / NPU
// / dataflow / WASM backend is a new Backend registration, never an edit to the
// forward loop. Day-1 only one backend exists — a pure-Go, scalar, allocation-by-
// value CPU *reference* (cpuref.go) whose kernels reproduce the model's exact
// reduction order, so when the model adopts the seam its bit-identity rungs (R2
// max|Δ|=0, R14 d==0, the HF argmax oracle) survive byte-for-byte. The reference is
// deliberately stdlib-only and free of unsafe / asm / cgo / os.Getenv, so it is also
// the portable floor every other target degrades to (it compiles to wasm unchanged).
//
// What is NEUTRALIZED in the contract (even with only CPU implemented):
//   - dtype monoculture  -> Dtype is a first-class enum on every Tensor + QuantSpec;
//     a weight's Dtype selects the kernel, collapsing the f32/Q8 "forward pass exists
//     twice" duplication into one dispatch. fp8 / MX / int4 / asymmetric-NPU schemes
//     are new Dtype+QuantSpec values, not a third clone.
//   - host-pointer aliasing -> a Tensor holds NO host pointer; host addressability is
//     reachable only by type-asserting its Buffer to HostBuffer (implemented solely by
//     the CPU backend) or via Backend.Host(t)->(_,false on a device). A device tensor
//     cannot be silently reinterpreted as a host slice.
//   - x86 build-tag dispatch -> Register/Pick is a runtime registry; Tier() is each
//     backend's PRIVATE capability probe (CPUID on x86, driver query on a GPU). Build
//     tags gate which backends COMPILE IN; the registry picks which one RUNS.
//   - synchronous return-by-value -> Buffer.Ready() + Caps.Async let a device backend
//     enqueue and return an unready Buffer, fencing only inside Read/Argmax. Argmax is
//     a first-class scalar-reduction op so greedy decode never copies the full logits
//     vector host-ward every step.
//   - goroutine-only parallelism -> the interface exposes WHOLE ops (MatMul, Attention),
//     never "split these rows across workers", so a device is free to express its own
//     intra-kernel parallelism. The reference's fork-join stays private to the backend.
//   - row-major-only -> Layout is a descriptor on every Tensor; a tensor-core backend
//     declares Tiled/ColMajor and repacks at Upload without the loop seeing it.
//   - eager full-RAM residency -> WeightSource lets a backend stream/stage weights
//     instead of os.ReadFile-ing the whole blob; Upload(t, as) narrows dtype at H2D.
//
// What is NOT yet lifted is tracked honestly in the known-open ledger in the doc, not
// hidden: each open assumption is tagged with the named seam that will close it.
package compute

// ---- Dtype ----------------------------------------------------------------------

// Dtype is the storage/compute element format of a Tensor — a first-class value, so the
// model's tensorMeta.Dtype string (parsed then discarded at weights.go:50 today) becomes
// real dispatch instead of an implicit `float32`. A weight's Dtype selects the matmul
// kernel; that is what collapses the f32/Q8 twin into one path.
type Dtype uint8

const (
	F32     Dtype = iota // IEEE binary32 — the reference currency
	F16                  // IEEE binary16 (device-native; widened at load today)
	BF16                 // bfloat16
	Q8_0                 // 8-bit, symmetric, per-block(32) scale — llama.cpp's block_q8_0
	I8                   // generic int8 (scheme in QuantSpec)
	I4                   // generic int4 / nibble-packed (scheme in QuantSpec)
	FP8                  // 8-bit float (E4M3/E5M2; variant in QuantSpec)
	Q4_K                 // llama.cpp k-quant: 256-elem super-block, f16 d+dmin, 6-bit sub-scales, 4-bit codes
	Q5_K                 // llama.cpp k-quant: 256-elem super-block, 176 raw bytes
	Q6_K                 // llama.cpp k-quant: 256-elem super-block, 210 raw bytes
	Q2_0                 // packed ternary: 2-bit codes (4/byte) in {-1,0,+1} · per-block(32) f32 scale (BitNet/prism-ml)
	Q2_K                 // llama.cpp k-quant: 256-elem super-block, 84 raw bytes
	Q3_K                 // llama.cpp k-quant: 256-elem super-block, 110 raw bytes
	IQ3_XXS              // llama.cpp i-quant: 256-elem super-block, 98 raw bytes
	IQ3_S                // llama.cpp i-quant: 256-elem super-block, 110 raw bytes
	IQ2_XXS              // llama.cpp i-quant: 256-elem super-block, 66 raw bytes
	FP4                  // FP4 is 4-bit E2M1 floating point, block-32 with an FP16/FP32 per-block scale (ROCmFP4).
	IQ4_XS               // llama.cpp i-quant: 256-elem super-block, 136 raw bytes (appended: values above are stable)
	IQ2_S                // llama.cpp i-quant: 256-elem super-block (05f; appended: values above are stable)
	IQ2_XS               // llama.cpp i-quant: 256-elem super-block (05f; appended: values above are stable)
	IQ1_S                // llama.cpp i-quant: 256-elem super-block (05f; appended: values above are stable)
	NVFP4                // NVIDIA NVFP4: packed E2M1 values with E4M3FN block scales and an FP32 global scale
	IQ1_M                // llama.cpp i-quant: 256-elem super-block, 56 raw bytes (appended: values above are stable)
	IQ4_NL               // llama.cpp non-linear 4-bit: 32-elem blocks of 18 bytes, carried as 8-block 144-byte super-blocks
	I3_GS                // INT3 gs64 bit-plane expert quant: 64-elem group, 24 raw plane bytes + per-group f32 scale (appended: values above are stable)
)

// Bytes is the per-element storage width. For sub-byte formats (I4) it reports the
// rounded-up byte cost of a single code; real packing is described by QuantSpec.
func (d Dtype) Bytes() int {
	switch d {
	case F32:
		return 4
	case F16, BF16:
		return 2
	case FP4:
		return 1
	default:
		return 1
	}
}

// String renders the dtype as its short lowercase tag (e.g. "f32", "q8_0"),
// or "dtype?" for an unknown value.
func (d Dtype) String() string {
	switch d {
	case F32:
		return "f32"
	case F16:
		return "f16"
	case BF16:
		return "bf16"
	case Q8_0:
		return "q8_0"
	case I8:
		return "i8"
	case I4:
		return "i4"
	case FP8:
		return "fp8"
	case Q4_K:
		return "q4_k"
	case Q5_K:
		return "q5_k"
	case Q6_K:
		return "q6_k"
	case Q2_0:
		return "q2_0"
	case Q2_K:
		return "q2_k"
	case Q3_K:
		return "q3_k"
	case IQ3_XXS:
		return "iq3_xxs"
	case IQ3_S:
		return "iq3_s"
	case IQ2_XXS:
		return "iq2_xxs"
	case FP4:
		return "fp4"
	case IQ4_XS:
		return "iq4_xs"
	case IQ1_S:
		return "iq1_s"
	case IQ2_XS:
		return "iq2_xs"
	case IQ2_S:
		return "iq2_s"
	case NVFP4:
		return "nvfp4"
	case IQ1_M:
		return "iq1_m"
	case IQ4_NL:
		return "iq4_nl"
	case I3_GS:
		return "i3_gs"
	default:
		return "dtype?"
	}
}

// Quantized reports whether the dtype needs a QuantSpec to be interpreted.
func (d Dtype) Quantized() bool {
	return d == Q8_0 || d == I8 || d == I4 || d == FP8 || d == Q4_K || d == Q5_K || d == Q6_K || d == Q2_0 || d == Q2_K || d == Q3_K || d == IQ3_XXS || d == IQ3_S || d == IQ2_XXS || d == FP4 || d == IQ4_XS || d == IQ2_S || d == IQ2_XS || d == IQ1_S || d == NVFP4 || d == IQ1_M || d == IQ4_NL || d == I3_GS
}

// ---- Layout ---------------------------------------------------------------------

// Layout is a physical-arrangement descriptor carried on every Tensor. The CPU
// reference honors only RowMajor; the field exists so a cuBLAS/tensor-core backend can
// declare ColMajor or a vendor Tiled format and repack at Upload time, without the
// forward loop ever indexing the bytes itself.
type Layout uint8

const (
	RowMajor Layout = iota
	ColMajor
	Tiled // backend-private blocked layout (shape semantics unchanged)
)

// ---- QuantSpec ------------------------------------------------------------------

// QuantSpec generalizes the hardcoded q8Tensor{d, qBlk==32}: it describes the
// quantization scheme richly enough for the formats accelerators actually use —
// asymmetric (zero-point), per-channel or per-block, sub-byte packing, calibrated
// static activation scales — so a new scheme is data, not a new code path. The CPU
// reference uses {Block:32, Bits:8, Symmetric:true} (exactly Q8_0).
type QuantSpec struct {
	Block     int       // group size sharing one scale (32 for Q8_0); 0 = per-tensor
	Axis      uint8     // 0=per-tensor 1=per-channel 2=per-block
	Bits      uint8     // 4 | 8
	Symmetric bool      // true => ZeroPoint unused
	Scale     []float32 // per-group scales (the q8Tensor.d analogue)
	ZeroPoint []int32   // per-group zero points; nil when Symmetric
	// StaticAct marks that activation scales are calibrated offline (an edge-NPU need)
	// rather than recomputed per token; the reference ignores it (always dynamic).
	StaticAct bool
}

// ---- Tensor / Buffer ------------------------------------------------------------

// Buffer is opaque, backend-owned storage: a host slice on the CPU reference, a VRAM
// allocation id on a GPU, a future on an async backend. The forward loop NEVER
// dereferences it — it touches data only through Backend methods. Ready() is true once
// the value is materialized (always true on a synchronous backend; false on an async
// device until its producing kernel has been fenced).
type Buffer interface {
	Ready() bool
}

// HostBuffer is the host-addressable Buffer, implemented ONLY by the CPU reference
// backend. Because the accessor lives here and not on Tensor, a device tensor (whose
// Buffer is not a HostBuffer) cannot be reinterpreted as a host slice by construction —
// this is the type-level fix for the unsafe.Slice host-pointer aliasing assumption. It
// deliberately exposes no unsafe.Pointer, so the contract stays wasm-clean.
type HostBuffer interface {
	Buffer
	F32() []float32 // valid when the owning Tensor's Dtype is a float format
	I8() []int8     // valid when the owning Tensor's Dtype is an int/quant format
}

// Tensor is the value type that replaces a bare []float32 at the seam. It carries its
// dtype/layout/shape and (for quantized dtypes) its QuantSpec, but holds NO host
// pointer — only an opaque Buffer and a reference to the backend that owns it. Two
// tensors are interchangeable across the loop regardless of where their bytes live.
type Tensor struct {
	Dtype  Dtype
	Layout Layout
	Shape  []int
	Quant  *QuantSpec // non-nil iff Dtype.Quantized()
	buf    Buffer
	be     Backend
}

// Buf exposes the opaque storage handle (e.g. so a backend can recover its own
// HostBuffer). It is intentionally the only door to the bytes, and only the owning
// backend knows how to open it.
func (t Tensor) Buf() Buffer      { return t.buf }
func (t Tensor) Backend() Backend { return t.be }
func (t Tensor) Ready() bool {
	if t.buf == nil {
		return false
	}
	return t.buf.Ready()
}

// Numel is the product of the shape (0-dim tensor => 1).
func (t Tensor) Numel() int {
	n := 1
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

// makeTensor is the backend-internal constructor (backends in this package use it; the
// public entry for host data is Backend.Upload / the cpuref host constructors).
func makeTensor(be Backend, dt Dtype, layout Layout, shape []int, q *QuantSpec, buf Buffer) Tensor {
	return Tensor{Dtype: dt, Layout: layout, Shape: shape, Quant: q, buf: buf, be: be}
}

func hostF32(t Tensor) ([]float32, bool) {
	hb, ok := t.buf.(*hostBuf)
	if !ok || hb.f32 == nil {
		return nil, false
	}
	return hb.f32, true
}

func kvResidentBytes(layers, positions int, layerLengths func(int) (keys, rawKeys, values int)) int64 {
	var floats int64
	for layer := 0; layer < layers; layer++ {
		keys, rawKeys, values := layerLengths(layer)
		floats += int64(keys + rawKeys + values)
	}
	return floats*int64(F32.Bytes()) + int64(positions)*8
}

// ---- Correctness class ----------------------------------------------------------

// CorrectnessClass is typed so the bit-identity contract cannot silently rot. Only a
// Reference backend may be held to the exact rungs (max|Δ|=0 R2/R14 and the HF argmax
// oracle); every Approx backend (the Q8 lane, and every future device) is held to the
// looser argmax-exact + logit-cosine gate, with a per-backend cosine threshold. The
// test harness asserts the class (see RequireReference), so it is mechanically
// impossible to expect bit-identity of a device, or to promote a device to reference.
type CorrectnessClass uint8

const (
	Reference CorrectnessClass = iota
	Approx
)

// String renders the correctness class as "reference" or "approx".
func (c CorrectnessClass) String() string {
	if c == Reference {
		return "reference"
	}
	return "approx"
}

// ---- Capabilities ---------------------------------------------------------------

// Caps advertises OPTIONAL capabilities a backend supports, so the core interface can
// assume none of them. A backend that fuses attention, compiles a whole graph (the
// seam dataflow/wafer chips need), or runs async opts in here; the forward loop
// type-asserts for a capability and falls back to the synchronous core when absent —
// which makes every backend combination correct-by-construction.
type Caps struct {
	Async        bool // methods enqueue and return unready Buffers; sole host fence is Read/Argmax
	FusedAttn    bool // can lower Attention to one flash/paged-attention kernel
	FusedFFN     bool // can fuse RMSNorm->gate/up->SwiGLU->down (an edge-NPU coarse menu)
	GraphCompile bool // can consume a recorded op-list as a static placeable graph
	UploadDtype  bool // Upload honors `as` (narrows weights at H2D); CPU reference ignores it
	DeviceMemory bool // resident tensors are NOT host-addressable (Host returns false)
	Collective   bool // implements CollectiveBackend (AllReduceSum/AllGather/ReduceScatter over device tensors — the tensor-parallel cross-rank seam)
	// CapacityProbe advertises that the backend implements DeviceCapacity — it can REPORT
	// the finite, exhaustible size of the memory it owns (total/free bytes). It is the
	// report half of the hardware-CAPACITY bridge, the eighth assumption the HAL lifts at
	// the type level (the first seven are hardware SHAPE; this one is hardware LIMIT). The
	// core interface assumes it absent: DeviceMemoryInfo/FitsOnDevice fail OPEN (unknown,
	// proceed) on a backend that does not set it, so the portable floor never blocks. See
	// capacity.go and docs/explainers/hardware-limits-and-capacity.md.
	CapacityProbe     bool
	HostCapacityProbe bool // implements HostCapacity for host-scoped offload/DDR demands; absent means fail open
	BatchedPrefill    bool // implements BatchedPrefillBackend (PrefillBatch) for prompt panelization (#11036)
	ConcurrentStreams bool // supports per-session non-blocking streams + isolated transient/fence state (#13986)
}

// ConcurrentStreamProvider is an OPTIONAL capability a backend implements when
// Caps().ConcurrentStreams is true. NewStream returns a Backend whose device ops
// execute on an independent session stream with isolated transient buffers and fence
// state, plus a close function that releases the session's stream and library handles.
type ConcurrentStreamProvider interface {
	NewStream() (Backend, func(), error)
}

// ---- KV store -------------------------------------------------------------------

// KVConfig is the minimal cache geometry the KVStore needs (mirrors the fields of
// model.Config the cache uses), passed explicitly so the backend holds no model state.
// Precision names the storage density tier (see kvprecision.go); its zero value is
// KVPrecisionF32, so a config that does not set it estimates byte-identically to before
// the tier existed.
type KVConfig struct {
	NumLayers  int
	NumKVHeads int
	HeadDim    int
	RopeTheta  float64
	Precision  KVPrecision
	// WindowPerLayer is the OPTIONAL per-layer sliding-attention bound (one entry per
	// layer, in layer order) for an interleaved local/global checkpoint. A positive
	// entry caps how many positions that layer can ever attend to — and therefore how
	// many it must keep resident; a NON-POSITIVE entry (and any layer past the end of
	// the slice) means full attention, the same "no window" spelling
	// kvbudget.LayerProfile.Window uses, so a projection can hand the two the identical
	// slice. Nil (the zero value) is the uniform case: EstimateKVStoreBytes then takes
	// its untouched NumLayers x tokens expression and is byte-identical to before this
	// field existed, exactly as Precision's zero value is.
	//
	// This is PLANNING geometry only — no KVStore implementation reads it, so setting it
	// never changes what a backend allocates, only what the planner charges. It is
	// therefore only safe to populate when the cache genuinely drops aged-out positions
	// on a windowed layer; see model.Config.ContextSizeConfig for the gate that decides.
	WindowPerLayer []int
	// GraphCapture marks a session the model's capture-eligibility predicate admits to
	// CUDA-graph decode replay. Only such a session's device KV is preallocated to the
	// fixed graph capacity (see PlanGraphKVPrealloc); every other session stays growable,
	// so enabling graphs never charges fixed VRAM to a model that cannot capture.
	GraphCapture bool
}

// KVStore is the interface the kernel-owned attention cache lives behind — the one
// device-resident-state seam, shipped from day 1 rather than deferred (it is a GPU/NPU
// backend's single most important seam: device KV must not be a raw [][]float32). The
// CPU reference impl wraps the existing flat row-major slices verbatim, so Evict's
// single-rotation re-RoPE and Clone stay bit-exact and the kvmmu quarantine witness
// (evict == never-saw, max|Δ|=0) is untouched. KeysView/ValuesView hand back a Tensor
// (a host view on CPU, a device handle elsewhere) so attention never reaches into the
// raw storage.
type KVStore interface {
	// AppendKV records one position: kRaw is pre-RoPE K (kept so Evict can reposition a
	// survivor in a single rotation), kRoPE is post-RoPE K, v is the value row.
	AppendKV(layer int, kRaw, kRoPE, v Tensor, pos int)
	Len() int
	KeysView(layer int) Tensor   // flat [pos, nKV*hd] post-RoPE keys
	ValuesView(layer int) Tensor // flat [pos, nKV*hd] values
	Pos() []int                  // absolute position of each cached entry
	// Evict removes [from, from+n) from every layer and compacts survivors so the cache
	// is byte-for-byte what it would be had the span never been seen (the KV quarantine
	// primitive). Returns positions removed.
	Evict(from, n int) int
	Clone() KVStore       // deep copy for prefix reuse (the vDSO payoff)
	ResidentBytes() int64 // owned KV payload from metadata only; never copies device data
	Free()                // release externally owned residency; host implementations may no-op
}

// KVGeometry is the optional shape side-channel for KVStore implementations that are not
// a backend's private concrete type. Attention needs the KV head count and head width to
// slice q/k/v rows; paged host-backed stores provide that geometry while still satisfying
// the same KVStore view contract.
type KVGeometry interface {
	KVConfig() KVConfig
}

// ---- WeightSource ---------------------------------------------------------------

// WeightSource is how a backend obtains a weight by name, so weights need not be a
// single host-resident f32 blob. The CPU reference implements it as today's behavior
// (a view into the slurped blob); a GPU/NPU/wasm backend implements it as a stream or a
// pre-staged device-native buffer — lifting the eager-full-RAM-residency assumption at
// the type level. `want` lets the backend request a narrower dtype at materialization.
type WeightSource interface {
	Weight(name string, want Dtype) (Tensor, error)
}

// ---- Backend --------------------------------------------------------------------

// Backend is the small whole-op interface the forward loop targets. Shapes are implicit
// in the Tensors; attention attributes (causal/grp/scale) are PARAMETERS, never host
// loop bounds, so a vendor attention primitive consumes them directly. Every method on
// the CPU reference delegates to the model's exact arithmetic (see cpuref.go), so
// routing the loop through this interface adds only a method indirection, not a numeric
// change.
// TensorCloner is the optional device-to-device snapshot seam used by stateful
// backend sessions. Implementations must return an independently owned tensor with
// identical metadata and values; callers release it with Backend.Free. A backend that
// cannot clone without a host round trip should not implement this interface.
type TensorCloner interface {
	CloneTensor(Tensor) (Tensor, error)
}

// BackendResourceTeardown is implemented by backends that retain resources
// beyond a single operation. Teardown must be safe to call more than once.
type BackendResourceTeardown interface {
	TeardownResources() error
}

// BackendRequestRetirer is implemented by backends that need an explicit
// request-end fence before request-owned resources can be recycled safely.
type BackendRequestRetirer interface {
	RetireRequestResources()
}

// TeardownBackendResources releases resources owned by backend when it exposes
// the optional lifecycle contract. Stateless backends require no teardown.
func TeardownBackendResources(backend Backend) error {
	if teardown, ok := backend.(BackendResourceTeardown); ok {
		return teardown.TeardownResources()
	}
	return nil
}

// RetireBackendRequestResources releases request-owned resources when backend
// exposes the optional lifecycle contract. Backends without request-end state
// may rely on the legacy transient recycle hook instead.
func RetireBackendRequestResources(backend Backend) {
	if retire, ok := backend.(BackendRequestRetirer); ok {
		retire.RetireRequestResources()
		return
	}
	if recycle, ok := backend.(interface{ Recycle() }); ok {
		recycle.Recycle()
	}
}

type Backend interface {
	Name() string            // stable id, e.g. "cpu-ref"
	Tier() string            // private capability probe result, e.g. "scalar","avx512","sm90"
	Class() CorrectnessClass // Reference or Approx (harness-enforced)
	Caps() Caps              // optional capabilities advertised

	// residency / dtype. CPU reference: Upload/Read are identity over the host slice.
	Upload(t Tensor, as Dtype) Tensor // host -> resident, optionally narrowing dtype
	Host(t Tensor) ([]float32, bool)  // host-addressable f32 view, or (nil,false) on a device
	Read(t Tensor) []float32          // resident -> host f32 (the only host fence on an async backend)
	Free(t Tensor)                    // release device storage (no-op on CPU)
	NewKV(cfg KVConfig) KVStore

	// primitives — dtype dispatched on the WEIGHT tensor where applicable.
	MatMul(w, x Tensor) Tensor               // y = x @ Wᵀ ; w [out,in], x [in] -> y [out]
	BatchedMatMul(w, X Tensor, P int) Tensor // prefill GEMM ; X [P,in] -> Y [P,out]
	RMSNorm(x, weight Tensor, eps float32) Tensor
	RoPE(x Tensor, pos, nHeads, headDim int, theta float64) Tensor // rotate each head; returns a new tensor
	SwiGLU(gate, up Tensor) Tensor                                 // silu(gate)*up
	AddInPlace(dst, src Tensor)                                    // residual: dst += src
	AddBias(dst, bias Tensor)                                      // dst += bias
	// Attention is one fused op: scores = (q·k)*scale over the causal window in kv,
	// softmax, ΣwV. causal/grp/scale are attributes a device lowers to flash/paged attn.
	Attention(q Tensor, kv KVStore, layer int, causal bool, grp int, scale float32) Tensor
	// Argmax is the scalar reduction so greedy decode never pulls the full logits host-ward.
	Argmax(logits Tensor) int
}

// RankUploader is an OPTIONAL extension for multi-device backends that need a host tensor
// placed on a specific rank before a CollectiveBackend call. Generic Upload has no rank
// parameter and remains the single-device path; model.BackendCollective type-asserts this
// interface and uses it only when present, so cpu-ref and non-collective backends are unchanged.
type RankUploader interface {
	UploadRank(t Tensor, as Dtype, rank int) (Tensor, error)
}

// PagedKVBackend is an OPTIONAL extension for backends that provide a device-side
// paged KVStore (reading K/V through a device block table without host materialization).
// Returned ok=false indicates the requested KVConfig geometry or precision cannot use
// the backend's device-side paged path.
type PagedKVBackend interface {
	NewPagedKV(cfg KVConfig) (KVStore, bool)
}

// Fence is the completion handle an AsyncUploader hands back for one in-flight transfer. It is
// the ONLY narrow host fence in the interface: Read fences the whole queue (and pulls bytes host-
// ward to do it), which is both too coarse to attribute a cost to and too expensive to use as a
// synchronisation primitive.
//
// Wait blocks until the transfer is visible to subsequent ops on the backend. Done is a
// non-blocking poll, and it is what makes OVERLAP observable rather than merely real: a fence
// already Done when its weight is finally demanded landed entirely underneath other work, which
// is the fraction the activated-expert prefetch (#5614) exists to grow and could not report.
//
// A Fence must be safe to Wait more than once, and Done must never report true before the
// transfer is visible — a fence that lies optimistic turns a prefetch into a data race.
type Fence interface {
	Wait()
	Done() bool
}

// AsyncUploader is an OPTIONAL extension for backends that can issue a host->device transfer
// without fencing the caller. Discovered by type assertion exactly like RankUploader and
// CollectiveInitializer: absent on cpu-ref and on every backend whose Upload is already
// synchronous, and an absent implementation never changes the forward loop.
//
// The point is not speed on its own — a backend whose Upload is internally async already
// overlaps. The point is that the caller gets a handle it can attribute time to, so staging a
// layer's routed top-k ahead of its first expert GEMM becomes a MEASURED overlap instead of an
// untunable hope. The returned Tensor must not be read or multiplied before its Fence is
// satisfied.
type AsyncUploader interface {
	UploadAsync(t Tensor, as Dtype) (Tensor, Fence)
}

// ClassedAsyncUploader is an OPTIONAL refinement of AsyncUploader for a backend that also honors
// placement (UploadClass). UploadAsyncClass is UploadAsync whose every allocation, async or
// synchronous fallback, is booked under class at site, exactly as UploadClass would book it. A
// caller that sizes itself from per-class accounting (the expert ring stages under MemoryOffload)
// may route a placement-aware backend through async only via this method: a plain UploadAsync
// allocation carries no class and would corrupt that accounting. A nil Fence means the transfer
// completed synchronously: there is nothing to await and nothing overlapped.
type ClassedAsyncUploader interface {
	AsyncUploader
	UploadAsyncClass(t Tensor, as Dtype, class MemoryClass, site string) (Tensor, Fence)
}

// MappedHostWeightUploader is an OPTIONAL capacity fallback for immutable
// packed weights. A successful upload returns an ordinary device-visible
// Tensor whose storage remains host-resident and pinned; maxBytes is a hard
// per-call bound. ok=false leaves the source untouched when mapped host memory
// is unavailable. Implementations must never apply this placement to mutable
// activations, scratch, or KV storage.
type MappedHostWeightUploader interface {
	UploadMappedHostWeight(t Tensor, as Dtype, maxBytes int64) (weight Tensor, ok bool, err error)
}

// CollectiveInitializer is an OPTIONAL extension for backends whose collective capability needs
// an explicit world-size bootstrap before Caps().Collective can honestly report true.
type CollectiveInitializer interface {
	InitCollective(world int) error
}

// ProcessGroupBackend is an OPTIONAL extension for backends that support forming a genuine
// MULTI-PROCESS device collective communicator (NCCL's ncclGetUniqueId/ncclCommInitRank
// bootstrap) — as opposed to CollectiveBackend's single-process, ncclCommInitAll shape. A
// sharded expert-parallel serve (one OS process per GPU, internal/model/serve_ep.go's topology)
// type-asserts the Backend for this and, when present, forms the process group once at startup
// (distributing the unique ID over an existing out-of-band channel, e.g.
// model.DistComm.BroadcastFromRoot) before the live decode's reduce sees any tensor — instead of
// falling back to the host DistComm reduce. Discovered exactly like CollectiveInitializer/
// RankUploader: an absent implementation never changes the forward loop.
type ProcessGroupBackend interface {
	// ProcessGroupUniqueID mints a fresh bootstrap ID (called ONCE, by the rank forming the
	// group — conventionally rank 0). The caller distributes the returned bytes to every other
	// rank out-of-band before every rank calls InitProcessGroup.
	ProcessGroupUniqueID() ([]byte, error)
	// InitProcessGroup joins this process to a `world`-rank group as `rank`, on device
	// `device`, using the IDENTICAL id every rank received. Blocks until every rank has joined.
	InitProcessGroup(id []byte, world, rank, device int) error
	// AllReduceSumPG in-place all-reduce-SUMs a SINGLE device tensor — this process's own
	// rank's part — across the process group. Unlike CollectiveBackend.AllReduceSum (every
	// rank's tensor passed in one in-process call), this process holds exactly one buffer on
	// exactly one device, the natural one-rank-per-process NCCL shape.
	AllReduceSumPG(t Tensor) (Tensor, error)
	// DestroyProcessGroup tears down this process's communicator (serve shutdown). Safe to
	// call when no group is active.
	DestroyProcessGroup()
}

// ---- CollectiveBackend (the tensor-parallel cross-rank seam) ---------------------
//
// CollectiveBackend is the OPTIONAL cross-rank reduction interface a backend implements to
// participate in tensor-parallel serving — the device-tensor counterpart of the model
// package's Collective (which reduces host []float32). It is discovered the way the doc
// describes every optional capability: the forward loop type-asserts the Backend for it
// (and a host may cheaply pre-check Caps().Collective), falling back to single-device when
// it is absent. Adding NCCL/RDMA collectives is then a backend that implements these two
// methods — never an edit to the forward loop.
//
// Why this lives at the HAL and not only in model.Collective: a real multi-GPU all-reduce
// runs over DEVICE-resident tensors on one communicator, so the parts a collective combines
// carry their owning Backend. That lets the reference reject a cross-backend reduction (a
// CUDA tensor cannot be reduced against a host tensor) — a fail-closed contract the host
// []float32 seam structurally cannot express. The CPU reference (cpu-ref) implements this as
// the single-box, exact default: AllReduceSum adds in rank order (bit-identical to the model
// package's sumPartialsRankOrder), AllGather concatenates in rank order, and ReduceScatter —
// the dual of AllGather — scatters that same rank-order sum into equal per-rank shards, so by
// construction AllReduceSum ≡ AllGather∘ReduceScatter. Because the parts and the reduction
// order are FIXED, a real collective swapped in behind this interface is correct only if it
// reproduces these bytes — the same invariant the model-side gate pins.
//
// The single-rank case (len(parts)==1) is the IDENTITY for both methods: it returns the lone
// part's data unchanged. This is the HAL twin of model.ForwardTP(ranks=1)==Forward — the
// "bit-exact vs the single-device path" rung, witnessable without any multi-GPU hardware.
type CollectiveBackend interface {
	Backend
	// AllReduceSum returns a new tensor that is the element-wise sum of the equal-length
	// per-rank partial tensors, added in rank order (parts[0] then += parts[r] for r=1..).
	// The fixed order makes the result deterministic and the row-parallel gate exact. It
	// fails closed on no parts, ragged partials, a non-F32 part, an unready part, or a part
	// owned by a different backend (the cross-backend reduction a real communicator rejects).
	AllReduceSum(parts []Tensor) (Tensor, error)
	// AllGather returns a new tensor that is the rank-ordered concatenation of the per-rank
	// shards (parts[0]‖parts[1]‖…). Shard lengths may differ (that is the point — gather
	// uneven bands). Same fail-closed contract as AllReduceSum, minus the equal-length rule.
	AllGather(parts []Tensor) (Tensor, error)
	// ReduceScatter performs the rank-order AllReduceSum of the equal-length partials and then
	// SCATTERS the result into len(parts) equal contiguous shards, returning shard r (the r-th
	// 1/P band of the reduced vector) to rank r. It is the dual of AllGather and the third
	// canonical Megatron collective: AllReduceSum ≡ AllGather∘ReduceScatter, the identity the
	// reference pins. Sequence-parallel TP uses it in place of the post-block AllReduce so each
	// rank retains only its 1/P slice of the activation — the activation-memory lever that lets
	// long-context tensor parallelism scale near-linearly instead of replicating the full
	// activation on every rank. The reduced length must divide evenly by the rank count (real
	// NCCL requires sendcount % nranks == 0); a ragged or indivisible input fails closed. The
	// same fail-closed contract as AllReduceSum otherwise, and single rank is the identity (one
	// shard equal to the lone part).
	ReduceScatter(parts []Tensor) ([]Tensor, error)
	// AllToAll redistributes the P = len(parts) equal-length per-rank vectors by the block
	// TRANSPOSE the layout-changing collectives need: each rank's length-N vector is read as P
	// contiguous shards of size N/P, and output rank r receives, in rank order, shard r from
	// EVERY input rank (out[r] = parts[0]'s shard r ‖ parts[1]'s shard r ‖ …). It is the fourth
	// canonical Megatron collective and the one ReduceScatter/AllGather cannot express: it moves
	// a DIFFERENT shard to each peer instead of reducing or concatenating one — the primitive that
	// turns a sequence-sharded activation into a head-sharded one (and an MoE expert dispatch into
	// its combine). Two structural identities make it self-checking, the AllToAll analogue of
	// AllReduceSum ≡ AllGather∘ReduceScatter: it is an INVOLUTION (AllToAll∘AllToAll == identity,
	// the transpose of a transpose), and ReduceScatter is recoverable as an AllToAll followed by a
	// local per-rank elementwise reduce — both byte-for-byte. The per-rank length must divide by
	// the rank count (real NCCL AllToAll requires sendcount % nranks == 0); the same fail-closed
	// contract as ReduceScatter otherwise, and single rank is the identity.
	AllToAll(parts []Tensor) ([]Tensor, error)
}

// ---- Registry -------------------------------------------------------------------
//
// The registry replaces the //go:build amd64 fork as the dispatch mechanism: backends
// self-register in init() (a slow device reserves its slot and comes up on first registry
// read, or earlier via StartBackendInit); the host picks one by name. The package deliberately does
// NOT read os.Getenv itself (it is empty on wasm and the package must stay portable) —
// the host resolves the name (from FAK_BACKEND on native, from a JS config on wasm) and
// passes it to Pick. Default() returns the Reference floor, which is always present.

var registry []Backend

// Register adds a backend to the registry. Called from a backend's init(). A second
// registration with the same Name replaces the first (so a test double can override).
func Register(b Backend) {
	registryMu.Lock()
	defer registryMu.Unlock()
	for i, e := range registry {
		if e.Name() == b.Name() {
			registry[i] = b
			return
		}
	}
	registry = append(registry, b)
}

// Registered returns the names of all registered backends, Reference first.
func Registered() []string {
	joinDeferredBackends()
	registryMu.RLock()
	defer registryMu.RUnlock()
	out := make([]string, 0, len(registry))
	for _, b := range registry {
		out = append(out, b.Name())
	}
	return out
}

// Lookup returns the backend named `name` without falling back. Hosts that expose a
// user-facing backend selector should use this rather than Pick so a typo cannot
// silently run on the Reference floor and masquerade as an accelerator result.
func Lookup(name string) (Backend, bool) {
	joinDeferredBackends()
	registryMu.RLock()
	defer registryMu.RUnlock()
	for _, b := range registry {
		if b.Name() == name {
			return b, true
		}
	}
	return nil, false
}

// Pick returns the backend named `name`, or Default() if name is "" or unknown. This is
// the runtime, ISA-neutral analogue of resolveTier()/FAK_QKERNEL — generalized across
// the whole device boundary rather than just x86 SIMD tiers.
func Pick(name string) Backend {
	if name != "" {
		if b, ok := Lookup(name); ok {
			return b
		}
	}
	return Default()
}

// Default returns the first registered Reference backend, else the first registered
// backend, else nil. The Reference is the portable floor every target degrades to.
func Default() Backend {
	joinDeferredBackends()
	registryMu.RLock()
	defer registryMu.RUnlock()
	for _, b := range registry {
		if b.Class() == Reference {
			return b
		}
	}
	if len(registry) > 0 {
		return registry[0]
	}
	return nil
}

// RequireReference reports whether b may be subjected to the exact bit-identity rungs.
// The test harness calls this before any max|Δ|=0 / argmax-oracle assertion, so the
// bit-identity scoping is mechanically enforced: an Approx (device/Q8) backend is never
// held to bit-identity, and a device can never be silently treated as the reference.
func RequireReference(b Backend) bool { return b != nil && b.Class() == Reference }

// RegionSlotKind is one operation in the small structured graph used by the
// graph-local mutable-slot promotion pass.
type RegionSlotKind string

const (
	RegionSlotConst   RegionSlotKind = "const"
	RegionSlotDeclare RegionSlotKind = "declare"
	RegionSlotLoad    RegionSlotKind = "load"
	RegionSlotStore   RegionSlotKind = "store"
	RegionSlotIf      RegionSlotKind = "if"
	RegionSlotLoop    RegionSlotKind = "loop"
	RegionSlotUnknown RegionSlotKind = "unknown"
)

// RegionSlotCarry names one slot threaded through a structured region. Argument
// is populated for loop block arguments; Output is the region result.
type RegionSlotCarry struct {
	Slot     string `json:"slot"`
	Input    string `json:"input"`
	Argument string `json:"argument,omitempty"`
	Output   string `json:"output"`
	Debug    string `json:"debug,omitempty"`
}

// RegionSlotOp represents either a leaf operation or a structured region.
// Then/Else are used by if; Body is used by loop and unknown regions.
type RegionSlotOp struct {
	Kind    RegionSlotKind    `json:"kind"`
	Name    string            `json:"name,omitempty"`
	Slot    string            `json:"slot,omitempty"`
	Value   string            `json:"value,omitempty"`
	Then    []RegionSlotOp    `json:"then,omitempty"`
	Else    []RegionSlotOp    `json:"else,omitempty"`
	Body    []RegionSlotOp    `json:"body,omitempty"`
	Debug   string            `json:"debug,omitempty"`
	Carries []RegionSlotCarry `json:"carries,omitempty"`
}

// RegionSlotGraph is the minimal structured graph contract shared by model
// transforms and compute lowering.
type RegionSlotGraph struct {
	Ops []RegionSlotOp `json:"ops"`
}

// RegionSlotPromotion records one promoted slot or why it remained memory-backed.
type RegionSlotPromotion struct {
	Slot   string `json:"slot"`
	Action string `json:"action"`
	Reason string `json:"reason,omitempty"`
}

// RegionSlotReceipt is a deterministic witness for mutable-slot promotion.
type RegionSlotReceipt struct {
	Promotions []RegionSlotPromotion `json:"promotions"`
}

// GraphArgumentDirection describes how a graph call uses one by-reference
// aggregate. InputOutput is a mutable argument whose final value can become a
// graph result after its initial value becomes an ordinary argument.
type GraphArgumentDirection string

const (
	GraphArgumentInput       GraphArgumentDirection = "input"
	GraphArgumentOutput      GraphArgumentDirection = "output"
	GraphArgumentInputOutput GraphArgumentDirection = "input-output"
)

// GraphArgumentPromotionAction is the selected graph ABI for one argument. The
// by-reference action is the existing ABI and is the fail-closed fallback.
type GraphArgumentPromotionAction string

const (
	GraphArgumentKeepByReference GraphArgumentPromotionAction = "keep-by-reference"
	GraphArgumentPromoteToValue  GraphArgumentPromotionAction = "promote-to-value"
	GraphArgumentPromoteToResult GraphArgumentPromotionAction = "promote-to-result"
	GraphArgumentPromoteToBoth   GraphArgumentPromotionAction = "promote-to-value-and-result"
)

// GraphArgumentPromotionCandidate contains the whole-program facts required to
// rewrite a by-reference graph argument. CompleteCallSCC means every reference
// in the candidate's strongly connected call component is a known direct call,
// so caller and callee signatures can be changed together.
type GraphArgumentPromotionCandidate struct {
	Name             string                 `json:"name"`
	Direction        GraphArgumentDirection `json:"direction"`
	SizeBytes        int                    `json:"size_bytes"`
	MaxSizeBytes     int                    `json:"max_size_bytes"`
	ByReference      bool                   `json:"by_reference"`
	Exported         bool                   `json:"exported,omitempty"`
	DirectCallUses   bool                   `json:"direct_call_uses"`
	CompleteCallSCC  bool                   `json:"complete_call_scc"`
	VolatileAccess   bool                   `json:"volatile_access,omitempty"`
	Captured         bool                   `json:"captured,omitempty"`
	Escapes          bool                   `json:"escapes,omitempty"`
	UnsafeProjection bool                   `json:"unsafe_projection,omitempty"`
}

// GraphArgumentPromotionSelection records the selected ABI or the exact reason
// the current by-reference ABI remains in use.
type GraphArgumentPromotionSelection struct {
	Name     string                       `json:"name"`
	Action   GraphArgumentPromotionAction `json:"action"`
	Eligible bool                         `json:"eligible"`
	Reason   string                       `json:"reason,omitempty"`
}

// KeepGraphArgumentByReference returns the current graph ABI explicitly. It is
// both the selector's conservative fallback and the compatibility oracle for
// callers that do not opt into argument promotion.
func KeepGraphArgumentByReference(name, reason string) GraphArgumentPromotionSelection {
	return GraphArgumentPromotionSelection{
		Name:   name,
		Action: GraphArgumentKeepByReference,
		Reason: reason,
	}
}

// SelectGraphArgumentPromotion chooses whether a graph caller/callee SCC may
// replace one by-reference aggregate with value arguments and/or SSA results.
// It fails closed: any missing proof retains the current by-reference ABI.
func SelectGraphArgumentPromotion(candidate GraphArgumentPromotionCandidate) GraphArgumentPromotionSelection {
	fallback := func(reason string) GraphArgumentPromotionSelection {
		return KeepGraphArgumentByReference(candidate.Name, reason)
	}

	switch {
	case !candidate.ByReference:
		return fallback("not-by-reference")
	case candidate.Exported:
		return fallback("exported")
	case !candidate.DirectCallUses:
		return fallback("non-direct-call-use")
	case !candidate.CompleteCallSCC:
		return fallback("incomplete-call-scc")
	case candidate.VolatileAccess:
		return fallback("volatile-access")
	case candidate.Captured:
		return fallback("captured")
	case candidate.Escapes:
		return fallback("escapes")
	case candidate.UnsafeProjection:
		return fallback("unsafe-projection")
	case candidate.SizeBytes <= 0:
		return fallback("invalid-size")
	case candidate.MaxSizeBytes <= 0:
		return fallback("invalid-size-limit")
	case candidate.SizeBytes > candidate.MaxSizeBytes:
		return fallback("oversized")
	}

	selection := GraphArgumentPromotionSelection{Name: candidate.Name, Eligible: true}
	switch candidate.Direction {
	case GraphArgumentInput:
		selection.Action = GraphArgumentPromoteToValue
	case GraphArgumentOutput:
		selection.Action = GraphArgumentPromoteToResult
	case GraphArgumentInputOutput:
		selection.Action = GraphArgumentPromoteToBoth
	default:
		return fallback("unsupported-direction")
	}
	return selection
}
