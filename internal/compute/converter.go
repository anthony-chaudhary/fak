package compute

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sort"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/computetrace"
)

// Converter moves a resident tensor from one Dtype to another, preserving shape
// semantics; a quantised result carries its own QuantSpec.
type Converter interface {
	From() Dtype
	To() Dtype
	Convert(be Backend, t Tensor) (Tensor, error)
}

// BackendConverter is an OPTIONAL Backend capability discovered by type assertion
// (like RankUploader or AsyncUploader) so a device backend can serve a fused or
// device-resident dtype conversion without changing the core Backend interface.
// Returning ok=false delegates to the package Converter registry; returning
// ok=true with a non-nil error fails closed without falling back.
type BackendConverter interface {
	ConvertTensor(t Tensor, as Dtype) (Tensor, bool, error)
}

// ConverterPair names a directed (From, To) dtype conversion in the registry.
type ConverterPair struct {
	From Dtype
	To   Dtype
}

// String renders the conversion pair as "<from>-><to>".
func (p ConverterPair) String() string {
	return p.From.String() + "->" + p.To.String()
}

var (
	// ErrConverterNotFound is matched by errors.Is when no Converter is registered
	// for a requested (From, To) pair.
	ErrConverterNotFound = errors.New("compute: converter not registered")

	// ErrInvalidConversionInput is matched by errors.Is when a tensor's dtype,
	// layout, shape, QuantSpec, or storage does not satisfy a converter's contract.
	ErrInvalidConversionInput = errors.New("compute: invalid conversion input")
)

// UnsupportedConversionError is the typed refusal returned when ConvertTensor is
// asked for an unregistered (From, To) pair. It never falls back to a silent or
// lossy widen.
type UnsupportedConversionError struct {
	From Dtype
	To   Dtype
}

func (e *UnsupportedConversionError) Error() string {
	if e == nil {
		return ErrConverterNotFound.Error()
	}
	return fmt.Sprintf("compute: no converter registered for %s->%s", e.From, e.To)
}

func (e *UnsupportedConversionError) Unwrap() error {
	return ErrConverterNotFound
}

// ConverterProvenanceDigest returns the deterministic SHA-256 provenance digest
// for converting from -> to on be.
func ConverterProvenanceDigest(be Backend, from, to Dtype) string {
	return computetrace.Digest(converterBackendName(be), from.String(), to.String(), "convert")
}

func converterBackendName(be Backend) string {
	if be == nil {
		return "cpu-ref"
	}
	return be.Name()
}

func converterDevice(be Backend) string {
	if be != nil && be.Caps().DeviceMemory {
		return be.Name()
	}
	return "host"
}

func recordConvertTrace(be Backend, src, dst Tensor, started time.Time) {
	if !computetrace.Emitting() {
		return
	}
	elapsed := time.Since(started)
	read, fromHost := hostTensorPayloadBytes(src)
	written, toHost := hostTensorPayloadBytes(dst)
	device, route := converterDevice(be), "host-call"
	if fromHost && toHost {
		device, route = "host", "synchronous-host"
	} else {
		read, written = 0, 0
	}
	computetrace.Record(computetrace.Event{
		Operation:        "convert",
		Phase:            "kernel",
		Backend:          converterBackendName(be),
		Device:           device,
		Route:            route,
		BytesRead:        read,
		BytesWritten:     written,
		Kernel:           src.Dtype.String() + "_to_" + dst.Dtype.String(),
		StartedAt:        started.UTC(),
		DurationNS:       elapsed.Nanoseconds(),
		TimerDomain:      "host_monotonic",
		InputDType:       src.Dtype.String(),
		OutputDType:      dst.Dtype.String(),
		Shapes:           [][]int{append([]int(nil), src.Shape...), append([]int(nil), dst.Shape...)},
		Status:           "ok",
		ProvenanceDigest: ConverterProvenanceDigest(be, src.Dtype, dst.Dtype),
	})
}

var (
	converterMu       sync.RWMutex
	converterRegistry = map[ConverterPair]Converter{}
)

// RegisterConverter registers c for (c.From(), c.To()). Registering the same pair
// a second time replaces the prior Converter in-place (matching Register for
// Backend) so a test double or specialized tier can override cleanly.
func RegisterConverter(c Converter) {
	if c == nil {
		panic("compute: RegisterConverter(nil)")
	}
	converterMu.Lock()
	converterRegistry[ConverterPair{From: c.From(), To: c.To()}] = c
	converterMu.Unlock()
}

// LookupConverter returns the Converter registered for (from, to), if any.
func LookupConverter(from, to Dtype) (Converter, bool) {
	converterMu.RLock()
	c, ok := converterRegistry[ConverterPair{From: from, To: to}]
	converterMu.RUnlock()
	return c, ok
}

// RegisteredConverters returns all registered (From, To) pairs in deterministic order.
func RegisteredConverters() []ConverterPair {
	converterMu.RLock()
	out := make([]ConverterPair, 0, len(converterRegistry))
	for k := range converterRegistry {
		out = append(out, k)
	}
	converterMu.RUnlock()
	sort.Slice(out, func(i, j int) bool {
		if out[i].From != out[j].From {
			return out[i].From < out[j].From
		}
		return out[i].To < out[j].To
	})
	return out
}

// ConvertTensor is the single conversion door: when t.Dtype == as it returns t
// unchanged; otherwise it dispatches to BackendConverter (when implemented by be)
// or the Converter registered for (t.Dtype, as). An unregistered pair fails closed
// with *UnsupportedConversionError (errors.Is(err, ErrConverterNotFound)) and never
// widens silently.
func ConvertTensor(be Backend, t Tensor, as Dtype) (Tensor, error) {
	if t.Dtype == as {
		return t, nil
	}
	target := be
	if target == nil {
		target = t.Backend()
	}
	if target == nil {
		target = Default()
	}
	started := time.Now()
	if target != nil {
		if bc, ok := target.(BackendConverter); ok {
			out, handled, err := bc.ConvertTensor(t, as)
			if handled {
				if err != nil {
					return Tensor{}, err
				}
				recordConvertTrace(target, t, out, started)
				return out, nil
			}
		}
	}
	conv, ok := LookupConverter(t.Dtype, as)
	if !ok {
		return Tensor{}, &UnsupportedConversionError{From: t.Dtype, To: as}
	}
	out, err := conv.Convert(target, t)
	if err != nil {
		return Tensor{}, err
	}
	recordConvertTrace(target, t, out, started)
	return out, nil
}

// Convert moves t to dtype as through ConvertTensor.
func (t Tensor) Convert(be Backend, as Dtype) (Tensor, error) {
	return ConvertTensor(be, t, as)
}

// ---- Host constructors for F16 / BF16 / FP8 / I4 --------------------------------

const q8DefaultConvertBlock = 32

func checkedPositiveNumel(shape []int) (int, bool) {
	if len(shape) == 0 {
		return 0, false
	}
	n := 1
	maxInt := int(^uint(0) >> 1)
	for _, d := range shape {
		if d <= 0 || n > maxInt/d {
			return 0, false
		}
		n *= d
	}
	return n, true
}

func packU16LEToI8(words []uint16) []int8 {
	out := make([]int8, len(words)*2)
	raw := i8View(out)
	for i, w := range words {
		binary.LittleEndian.PutUint16(raw[2*i:2*i+2], w)
	}
	return out
}

func unpackI8ToU16LE(s []int8, numel int) ([]uint16, bool) {
	if len(s) != numel*2 {
		return nil, false
	}
	raw := i8View(s)
	out := make([]uint16, numel)
	for i := 0; i < numel; i++ {
		out[i] = binary.LittleEndian.Uint16(raw[2*i : 2*i+2])
	}
	return out, true
}

// NewF16 wraps IEEE 754 binary16 bit patterns as a row-major host Tensor of dtype F16.
func NewF16(be Backend, shape []int, bits []uint16) (Tensor, error) {
	numel, ok := checkedPositiveNumel(shape)
	if !ok || numel > int(^uint(0)>>1)/2 || len(bits) != numel {
		return Tensor{}, fmt.Errorf("%w: invalid F16 shape %v or payload length %d", ErrInvalidConversionInput, shape, len(bits))
	}
	return makeTensor(be, F16, RowMajor, append([]int(nil), shape...), nil, &hostBuf{i8: packU16LEToI8(bits)}), nil
}

// NewBF16 wraps bfloat16 bit patterns as a row-major host Tensor of dtype BF16.
func NewBF16(be Backend, shape []int, bits []uint16) (Tensor, error) {
	numel, ok := checkedPositiveNumel(shape)
	if !ok || numel > int(^uint(0)>>1)/2 || len(bits) != numel {
		return Tensor{}, fmt.Errorf("%w: invalid BF16 shape %v or payload length %d", ErrInvalidConversionInput, shape, len(bits))
	}
	return makeTensor(be, BF16, RowMajor, append([]int(nil), shape...), nil, &hostBuf{i8: packU16LEToI8(bits)}), nil
}

// NewFP8 wraps OCP E4M3FN codes and per-block positive float32 scales as a row-major
// [out, in] host Tensor of dtype FP8.
func NewFP8(be Backend, shape []int, codes []byte, scale []float32, block int) (Tensor, error) {
	if len(shape) != 2 || block <= 0 {
		return Tensor{}, fmt.Errorf("%w: FP8 requires rank-2 [out,in] shape and positive block", ErrInvalidConversionInput)
	}
	numel, ok := checkedPositiveNumel(shape)
	if !ok || shape[1]%block != 0 || len(codes) != numel || len(scale) != shape[0]*(shape[1]/block) {
		return Tensor{}, fmt.Errorf("%w: invalid FP8 geometry shape=%v block=%d codes=%d scales=%d",
			ErrInvalidConversionInput, shape, block, len(codes), len(scale))
	}
	for i, s := range scale {
		if !(s > 0) || math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
			return Tensor{}, fmt.Errorf("%w: non-positive or non-finite FP8 scale at %d", ErrInvalidConversionInput, i)
		}
	}
	nblk := shape[1] / block
	for i, c := range codes {
		row := i / shape[1]
		col := i % shape[1]
		s := scale[row*nblk+col/block]
		v := float32(DecodeE4M3(c) * s)
		if c&0x7f == 0x7f || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return Tensor{}, fmt.Errorf("%w: non-finite FP8 element at %d", ErrInvalidConversionInput, i)
		}
	}
	q := &QuantSpec{Block: block, Axis: 2, Bits: 8, Symmetric: true, Scale: append([]float32(nil), scale...)}
	return makeTensor(be, FP8, RowMajor, append([]int(nil), shape...), q, &hostBuf{i8: bytesAsI8(codes)}), nil
}

// NewI4 wraps grouped symmetric 4-bit packed data (GroupedSym4Tensor layout: 2-byte
// fp16 scale + groupSize/2 nibble bytes per group) as a row-major [out, in] host
// Tensor of dtype I4.
func NewI4(be Backend, shape []int, data []byte, groupSize int) (Tensor, error) {
	if len(shape) != 2 || (groupSize != 8 && groupSize != 16 && groupSize != 32) {
		return Tensor{}, fmt.Errorf("%w: I4 requires rank-2 [out,in] shape and group size 8, 16, or 32", ErrInvalidConversionInput)
	}
	if _, ok := checkedPositiveNumel(shape); !ok || shape[1]%groupSize != 0 {
		return Tensor{}, fmt.Errorf("%w: invalid I4 shape %v for group size %d", ErrInvalidConversionInput, shape, groupSize)
	}
	groups := shape[0] * (shape[1] / groupSize)
	bytesPerGroup := 2 + groupSize/2
	if groups > int(^uint(0)>>1)/bytesPerGroup || len(data) != groups*bytesPerGroup {
		return Tensor{}, fmt.Errorf("%w: invalid I4 payload length %d", ErrInvalidConversionInput, len(data))
	}
	q := &QuantSpec{Block: groupSize, Axis: 2, Bits: 4, Symmetric: true}
	return makeTensor(be, I4, RowMajor, append([]int(nil), shape...), q, &hostBuf{i8: bytesAsI8(data)}), nil
}

// ---- CPU-reference converter implementations ------------------------------------

type converterFunc struct {
	from Dtype
	to   Dtype
	fn   func(be Backend, t Tensor) (Tensor, error)
}

func (c converterFunc) From() Dtype                                  { return c.from }
func (c converterFunc) To() Dtype                                    { return c.to }
func (c converterFunc) Convert(be Backend, t Tensor) (Tensor, error) { return c.fn(be, t) }

func requireHostTensor(t Tensor, want Dtype) (*hostBuf, int, error) {
	if t.Dtype != want {
		return nil, 0, fmt.Errorf("%w: converter expects %s tensor, got %s", ErrInvalidConversionInput, want, t.Dtype)
	}
	if t.Layout != RowMajor {
		return nil, 0, fmt.Errorf("%w: cpu-ref converter requires RowMajor tensor, got layout %d", ErrInvalidConversionInput, t.Layout)
	}
	numel, ok := checkedPositiveNumel(t.Shape)
	if !ok {
		return nil, 0, fmt.Errorf("%w: invalid tensor shape %v", ErrInvalidConversionInput, t.Shape)
	}
	hb, ok := t.buf.(*hostBuf)
	if !ok || hb == nil {
		return nil, 0, fmt.Errorf("%w: cpu-ref converter %s requires host-resident buffer", ErrInvalidConversionInput, want)
	}
	return hb, numel, nil
}

func requireHostF32Slice(t Tensor) ([]float32, error) {
	hb, numel, err := requireHostTensor(t, F32)
	if err != nil {
		return nil, err
	}
	if len(hb.f32) != numel {
		return nil, fmt.Errorf("%w: F32 host payload has %d elements, want %d", ErrInvalidConversionInput, len(hb.f32), numel)
	}
	return hb.f32, nil
}

func requireHostRank2F32(t Tensor, block int) ([]float32, int, int, error) {
	src, err := requireHostF32Slice(t)
	if err != nil {
		return nil, 0, 0, err
	}
	if len(t.Shape) != 2 || (block > 0 && t.Shape[1]%block != 0) {
		return nil, 0, 0, fmt.Errorf("%w: requires rank-2 [out,in] with in divisible by %d, got %v",
			ErrInvalidConversionInput, block, t.Shape)
	}
	return src, t.Shape[0], t.Shape[1], nil
}

func dequantQ8Tensor(t Tensor) ([]float32, error) {
	hb, numel, err := requireHostTensor(t, Q8_0)
	if err != nil {
		return nil, err
	}
	if len(t.Shape) != 2 || t.Quant == nil || t.Quant.Block <= 0 || t.Shape[1]%t.Quant.Block != 0 {
		return nil, fmt.Errorf("%w: invalid Q8_0 shape %v or QuantSpec", ErrInvalidConversionInput, t.Shape)
	}
	out, in := t.Shape[0], t.Shape[1]
	blk := t.Quant.Block
	nblk := in / blk
	if len(hb.i8) != numel || len(t.Quant.Scale) != out*nblk {
		return nil, fmt.Errorf("%w: Q8_0 codes/scales mismatch", ErrInvalidConversionInput)
	}
	dst := make([]float32, numel)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			s := t.Quant.Scale[o*nblk+b]
			base := o*in + b*blk
			for i := 0; i < blk; i++ {
				dst[base+i] = float32(hb.i8[base+i]) * s
			}
		}
	}
	return dst, nil
}

func dequantRawSuperBlocks(t Tensor, want Dtype, super, blockBytes int, dequantBlock func(dst []float32, blk []byte)) ([]float32, error) {
	hb, numel, err := requireHostTensor(t, want)
	if err != nil {
		return nil, err
	}
	if len(t.Shape) != 2 || t.Shape[1]%super != 0 {
		return nil, fmt.Errorf("%w: %s requires rank-2 [out,in] with in divisible by %d, got %v",
			ErrInvalidConversionInput, want, super, t.Shape)
	}
	blocks := numel / super
	if blocks > int(^uint(0)>>1)/blockBytes || len(hb.i8) != blocks*blockBytes {
		return nil, fmt.Errorf("%w: %s byte length %d != %d", ErrInvalidConversionInput, want, len(hb.i8), blocks*blockBytes)
	}
	raw := i8View(hb.i8)
	dst := make([]float32, numel)
	for b := 0; b < blocks; b++ {
		dequantBlock(dst[b*super:(b+1)*super], raw[b*blockBytes:(b+1)*blockBytes])
	}
	return dst, nil
}

func registerBuiltinConverters() {
	registerScalarFloatConverters()
	registerQ8AndFP8Converters()
	registerGroupedQuantConverters()
	registerKAndIQuantConverters()
}

func registerScalarFloatConverters() {
	// 1. Scalar floating-point conversions (F32 <-> F16 <-> BF16).
	RegisterConverter(converterFunc{from: F32, to: F16, fn: func(be Backend, t Tensor) (Tensor, error) {
		src, err := requireHostF32Slice(t)
		if err != nil {
			return Tensor{}, err
		}
		bits := make([]uint16, len(src))
		for i, v := range src {
			bits[i] = Float32ToFloat16Bits(v)
		}
		return NewF16(be, t.Shape, bits)
	}})
	RegisterConverter(converterFunc{from: F16, to: F32, fn: func(be Backend, t Tensor) (Tensor, error) {
		hb, numel, err := requireHostTensor(t, F16)
		if err != nil {
			return Tensor{}, err
		}
		words, ok := unpackI8ToU16LE(hb.i8, numel)
		if !ok {
			return Tensor{}, fmt.Errorf("%w: F16 byte length %d != %d", ErrInvalidConversionInput, len(hb.i8), numel*2)
		}
		dst := make([]float32, numel)
		for i, h := range words {
			dst[i] = math.Float32frombits(f16bitsToF32(h))
		}
		return NewF32(be, append([]int(nil), t.Shape...), dst), nil
	}})
	RegisterConverter(converterFunc{from: F32, to: BF16, fn: func(be Backend, t Tensor) (Tensor, error) {
		src, err := requireHostF32Slice(t)
		if err != nil {
			return Tensor{}, err
		}
		bits := make([]uint16, len(src))
		for i, v := range src {
			bits[i] = float32ToBF16(v)
		}
		return NewBF16(be, t.Shape, bits)
	}})
	RegisterConverter(converterFunc{from: BF16, to: F32, fn: func(be Backend, t Tensor) (Tensor, error) {
		hb, numel, err := requireHostTensor(t, BF16)
		if err != nil {
			return Tensor{}, err
		}
		words, ok := unpackI8ToU16LE(hb.i8, numel)
		if !ok {
			return Tensor{}, fmt.Errorf("%w: BF16 byte length %d != %d", ErrInvalidConversionInput, len(hb.i8), numel*2)
		}
		dst := make([]float32, numel)
		for i, b := range words {
			dst[i] = bf16ToFloat32(b)
		}
		return NewF32(be, append([]int(nil), t.Shape...), dst), nil
	}})
	RegisterConverter(converterFunc{from: F16, to: BF16, fn: func(be Backend, t Tensor) (Tensor, error) {
		hb, numel, err := requireHostTensor(t, F16)
		if err != nil {
			return Tensor{}, err
		}
		words, ok := unpackI8ToU16LE(hb.i8, numel)
		if !ok {
			return Tensor{}, fmt.Errorf("%w: F16 byte length %d != %d", ErrInvalidConversionInput, len(hb.i8), numel*2)
		}
		out := make([]uint16, numel)
		for i, h := range words {
			out[i] = float32ToBF16(math.Float32frombits(f16bitsToF32(h)))
		}
		return NewBF16(be, t.Shape, out)
	}})
	RegisterConverter(converterFunc{from: BF16, to: F16, fn: func(be Backend, t Tensor) (Tensor, error) {
		hb, numel, err := requireHostTensor(t, BF16)
		if err != nil {
			return Tensor{}, err
		}
		words, ok := unpackI8ToU16LE(hb.i8, numel)
		if !ok {
			return Tensor{}, fmt.Errorf("%w: BF16 byte length %d != %d", ErrInvalidConversionInput, len(hb.i8), numel*2)
		}
		out := make([]uint16, numel)
		for i, b := range words {
			out[i] = Float32ToFloat16Bits(bf16ToFloat32(b))
		}
		return NewF16(be, t.Shape, out)
	}})
}

func registerQ8AndFP8Converters() {
	// 2. Q8_0 <-> F32.
	RegisterConverter(converterFunc{from: F32, to: Q8_0, fn: func(be Backend, t Tensor) (Tensor, error) {
		src, _, _, err := requireHostRank2F32(t, q8DefaultConvertBlock)
		if err != nil {
			return Tensor{}, err
		}
		return QuantizeQ8(be, append([]int(nil), t.Shape...), src, q8DefaultConvertBlock), nil
	}})
	RegisterConverter(converterFunc{from: Q8_0, to: F32, fn: func(be Backend, t Tensor) (Tensor, error) {
		dst, err := dequantQ8Tensor(t)
		if err != nil {
			return Tensor{}, err
		}
		return NewF32(be, append([]int(nil), t.Shape...), dst), nil
	}})

	// 3. FP8 <-> F32 (delegating to QuantizeKVFP8Plane / DequantizeKVFP8Plane / DecodeE4M3).
	RegisterConverter(converterFunc{from: F32, to: FP8, fn: func(be Backend, t Tensor) (Tensor, error) {
		src, out, in, err := requireHostRank2F32(t, 1)
		if err != nil {
			return Tensor{}, err
		}
		plane, err := QuantizeKVFP8Plane(src, out, 1, in)
		if err != nil {
			return Tensor{}, err
		}
		return NewFP8(be, t.Shape, plane.Codes, plane.Scales, in)
	}})
	RegisterConverter(converterFunc{from: FP8, to: F32, fn: func(be Backend, t Tensor) (Tensor, error) {
		hb, numel, err := requireHostTensor(t, FP8)
		if err != nil {
			return Tensor{}, err
		}
		if len(t.Shape) != 2 || t.Quant == nil || t.Quant.Block <= 0 || t.Shape[1]%t.Quant.Block != 0 {
			return Tensor{}, fmt.Errorf("%w: invalid FP8 shape %v or QuantSpec", ErrInvalidConversionInput, t.Shape)
		}
		out, in := t.Shape[0], t.Shape[1]
		blk := t.Quant.Block
		nblk := in / blk
		if len(hb.i8) != numel || len(t.Quant.Scale) != out*nblk {
			return Tensor{}, fmt.Errorf("%w: FP8 payload/scale mismatch", ErrInvalidConversionInput)
		}
		raw := i8View(hb.i8)
		if blk == in {
			dst, err := DequantizeKVFP8Plane(KVFP8Plane{
				Positions: out,
				Heads:     1,
				HeadDim:   in,
				Codes:     raw,
				Scales:    t.Quant.Scale,
			})
			if err != nil {
				return Tensor{}, err
			}
			return NewF32(be, append([]int(nil), t.Shape...), dst), nil
		}
		for i, s := range t.Quant.Scale {
			if !(s > 0) || !kvFP8Finite(s) {
				return Tensor{}, fmt.Errorf("%w: invalid FP8 scale at %d", ErrInvalidConversionInput, i)
			}
		}
		dst := make([]float32, numel)
		for i, c := range raw {
			row := i / in
			col := i % in
			v := float32(DecodeE4M3(c) * t.Quant.Scale[row*nblk+col/blk])
			if c&0x7f == 0x7f || !kvFP8Finite(v) {
				return Tensor{}, fmt.Errorf("%w: non-finite FP8 value at %d", ErrInvalidConversionInput, i)
			}
			dst[i] = v
		}
		return NewF32(be, append([]int(nil), t.Shape...), dst), nil
	}})
}

func registerGroupedQuantConverters() {
	// 4. I4 <-> F32 and Q8_0 <-> I4 (delegating to QuantizeGroupedSym4 / GroupedSym4Tensor.Dequantize).
	RegisterConverter(converterFunc{from: F32, to: I4, fn: func(be Backend, t Tensor) (Tensor, error) {
		src, out, in, err := requireHostRank2F32(t, q8DefaultConvertBlock)
		if err != nil {
			return Tensor{}, err
		}
		gs4, err := QuantizeGroupedSym4(src, out, in, GroupedSym4CodecConfig{GroupSize: q8DefaultConvertBlock})
		if err != nil {
			return Tensor{}, err
		}
		return NewI4(be, t.Shape, gs4.Data, q8DefaultConvertBlock)
	}})
	dequantI4 := func(t Tensor) ([]float32, error) {
		hb, _, err := requireHostTensor(t, I4)
		if err != nil {
			return nil, err
		}
		if len(t.Shape) != 2 || t.Quant == nil || (t.Quant.Block != 8 && t.Quant.Block != 16 && t.Quant.Block != 32) || t.Shape[1]%t.Quant.Block != 0 {
			return nil, fmt.Errorf("%w: invalid I4 shape %v or QuantSpec", ErrInvalidConversionInput, t.Shape)
		}
		out, in, grp := t.Shape[0], t.Shape[1], t.Quant.Block
		bytesPerGroup := 2 + grp/2
		wantBytes := out * (in / grp) * bytesPerGroup
		if len(hb.i8) != wantBytes {
			return nil, fmt.Errorf("%w: I4 byte length %d != %d", ErrInvalidConversionInput, len(hb.i8), wantBytes)
		}
		return (GroupedSym4Tensor{
			Channels:  out,
			InDim:     in,
			GroupSize: grp,
			Data:      i8View(hb.i8),
		}).Dequantize()
	}
	RegisterConverter(converterFunc{from: I4, to: F32, fn: func(be Backend, t Tensor) (Tensor, error) {
		dst, err := dequantI4(t)
		if err != nil {
			return Tensor{}, err
		}
		return NewF32(be, append([]int(nil), t.Shape...), dst), nil
	}})
	RegisterConverter(converterFunc{from: Q8_0, to: I4, fn: func(be Backend, t Tensor) (Tensor, error) {
		f32s, err := dequantQ8Tensor(t)
		if err != nil {
			return Tensor{}, err
		}
		if t.Shape[1]%q8DefaultConvertBlock != 0 {
			return Tensor{}, fmt.Errorf("%w: Q8_0->I4 requires in divisible by %d", ErrInvalidConversionInput, q8DefaultConvertBlock)
		}
		gs4, err := QuantizeGroupedSym4(f32s, t.Shape[0], t.Shape[1], GroupedSym4CodecConfig{GroupSize: q8DefaultConvertBlock})
		if err != nil {
			return Tensor{}, err
		}
		return NewI4(be, t.Shape, gs4.Data, q8DefaultConvertBlock)
	}})
	RegisterConverter(converterFunc{from: I4, to: Q8_0, fn: func(be Backend, t Tensor) (Tensor, error) {
		f32s, err := dequantI4(t)
		if err != nil {
			return Tensor{}, err
		}
		if t.Shape[1]%q8DefaultConvertBlock != 0 {
			return Tensor{}, fmt.Errorf("%w: I4->Q8_0 requires in divisible by %d", ErrInvalidConversionInput, q8DefaultConvertBlock)
		}
		return QuantizeQ8(be, append([]int(nil), t.Shape...), f32s, q8DefaultConvertBlock), nil
	}})

	// 5. Q2_0 <-> F32 (delegating to QuantizeQ2 / q2Code).
	RegisterConverter(converterFunc{from: F32, to: Q2_0, fn: func(be Backend, t Tensor) (Tensor, error) {
		src, _, _, err := requireHostRank2F32(t, q2Block)
		if err != nil {
			return Tensor{}, err
		}
		return QuantizeQ2(be, append([]int(nil), t.Shape...), src, q2Block), nil
	}})
	RegisterConverter(converterFunc{from: Q2_0, to: F32, fn: func(be Backend, t Tensor) (Tensor, error) {
		hb, numel, err := requireHostTensor(t, Q2_0)
		if err != nil {
			return Tensor{}, err
		}
		if len(t.Shape) != 2 || t.Quant == nil || t.Quant.Block <= 0 || t.Shape[1]%t.Quant.Block != 0 || t.Shape[1]%4 != 0 {
			return Tensor{}, fmt.Errorf("%w: invalid Q2_0 shape %v or QuantSpec", ErrInvalidConversionInput, t.Shape)
		}
		out, in := t.Shape[0], t.Shape[1]
		blk := t.Quant.Block
		nblk := in / blk
		rowBytes := in / 4
		if len(hb.i8) != out*rowBytes || len(t.Quant.Scale) != out*nblk {
			return Tensor{}, fmt.Errorf("%w: Q2_0 payload/scale mismatch", ErrInvalidConversionInput)
		}
		raw := i8View(hb.i8)
		dst := make([]float32, numel)
		for o := 0; o < out; o++ {
			packedRow := raw[o*rowBytes : (o+1)*rowBytes]
			for b := 0; b < nblk; b++ {
				sc := t.Quant.Scale[o*nblk+b]
				off := b * blk
				for i := 0; i < blk; i++ {
					dst[o*in+off+i] = float32(q2Code(packedRow, off+i)) * sc
				}
			}
		}
		return NewF32(be, append([]int(nil), t.Shape...), dst), nil
	}})

	// 6. I3_GS <-> F32 (delegating to QuantizeRowsI3GS / i3gsDequantGroup).
	RegisterConverter(converterFunc{from: F32, to: I3_GS, fn: func(be Backend, t Tensor) (Tensor, error) {
		src, out, in, err := requireHostRank2F32(t, i3gsGroup)
		if err != nil {
			return Tensor{}, err
		}
		raw, scale, err := QuantizeRowsI3GS(src, out, in)
		if err != nil {
			return Tensor{}, err
		}
		return NewI3GS(be, t.Shape, raw, scale), nil
	}})
	RegisterConverter(converterFunc{from: I3_GS, to: F32, fn: func(be Backend, t Tensor) (Tensor, error) {
		hb, numel, err := requireHostTensor(t, I3_GS)
		if err != nil {
			return Tensor{}, err
		}
		if len(t.Shape) != 2 || t.Shape[1]%i3gsGroup != 0 || t.Quant == nil {
			return Tensor{}, fmt.Errorf("%w: invalid I3_GS shape %v or QuantSpec", ErrInvalidConversionInput, t.Shape)
		}
		out, in := t.Shape[0], t.Shape[1]
		nGroups := in / i3gsGroup
		if len(hb.i8) != out*nGroups*i3gsGroupBytes || len(t.Quant.Scale) != out*nGroups {
			return Tensor{}, fmt.Errorf("%w: I3_GS payload/scale mismatch", ErrInvalidConversionInput)
		}
		raw := i8View(hb.i8)
		dst := make([]float32, numel)
		for o := 0; o < out; o++ {
			for g := 0; g < nGroups; g++ {
				grpIdx := o*nGroups + g
				grp := raw[grpIdx*i3gsGroupBytes : (grpIdx+1)*i3gsGroupBytes]
				i3gsDequantGroup(dst[o*in+g*i3gsGroup:o*in+(g+1)*i3gsGroup], grp[:i3gsLowBytes], grp[i3gsLowBytes:], t.Quant.Scale[grpIdx], i3gsGroup)
			}
		}
		return NewF32(be, append([]int(nil), t.Shape...), dst), nil
	}})

	// 7. NVFP4 <-> F32 (delegating to QuantizeNVFP4 / DecodeNVFP4Reference).
	RegisterConverter(converterFunc{from: F32, to: NVFP4, fn: func(be Backend, t Tensor) (Tensor, error) {
		src, _, _, err := requireHostRank2F32(t, NVFP4BlockSize)
		if err != nil {
			return Tensor{}, err
		}
		return QuantizeNVFP4(be, t.Shape, src)
	}})
	RegisterConverter(converterFunc{from: NVFP4, to: F32, fn: func(be Backend, t Tensor) (Tensor, error) {
		packed, scales, globalScale, err := checkedNVFP4WeightPayload(t)
		if err != nil {
			return Tensor{}, err
		}
		decoded, err := DecodeNVFP4Reference(t.Shape[0], t.Shape[1], packed, scales, globalScale)
		if err != nil {
			return Tensor{}, err
		}
		return NewF32(be, append([]int(nil), t.Shape...), decoded), nil
	}})
}

func registerKAndIQuantConverters() {
	// 8. K-quants (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) -> F32 and -> Q8_0.
	type kquantSpec struct {
		dt         Dtype
		blockBytes int
		dequant    func(dst []float32, blk []byte)
	}
	kquants := []kquantSpec{
		{dt: Q2_K, blockBytes: q2kSuperBlock, dequant: q2kDequantSuperBlock},
		{dt: Q3_K, blockBytes: q3kSuperBlock, dequant: DequantQ3K},
		{dt: Q4_K, blockBytes: q4kSuperBlock, dequant: q4kDequantBlock},
		{dt: Q5_K, blockBytes: 176, dequant: dequantQ5K},
		{dt: Q6_K, blockBytes: 210, dequant: dequantQ6K},
	}
	for _, ks := range kquants {
		spec := ks
		RegisterConverter(converterFunc{from: spec.dt, to: F32, fn: func(be Backend, t Tensor) (Tensor, error) {
			dst, err := dequantRawSuperBlocks(t, spec.dt, q4kSuper, spec.blockBytes, spec.dequant)
			if err != nil {
				return Tensor{}, err
			}
			return NewF32(be, append([]int(nil), t.Shape...), dst), nil
		}})
		RegisterConverter(converterFunc{from: spec.dt, to: Q8_0, fn: func(be Backend, t Tensor) (Tensor, error) {
			dst, err := dequantRawSuperBlocks(t, spec.dt, q4kSuper, spec.blockBytes, spec.dequant)
			if err != nil {
				return Tensor{}, err
			}
			return QuantizeQ8(be, append([]int(nil), t.Shape...), dst, q8DefaultConvertBlock), nil
		}})
	}

	// 9. Native i-quants (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, IQ4_XS, IQ4_NL) -> F32 and -> Q8_0.
	for dt, rf := range rawIQFormats {
		iqDt := dt
		iqFmt := rf
		dequantIQ := func(t Tensor) ([]float32, error) {
			hb, numel, err := requireHostTensor(t, iqDt)
			if err != nil {
				return nil, err
			}
			if len(t.Shape) != 2 || t.Shape[1]%rawIQSuper != 0 {
				return nil, fmt.Errorf("%w: %s requires rank-2 [out,in] with in divisible by %d, got %v",
					ErrInvalidConversionInput, iqDt, rawIQSuper, t.Shape)
			}
			blocks := numel / rawIQSuper
			if blocks > int(^uint(0)>>1)/iqFmt.blockBytes || len(hb.i8) != blocks*iqFmt.blockBytes {
				return nil, fmt.Errorf("%w: %s byte length %d != %d", ErrInvalidConversionInput, iqDt, len(hb.i8), blocks*iqFmt.blockBytes)
			}
			return DequantRawIQ(iqDt, t.Shape[0], t.Shape[1], i8View(hb.i8)), nil
		}
		RegisterConverter(converterFunc{from: iqDt, to: F32, fn: func(be Backend, t Tensor) (Tensor, error) {
			dst, err := dequantIQ(t)
			if err != nil {
				return Tensor{}, err
			}
			return NewF32(be, append([]int(nil), t.Shape...), dst), nil
		}})
		RegisterConverter(converterFunc{from: iqDt, to: Q8_0, fn: func(be Backend, t Tensor) (Tensor, error) {
			dst, err := dequantIQ(t)
			if err != nil {
				return Tensor{}, err
			}
			return QuantizeQ8(be, append([]int(nil), t.Shape...), dst, q8DefaultConvertBlock), nil
		}})
	}
}

func init() {
	registerBuiltinConverters()
}
