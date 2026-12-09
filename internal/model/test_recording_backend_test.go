package model

import (
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type recordingTestBackend struct {
	*v41DenseTestBackend
	enableAttentionBF16 bool
	enableBF16Boundary  bool
	unavailable         bool

	boundaryLive map[compute.Buffer]bool
	sites        []uint32
	inputs       [][]float32
	borrowed     []float32
	calls        int
	uploads      int
	reads        int
	frees        int
	closeCalls   int
	cleanupHits  int
	faultAt      int
	foreignReads int
	foreignFrees int
	armed        bool
	fault        error
	panicFault   error
	cleanup      any
	closeFault   error
	mode         string
	partial      bool
	alias        bool
	malformed    bool
	foreign      compute.Tensor
	opsAtFailure int

	normWeight  func() compute.Tensor
	outputs     map[compute.Buffer]bool
	norms       int
	readbacks   int
	uploadBytes int
	readBytes   int
	normFault   error
	badRead     bool
	opsAtFault  int
	input       []float32
	gain        []float32
}

func newRecordingTestBackend() *recordingTestBackend {
	return &recordingTestBackend{
		v41DenseTestBackend: newV41DenseTestBackend(),
		boundaryLive:        map[compute.Buffer]bool{},
		outputs:             map[compute.Buffer]bool{},
	}
}

func newRecordingAttentionBF16Backend() *recordingTestBackend {
	b := newRecordingTestBackend()
	b.enableAttentionBF16 = true
	return b
}

func newRecordingBF16BoundaryBackend() *recordingTestBackend {
	b := newRecordingTestBackend()
	b.enableBF16Boundary = true
	return b
}

func newRecordingSession(t *testing.T, m *Model, b *recordingTestBackend) *Session {
	t.Helper()
	s := v41DenseTestSession(t, m, b)
	t.Cleanup(func() { b.cleanup = nil; b.closeFault = nil })
	return s
}

func (b *recordingTestBackend) SupportsV41AttentionBF16(n int) bool {
	return b.enableAttentionBF16 && !b.unavailable && n > 0
}

func (b *recordingTestBackend) V41BF16BoundaryAvailable() bool {
	return b.enableBF16Boundary && !b.unavailable
}

func (b *recordingTestBackend) UploadClass(x compute.Tensor, dt compute.Dtype, class compute.MemoryClass, site string) compute.Tensor {
	if b.enableAttentionBF16 && site == "V4.1 attention BF16 input" {
		if dt != compute.F32 || class != compute.MemoryActivation {
			panic("attention publication upload contract")
		}
		b.uploads++
		out := compute.NewF32(b, append([]int(nil), x.Shape...), append([]float32(nil), b.Backend.Read(x)...))
		b.boundaryLive[out.Buf()] = true
		return out
	}
	if b.enableBF16Boundary && site == "V4.1 BF16 boundary input" {
		b.uploads++
		out := compute.NewF32(b, append([]int(nil), x.Shape...), append([]float32(nil), b.Backend.Read(x)...))
		b.boundaryLive[out.Buf()] = true
		return out
	}
	return b.v41DenseTestBackend.Upload(x, dt)
}

func (b *recordingTestBackend) V41AttentionBF16(x compute.Tensor, site uint32) (compute.Tensor, error) {
	b.calls++
	b.sites = append(b.sites, site)
	if x.Backend() != b || len(x.Shape) != 1 || (site != 3 && site != 4) {
		panic("attention publication owner/site")
	}
	values := append([]float32(nil), b.Backend.Read(x)...)
	b.inputs = append(b.inputs, append([]float32(nil), values...))
	hit := b.calls == b.faultAt
	if hit {
		b.armed = true
	}
	if hit && b.panicFault != nil {
		panic(b.panicFault)
	}
	if hit && b.fault != nil && b.mode != "partial" && !b.partial {
		return compute.Tensor{}, b.fault
	}
	if b.mode == "alias" || b.alias {
		return x, nil
	}
	if b.mode == "foreign" {
		return b.foreign, nil
	}
	for i, v := range values {
		bits := math.Float32bits(v)
		rounded := v41BF16BoundaryOracle(bits)
		if bits&0x7f800000 == 0x7f800000 || rounded&0x7f800000 == 0x7f800000 {
			return compute.Tensor{}, &compute.V41BF16CheckedArithmeticError{Site: site, Index: i}
		}
		values[i] = math.Float32frombits(rounded)
	}
	if b.mode == "malformed" || b.malformed {
		values[0] = math.Float32frombits(0x3f800001)
	}
	out := compute.NewF32(b, append([]int(nil), x.Shape...), values)
	b.boundaryLive[out.Buf()] = true
	if hit && b.fault != nil {
		return out, b.fault
	}
	return out, nil
}

func (b *recordingTestBackend) V41BF16Boundary(input compute.Tensor) (compute.Tensor, error) {
	b.calls++
	if input.Backend() != b {
		panic("BF16 input is not owned by recorder")
	}
	hit := b.calls == b.faultAt
	if hit {
		b.armed = true
	}
	if b.alias || b.mode == "alias" {
		return input, nil
	}
	if b.fault != nil && hit && !b.partial && b.mode != "partial" {
		b.opsAtFailure = len(b.ops)
		return compute.Tensor{}, b.fault
	}
	values := append([]float32(nil), b.Backend.Read(input)...)
	for i, value := range values {
		values[i] = math.Float32frombits(v41BF16BoundaryOracle(math.Float32bits(value)))
	}
	if b.malformed || b.mode == "malformed" {
		values[0] = math.Float32frombits(0x3f800001)
	}
	out := compute.NewF32(b, []int{len(values)}, values)
	b.boundaryLive[out.Buf()] = true
	if b.fault != nil && hit {
		b.opsAtFailure = len(b.ops)
		return out, b.fault
	}
	return out, nil
}

func (b *recordingTestBackend) RMSNorm(x, weight compute.Tensor, eps float32) compute.Tensor {
	if b.normWeight == nil {
		return b.v41DenseTestBackend.RMSNorm(x, weight, eps)
	}
	query := weight.Buf() == b.normWeight().Buf()
	if query {
		b.norms++
		b.uploadBytes += b.v41DenseTestBackend.uploads[x.Buf()]
		b.input = append([]float32(nil), b.Backend.Read(x)...)
		b.gain = append([]float32(nil), b.Backend.Read(weight)...)
		if b.normFault != nil {
			b.opsAtFault = len(b.ops)
			panic(b.normFault)
		}
	}
	y := b.Backend.RMSNorm(x, weight, eps)
	b.live[y.Buf()] = true
	if query {
		b.outputs[y.Buf()] = true
	}
	return y
}

func (b *recordingTestBackend) Read(x compute.Tensor) []float32 {
	if b.foreign.Buf() != nil && x.Buf() == b.foreign.Buf() {
		b.foreignReads++
	}
	if b.boundaryLive[x.Buf()] {
		b.reads++
		b.borrowed = append(b.borrowed[:0], b.Backend.Read(x)...)
		return b.borrowed
	}
	values := b.v41DenseTestBackend.Read(x)
	if b.outputs[x.Buf()] {
		b.readbacks++
		b.readBytes += 4 * len(values)
		if b.badRead {
			b.opsAtFault = len(b.ops)
			return values[:len(values)-1]
		}
	}
	return values
}

func (b *recordingTestBackend) Free(x compute.Tensor) {
	if b.foreign.Buf() != nil && x.Buf() == b.foreign.Buf() {
		b.foreignFrees++
	}
	if b.boundaryLive[x.Buf()] {
		b.frees++
		delete(b.boundaryLive, x.Buf())
		b.Backend.Free(x)
		for i := range b.borrowed {
			b.borrowed[i] = 99
		}
		if b.cleanup != nil && (b.armed || b.faultAt == 0) {
			b.cleanupHits++
			panic(b.cleanup)
		}
		return
	}
	if b.outputs[x.Buf()] {
		values := b.Backend.Read(x)
		for i := range values {
			values[i] = float32(math.NaN())
		}
		delete(b.outputs, x.Buf())
	}
	b.v41DenseTestBackend.Free(x)
}

func (b *recordingTestBackend) Recycle() {
	b.closeCalls++
	if b.closeFault != nil {
		panic(b.closeFault)
	}
}
