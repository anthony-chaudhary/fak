package model

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"
	"testing"
)

// hostPackedQuants are the V4.1 low-bit expert encodings the packed host GEMV
// must reproduce exactly, plus Q2_K as a non-IQ k-quant control.
var hostPackedQuants = []struct {
	name  string
	quant ExpertCheckpointQuant
	kind  kQuantKind
}{
	{"IQ2_XXS", ExpertCheckpointIQ2XXS, kindIQ2XXS},
	{"IQ2_XS", ExpertCheckpointIQ2XS, kindIQ2XS},
	{"IQ1_M", ExpertCheckpointIQ1M, kindIQ1M},
	{"Q2_K", ExpertCheckpointQ2K, kindQ2K},
}

// hostPackedRaw fills rows*nblk blocks with deterministic bytes and a small,
// finite per-block scale so every dot stays finite.
func hostPackedRaw(kind kQuantKind, rows, nblk int, seed uint32) []byte {
	bb := kind.blockBytes()
	raw := make([]byte, rows*nblk*bb)
	s := seed | 1
	for i := range raw {
		s ^= s << 13
		s ^= s >> 17
		s ^= s << 5
		raw[i] = byte(s)
	}
	for off := 0; off < len(raw); off += bb {
		switch kind {
		case kindIQ1M:
			// IQ1_M spreads its F16 scale across four nibbles (see
			// TestExpertCheckpointIQuantBoundedFault).
			raw[off+49] &= 15
			raw[off+51] &= 15
			raw[off+53] = raw[off+53]&15 | 0xc0
			raw[off+55] = raw[off+55]&15 | 0x30
		case kindQ2K:
			binary.LittleEndian.PutUint16(raw[off+80:], 0x2400)
			binary.LittleEndian.PutUint16(raw[off+82:], 0)
		default:
			binary.LittleEndian.PutUint16(raw[off:], 0x2c00)
		}
	}
	return raw
}

func hostPackedInput(n int, phase float64) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = v41RoundBF16(float32(math.Sin(float64(i)*0.37+phase) * 0.5))
	}
	return x
}

func requireSameBits(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d, want %d", label, len(got), len(want))
	}
	nonzero := false
	for i := range want {
		if !finite32(want[i]) {
			t.Fatalf("%s: reference[%d] is not finite", label, i)
		}
		nonzero = nonzero || want[i] != 0
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s: [%d] = %v (%#x), want %v (%#x)", label, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
	if !nonzero {
		t.Fatalf("%s: reference is all zero; the fixture proves nothing", label)
	}
}

// The packed kernel must equal the historical host math, f32 expansion then
// matRows, bit for bit, at every worker count. IQ2_XXS is the exception: it
// must equal the device kernel's order (iq2xxsDeviceOrderRowDot) instead.
//
// fak-test:runtime fast est=300ms lane=default
func TestHostExpertPackedRowsBitIdenticalIQ2XXSFamily(t *testing.T) {
	const out, nblk = 96, 3
	for _, tc := range hostPackedQuants {
		t.Run(tc.name, func(t *testing.T) {
			in := nblk * tc.kind.blockWeights()
			q := &kQuantTensor{out: out, in: in, nblk: nblk, kind: tc.kind, raw: hostPackedRaw(tc.kind, out, nblk, 0x9e3779b9)}
			x := hostPackedInput(in, 0.1)
			f32, err := expertWeightF32Into(expertWeight{kq: q}, nil)
			if err != nil {
				t.Fatal(err)
			}
			want := matRows(f32, x, out, in)
			if hostPackedDeviceOrderKind(tc.kind) {
				rb := q.rowBytes()
				for o := range want {
					want[o] = iq2xxsDeviceOrderRowDot(q.raw[o*rb:(o+1)*rb], x)
				}
			}
			var bufs []float32
			for _, workers := range []int{1, 2, 3, 7, 16, 64} {
				got := make([]float32, out)
				bufs = kQuantPackedRowsInto(q, x, got, workers, bufs)
				requireSameBits(t, fmt.Sprintf("%s workers=%d", tc.name, workers), got, want)
			}
		})
	}
}

// hostPackedExpertModel builds a one-layer V4.1-shaped model whose routed
// experts live only in the checkpoint tier, encoded as kind.
func hostPackedExpertModel(t *testing.T, quant ExpertCheckpointQuant, kind kQuantKind, H, I int) *Model {
	t.Helper()
	cfg := expertHALTestConfig(H)
	cfg.ModelType, cfg.NumExperts, cfg.MoEIntermediateSize, cfg.SwigluLimit = "deepseek41", 2, I, 7
	tier := NewExpertCheckpointTier(0)
	for p, proj := range []string{"gate_proj", "up_proj", "down_proj"} {
		rows, cols := I, H
		if p == 2 {
			rows, cols = H, I
		}
		nblk := cols / kind.blockWeights()
		var slab []byte
		for e := 0; e < 2; e++ {
			slab = append(slab, hostPackedRaw(kind, rows, nblk, uint32(0x1234567+97*p+31*e))...)
		}
		err := tier.AddShard(bytes.NewReader(slab), int64(len(slab)), []FusedExpertTensor{{Name: proj, Layer: 0, Proj: proj, Arch: "deepseek41", Quant: quant, Experts: 2, Rows: rows, Cols: cols}})
		if err != nil {
			t.Fatal(err)
		}
	}
	m := &Model{Cfg: cfg}
	m.SetExpertCheckpoint(tier)
	return m
}

// The decode host triple, swapped for the packed projection, must publish the
// same routed-expert output bits as the f32 triple, never materialize the f32
// blocks, and never reopen the device down seam the triple path skips. IQ2_XXS
// follows the device order instead of the f32 triple, so there the reference is
// the one-worker packed decode and the check is worker invariance.
//
// fak-test:runtime fast est=2s lane=default
func TestHostExpertPackedDecodeMatchesF32TripleIQ2XXSFamily(t *testing.T) {
	const H, I = 512, 256
	for _, tc := range hostPackedQuants {
		t.Run(tc.name, func(t *testing.T) {
			m := hostPackedExpertModel(t, tc.quant, tc.kind, H, I)
			cfg := m.Cfg
			x := hostPackedInput(H, 0.3)
			declineGateUp := func(int, string, []float32) ([]float32, v41ExpertGateUpOutcome, error) {
				return nil, v41GateUpDeclined, nil
			}
			noDown := func(int, string, []float32) ([]float32, v41ExpertDownOutcome, error) {
				t.Fatal("host triple path reopened the device down seam")
				return nil, v41DownError, nil
			}
			run := func(stem string, packedWorkers int) ([]float32, *v41ProjScratch) {
				t.Helper()
				if packedWorkers > 0 {
					m.SetHostExpertPackedGEMV(packedWorkers)
				} else {
					m.ClearHostExpertPackedGEMV()
				}
				scratch := &v41ProjScratch{}
				triple, proj := m.v41DecodeHostTriple(0, stem, scratch)
				if (proj != nil) != (packedWorkers > 0) {
					t.Fatalf("workers=%d: packed projection selected=%v", packedWorkers, proj != nil)
				}
				y, err := m.v41FullRoutedExpertProjected(0, stem, x, 0.625, cfg, nil, declineGateUp, noDown, triple,
					func() ([]float32, error) { return m.hostExpertDown(0, stem, scratch) }, false, nil, proj)
				if err != nil {
					t.Fatalf("workers=%d: %v", packedWorkers, err)
				}
				return y, scratch
			}
			for _, stem := range []string{"ffn.experts.0", "ffn.experts.1"} {
				refWorkers := 0
				if hostPackedDeviceOrderKind(tc.kind) {
					refWorkers = 1
				}
				want, _ := run(stem, refWorkers)
				for _, workers := range []int{1, 4, runtime.GOMAXPROCS(0)} {
					got, scratch := run(stem, workers)
					requireSameBits(t, fmt.Sprintf("%s %s workers=%d", tc.name, stem, workers), got, want)
					if cap(scratch.exp1) != 0 || cap(scratch.exp3) != 0 || cap(scratch.exp2) != 0 {
						t.Fatal("packed decode materialized an f32 expert block")
					}
				}
			}
		})
	}
}

// After a handled device gate/up, the down contraction still takes the f32
// down weight; the packed projection must keep matRows there.
//
// fak-test:runtime fast est=100ms lane=default
func TestHostExpertPackedKeepsF32DownAfterHandledGateUp(t *testing.T) {
	const H, I = 512, 256
	m := hostPackedExpertModel(t, ExpertCheckpointIQ2XXS, kindIQ2XXS, H, I)
	cfg := m.Cfg
	x := hostPackedInput(H, 0.7)
	h := hostPackedInput(I, 1.1)
	handled := func(int, string, []float32) ([]float32, v41ExpertGateUpOutcome, error) {
		return append([]float32(nil), h...), v41GateUpHandled, nil
	}
	declineDown := func(int, string, []float32) ([]float32, v41ExpertDownOutcome, error) {
		return nil, v41DownDeclined, nil
	}
	var outs [2][]float32
	for i, workers := range []int{0, 8} {
		if workers > 0 {
			m.SetHostExpertPackedGEMV(workers)
		} else {
			m.ClearHostExpertPackedGEMV()
		}
		scratch := &v41ProjScratch{}
		triple, proj := m.v41DecodeHostTriple(0, "ffn.experts.1", scratch)
		y, err := m.v41FullRoutedExpertProjected(0, "ffn.experts.1", x, 0.5, cfg, nil, handled, declineDown, triple,
			func() ([]float32, error) { return m.hostExpertDown(0, "ffn.experts.1", scratch) }, false, nil, proj)
		if err != nil {
			t.Fatal(err)
		}
		outs[i] = y
	}
	requireSameBits(t, "handled gate/up then host down", outs[1], outs[0])
}

// The planner keeps the historical path whenever it cannot prove all three
// projections come from the tier as k-quants.
//
// fak-test:runtime fast est=50ms lane=default
func TestHostExpertPackedPlannerDeclines(t *testing.T) {
	m := hostPackedExpertModel(t, ExpertCheckpointIQ2XXS, kindIQ2XXS, 512, 256)
	if m.v41PlanHostPackedExpert(0, "ffn.experts.0", nil) != nil {
		t.Fatal("packed projection selected without the opt-in")
	}
	m.SetHostExpertPackedGEMV(4)
	if m.HostExpertPackedWorkers() != 4 {
		t.Fatalf("workers = %d, want 4", m.HostExpertPackedWorkers())
	}
	if m.v41PlanHostPackedExpert(0, "ffn.experts.9", nil) != nil {
		t.Fatal("packed projection selected for an expert absent from the tier")
	}
	scratch := &v41ProjScratch{layerExperts: map[string][]float32{}}
	names := m.v41ExpertStemNames(0, "ffn.experts.0")
	scratch.layerExperts[names[1]] = make([]float32, 256*512)
	if m.v41PlanHostPackedExpert(0, "ffn.experts.0", scratch) != nil {
		t.Fatal("packed projection bypassed a layer-cache hit")
	}
	packed := m.v41PlanHostPackedExpert(0, "ffn.experts.0", nil)
	if packed == nil {
		t.Fatal("packed projection declined an all-tier IQ2_XXS expert")
	}
	// Fused row dequant+dot is booked as one combined host stage, never as
	// a contraction with zero dequant time.
	if packed.combinedHostStage() {
		t.Fatal("combined stage claimed before the weights were faulted")
	}
	if _, _, _, err := packed.load(0); err != nil {
		t.Fatal(err)
	}
	if !packed.combinedHostStage() {
		t.Fatal("packed expert time would be booked as contraction")
	}
	m.SetHostExpertPackedGEMV(0)
	if m.HostExpertPackedWorkers() < 1 {
		t.Fatal("workers <= 0 must select the process worker budget")
	}
	m.ClearHostExpertPackedGEMV()
	if m.HostExpertPackedWorkers() != 0 {
		t.Fatal("clear did not restore the f32 triple")
	}
}

// Each IQ2 block decode must see exactly one 256-wide destination. An open
// tail made the AVX2 hook decline and the scalar decoder rewrite the whole
// rest of the tensor per block, which is quadratic in tensor size.
//
// fak-test:runtime fast est=100ms lane=default
func TestHostExpertDequantDestinationIsOneBlockIQ2XXS(t *testing.T) {
	const out, nblk = 8, 4
	q := &kQuantTensor{out: out, in: nblk * qkK, nblk: nblk, kind: kindIQ2XXS, raw: hostPackedRaw(kindIQ2XXS, out, nblk, 0x51ed270b)}
	original := iq2DequantSuperBlockArch
	t.Cleanup(func() { iq2DequantSuperBlockArch = original })
	calls := 0
	iq2DequantSuperBlockArch = func(dst []float32, blk []byte, kind kQuantKind) bool {
		calls++
		if len(dst) != qkK {
			t.Fatalf("block decode got a %d-wide destination, want %d", len(dst), qkK)
		}
		return false // keep the scalar decoder, so the hook only observes
	}
	if _, err := expertWeightF32Into(expertWeight{kq: q}, nil); err != nil {
		t.Fatal(err)
	}
	// The packed IQ2_XXS rows run the device-order dot, which reads the packed bytes directly
	// and decodes no block, so only the f32 expansion above calls the hook.
	kQuantPackedRowsInto(q, hostPackedInput(q.in, 0.3), make([]float32, out), 1, nil)
	if want := out * nblk; calls != want {
		t.Fatalf("block decodes = %d, want %d", calls, want)
	}
}

// BenchmarkHostExpertPackedIQ2XXS times one IQ2_XXS gate projection at the
// published V4.1 expert geometry (I=2304, H=5120): the historical f32 triple
// (expand + serial matRows) against the packed kernel at rising worker counts.
// Thread scaling is the claim; run it on the target host, not a shared box.
func BenchmarkHostExpertPackedIQ2XXS(b *testing.B) {
	const H, I = 5120, 2304
	nblk := H / qkK
	q := &kQuantTensor{out: I, in: H, nblk: nblk, kind: kindIQ2XXS, raw: hostPackedRaw(kindIQ2XXS, I, nblk, 0xabcdef1)}
	x := hostPackedInput(H, 0.2)
	b.Run("f32-triple", func(b *testing.B) {
		b.SetBytes(int64(len(q.raw)))
		var dst []float32
		for i := 0; i < b.N; i++ {
			w, err := expertWeightF32Into(expertWeight{kq: q}, dst)
			if err != nil {
				b.Fatal(err)
			}
			dst = w
			_ = matRows(w, x, I, H)
		}
	})
	maxWorkers := runtime.GOMAXPROCS(0)
	for _, workers := range []int{1, 2, 4, 8, 12, 16, 24, 32, 48, 64} {
		if workers > maxWorkers {
			break
		}
		b.Run(fmt.Sprintf("packed/workers=%d", workers), func(b *testing.B) {
			b.SetBytes(int64(len(q.raw)))
			y := make([]float32, I)
			var bufs []float32
			for i := 0; i < b.N; i++ {
				bufs = kQuantPackedRowsInto(q, x, y, workers, bufs)
			}
		})
	}
}

// hostPackedDRAMSlabBytes is the packed working set of the DRAM benchmark. It
// is well past any last-level cache, so every projection streams from memory,
// as a decode token's host-spilled experts do.
const hostPackedDRAMSlabBytes = 768 << 20

// hostPackedBandwidthSink keeps the read-bandwidth reduction observable.
var hostPackedBandwidthSink uint64

// BenchmarkHostExpertPackedIQ2XXSDRAM judges the packed host GEMV against the
// host's own read bandwidth. Each op contracts one distinct IQ2_XXS gate
// projection (I=2304, H=5120) from a rotation larger than the LLC, so MB/s is
// packed bytes streamed from DRAM per second. membw/workers=N reads the same
// projection bytes with the same worker split and no arithmetic: the ceiling.
// Run it on the target host, not a shared box.
func BenchmarkHostExpertPackedIQ2XXSDRAM(b *testing.B) {
	const H, I = 5120, 2304
	nblk := H / qkK
	one := I * nblk * kindIQ2XXS.blockBytes()
	count := max(1, hostPackedDRAMSlabBytes/one)
	slab := hostPackedRaw(kindIQ2XXS, I*count, nblk, 0x2545f491)
	tensors := make([]*kQuantTensor, count)
	for i := range tensors {
		tensors[i] = &kQuantTensor{out: I, in: H, nblk: nblk, kind: kindIQ2XXS, raw: slab[i*one : (i+1)*one : (i+1)*one]}
	}
	x := hostPackedInput(H, 0.2)
	b.Logf("projection %d bytes, rotation %d projections (%d MiB), GOMAXPROCS %d", one, count, count*one>>20, runtime.GOMAXPROCS(0))
	maxWorkers := runtime.GOMAXPROCS(0)
	workerCounts := []int{}
	for _, w := range []int{1, 2, 4, 8, 16, 32, 64} {
		if w < maxWorkers {
			workerCounts = append(workerCounts, w)
		}
	}
	workerCounts = append(workerCounts, maxWorkers)
	// dequant-fdot is the pre-device-order host math on one worker: SIMD block
	// dequant, then fdot. Its gap to packed/workers=1 is what the device kernel's
	// fma order costs on the host.
	b.Run("dequant-fdot/workers=1", func(b *testing.B) {
		b.SetBytes(int64(one))
		y := make([]float32, I)
		buf := make([]float32, H)
		bb, rb := kindIQ2XXS.blockBytes(), nblk*kindIQ2XXS.blockBytes()
		for i := 0; i < b.N; i++ {
			raw := tensors[i%count].raw
			for o := 0; o < I; o++ {
				row := raw[o*rb : (o+1)*rb]
				for blk := 0; blk < nblk; blk++ {
					kQuantDequantSuperBlock(buf[blk*qkK:(blk+1)*qkK], row[blk*bb:(blk+1)*bb], kindIQ2XXS)
				}
				y[o] = fdot(buf, x)
			}
		}
	})
	for _, workers := range workerCounts {
		b.Run(fmt.Sprintf("membw/workers=%d", workers), func(b *testing.B) {
			b.SetBytes(int64(one))
			parts := make([]uint64, workers)
			chunk := (one/8 + workers - 1) / workers * 8
			for i := 0; i < b.N; i++ {
				raw := tensors[i%count].raw
				var wg sync.WaitGroup
				wg.Add(workers)
				for w := 0; w < workers; w++ {
					go func(w int) {
						defer wg.Done()
						lo, hi := min(w*chunk, one), min((w+1)*chunk, one)
						var acc uint64
						for p := lo; p+8 <= hi; p += 8 {
							acc ^= binary.LittleEndian.Uint64(raw[p:])
						}
						parts[w] = acc
					}(w)
				}
				wg.Wait()
				for _, v := range parts {
					hostPackedBandwidthSink ^= v
				}
			}
		})
		b.Run(fmt.Sprintf("packed/workers=%d", workers), func(b *testing.B) {
			b.SetBytes(int64(one))
			y := make([]float32, I)
			var bufs []float32
			for i := 0; i < b.N; i++ {
				bufs = kQuantPackedRowsInto(tensors[i%count], x, y, workers, bufs)
			}
		})
	}
}
