package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/big"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// fmaExact32 is the reference fmaf: a*b+c computed exactly in big.Float, then rounded once to
// float32 with round-to-nearest-even.
func fmaExact32(a, b, c float32) float32 {
	const prec = 512
	p := new(big.Float).SetPrec(prec).SetFloat64(float64(a))
	p.Mul(p, new(big.Float).SetPrec(prec).SetFloat64(float64(b)))
	p.Add(p, new(big.Float).SetPrec(prec).SetFloat64(float64(c)))
	// An exact zero loses its sign in big.Float; callers compare zeros by value.
	f, _ := p.Float32()
	return f
}

// fak-test:runtime fast est=300ms lane=default
func TestFMA32IsCorrectlyRounded(t *testing.T) {
	s := uint32(0x2545f491)
	next := func() uint32 {
		s ^= s << 13
		s ^= s >> 17
		s ^= s << 5
		return s
	}
	check := func(a, b, c float32) {
		t.Helper()
		got, want := fma32(a, b, c), fmaExact32(a, b, c)
		if math.Float32bits(got) != math.Float32bits(want) && !(got == 0 && want == 0) {
			t.Fatalf("fma32(%g, %g, %g) = %g (%#x), want %g (%#x)", a, b, c, got, math.Float32bits(got), want, math.Float32bits(want))
		}
	}
	for i := 0; i < 20000; i++ {
		// Bounded exponents keep every case finite while still mixing magnitudes.
		f := func() float32 {
			v := next()
			exp := (v>>23)&0x1f + 112
			return math.Float32frombits(v&0x807fffff | exp<<23)
		}
		check(f(), f(), f())
	}
	// Float32 subnormal results and overflow to Inf.
	tiny := math.Float32frombits(0x00000001)
	minNormal := math.Float32frombits(0x00800000)
	for i := 0; i < 5000; i++ {
		m := math.Float32frombits(0x3f800000 | next()&0x7fffff)
		check(m, minNormal, -minNormal)
		check(m, math.Float32frombits(0x00400000|next()&0x3fffff), tiny)
		check(-m, minNormal*0.75, minNormal)
		check(m, math.MaxFloat32, math.MaxFloat32)
		check(m*0.5, 2, -math.MaxFloat32)
	}
	// Ties: c is an exact float32 and a*b adds exactly half an ulp of c, plus or minus a tiny bit.
	// A naive float64-then-float32 conversion double-rounds some of these.
	for i := 0; i < 5000; i++ {
		c := math.Float32frombits(0x3f800000 | next()&0x7fffff)
		half := float32(math.Ldexp(1, -24))
		a := float32(1 + math.Ldexp(float64(next()&0xff), -30))
		check(a, half, c)
		check(-a, half, c)
		check(a, -half, -c)
	}
}

// iq2xxsDeviceRaw is out rows of in/256 IQ2_XXS super-blocks with arbitrary grid, sign and scale
// bytes, which are all valid IQ2_XXS, and d values cycling through 0.0625..0.5.
func iq2xxsDeviceRaw(out, in int, seed uint64) []byte {
	raw := make([]byte, out*(in/qkK)*66)
	st := seed | 1
	for i := range raw {
		st ^= st << 13
		st ^= st >> 7
		st ^= st << 17
		raw[i] = byte(st)
	}
	dBits := [...]uint16{0x2c00, 0x3000, 0x3400, 0x3800}
	for b, off := 0, 0; off < len(raw); b, off = b+1, off+66 {
		binary.LittleEndian.PutUint16(raw[off:], dBits[b%len(dBits)])
	}
	return raw
}

// iq2xxsDeviceX is a BF16-valued activation, as the routed seam publishes it.
func iq2xxsDeviceX(n int, phase float64) []float32 {
	x := make([]float32, n)
	for i := range x {
		v := math.Sin(float64(i)*0.0173+phase) + 0.25*math.Cos(float64(i)*0.0311-phase)
		x[i] = v41RoundBF16(float32(v * 1.7))
	}
	return x
}

// warpOracleIQ2XXSRow transcribes k_iq2xxs_gemv thread by thread: each of the 32 lanes runs its own
// super-block loop with fmaExact32, and __shfl_down_sync is simulated with a register snapshot per
// step (a lane whose source is out of range reads its own value, which only lanes >= delta do).
func warpOracleIQ2XXSRow(row []byte, x []float32) float32 {
	nsb := len(row) / 66
	var reg [32]float32
	for lane := 0; lane < 32; lane++ {
		ib32, l := lane>>2, lane&3
		var sum float32
		for sb := 0; sb < nsb; sb++ {
			blk := row[sb*66:]
			d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk)))
			qs := func(i int) uint32 { return uint32(binary.LittleEndian.Uint16(blk[2+2*i:])) }
			gidx := blk[2+8*ib32+l]
			aux1 := qs(4*ib32+2) | qs(4*ib32+3)<<16
			db := d * (0.5 + float32(aux1>>28)) * 0.25
			signs := ksignsIQ2XS[(aux1>>uint(7*l))&127]
			grid := iq2XXSGrid[gidx]
			lo, hi := uint32(grid), uint32(grid>>32)
			var part float32
			for j := 0; j < 8; j++ {
				w := lo
				if j >= 4 {
					w = hi
				}
				v := math.Float32frombits(0x4b000000|(w>>(8*uint(j&3)))&0xff) - 8388608
				if signs&(1<<uint(j)) != 0 {
					v = -v
				}
				part = fmaExact32(v, x[sb*qkK+lane*8+j], part)
			}
			sum = fmaExact32(db, part, sum)
		}
		reg[lane] = sum
	}
	for delta := 16; delta > 0; delta >>= 1 {
		snap := reg
		for lane := 0; lane < 32; lane++ {
			src := lane + delta
			v := snap[lane]
			if src < 32 {
				v = snap[src]
			}
			reg[lane] = snap[lane] + v
		}
	}
	return reg[0]
}

// The host device-order row must equal the thread-by-thread kernel transcription bit for bit at the
// V4.1 Flash expert shapes (hidden 4096 into gate/up, intermediate 2048 into down).
//
// fak-test:runtime fast est=3s lane=default
func TestIQ2XXSDeviceOrderRowMatchesWarpOracle(t *testing.T) {
	for _, sh := range []struct{ out, in int }{{24, 4096}, {24, 2048}, {8, 256}} {
		raw := iq2xxsDeviceRaw(sh.out, sh.in, uint64(sh.out*7919+sh.in))
		x := iq2xxsDeviceX(sh.in, 0.4)
		rb := sh.in / qkK * 66
		for o := 0; o < sh.out; o++ {
			row := raw[o*rb : (o+1)*rb]
			got, want := iq2xxsDeviceOrderRowDot(row, x), warpOracleIQ2XXSRow(row, x)
			if math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("%dx%d row %d: %g (%#x), want %g (%#x)", sh.out, sh.in, o, got, math.Float32bits(got), want, math.Float32bits(want))
			}
		}
	}
}

// The fixture must tell the orders apart: the previous host order (f32 dequant, then fdot) differs
// from the device order on some row, so the device-order test above would fail on it.
//
// fak-test:runtime fast est=300ms lane=default
func TestIQ2XXSDeviceOrderDiffersFromF32TripleOrder(t *testing.T) {
	const out, in = 64, 4096
	q := &kQuantTensor{out: out, in: in, nblk: in / qkK, kind: kindIQ2XXS, raw: iq2xxsDeviceRaw(out, in, 0x51)}
	x := iq2xxsDeviceX(in, 1.3)
	f32, err := expertWeightF32Into(expertWeight{kq: q}, nil)
	if err != nil {
		t.Fatal(err)
	}
	old := matRows(f32, x, out, in)
	got := make([]float32, out)
	kQuantPackedRowsInto(q, x, got, 4, nil)
	differ := 0
	for o := range got {
		if math.Float32bits(got[o]) != math.Float32bits(old[o]) {
			differ++
		}
		if want := warpOracleIQ2XXSRow(q.raw[o*q.rowBytes():(o+1)*q.rowBytes()], x); math.Float32bits(got[o]) != math.Float32bits(want) {
			t.Fatalf("packed row %d = %#x, want device order %#x", o, math.Float32bits(got[o]), math.Float32bits(want))
		}
	}
	if differ == 0 {
		t.Fatal("f32-triple order equals device order on every row; the fixture cannot detect an order regression")
	}
	t.Logf("%d/%d rows differ between the f32-triple order and the device order", differ, out)
}

// On a CUDA build with a device, the packed host GEMV must equal the device IQ2_XXS MatMul (P=1)
// bit for bit. It skips on a workstation without the cuda backend.
//
// fak-test:runtime fast est=2s lane=default
func TestIQ2XXSDeviceOrderMatchesCUDAKernel(t *testing.T) {
	be, ok := compute.Lookup("cuda")
	if !ok {
		t.Skip("cuda backend not registered (build without -tags cuda or no device)")
	}
	for _, sh := range []struct{ out, in int }{{2048, 4096}, {4096, 2048}, {77, 1280}} {
		raw := iq2xxsDeviceRaw(sh.out, sh.in, uint64(sh.out*31+sh.in))
		x := iq2xxsDeviceX(sh.in, 0.9)
		devW := be.Upload(compute.NewRawIQ(be, compute.IQ2_XXS, []int{sh.out, sh.in}, raw), compute.IQ2_XXS)
		devX := be.Upload(compute.NewF32(be, []int{sh.in}, x), compute.F32)
		devY := be.MatMul(devW, devX)
		want := be.Read(devY)
		be.Free(devY)
		be.Free(devX)
		be.Free(devW)
		q := &kQuantTensor{out: sh.out, in: sh.in, nblk: sh.in / qkK, kind: kindIQ2XXS, raw: raw}
		got := make([]float32, sh.out)
		kQuantPackedRowsInto(q, x, got, 8, nil)
		requireSameBits(t, fmt.Sprintf("IQ2_XXS %dx%d host vs cuda", sh.out, sh.in), got, want)
	}
}
