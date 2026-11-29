//go:build cuda && cgo

package compute

import (
	"math"
	"math/rand"
	"testing"
)

func TestCUDAInk2PConvFastLogBatchBitwise(t *testing.T) {
	cb := cudaNVFP4OrSkip(t)
	const lanes = 8
	for _, tc := range []struct {
		name                 string
		n, heads, kn, tokens int
		dyn, resid           bool
	}{
		{"dynamic_residual", 1024, 8, 4, 7, true, true},
		{"dynamic_only", 1024, 8, 4, 5, true, false},
		{"residual_only", 2304, 0, 4, 7, false, true},
		{"no_optional_short_chunk", 35, 0, 8, 5, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(248))
			random := func(size int) []float32 {
				values := make([]float32, size)
				for i := range values {
					values[i] = rng.Float32() - 0.5
				}
				values[size/2] = math.Float32frombits(0x80000000)
				return values
			}
			write := func(ref Ink2Ref, values []float32) {
				t.Helper()
				if err := cb.Ink2Write(ref, values); err != nil {
					t.Fatal(err)
				}
			}
			upload := func(values []float32) Ink2Ref {
				t.Helper()
				buf, err := cb.Ink2Alloc(len(values))
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { cb.Free(buf) })
				ref := Ink2At(buf, 0)
				write(ref, values)
				return ref
			}
			read := func(ref Ink2Ref, count int) []float32 {
				t.Helper()
				values, err := cb.Ink2Read(ref, count)
				if err != nil {
					t.Fatal(err)
				}
				return values
			}
			assert := func(name string, got, want []float32) {
				t.Helper()
				for i := range want {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
						t.Fatalf("%s[%d] = %08x, want %08x", name, i, math.Float32bits(got[i]), math.Float32bits(want[i]))
					}
				}
			}
			at := func(ref Ink2Ref, off int) Ink2Ref {
				if ref.T.Buf() == nil {
					return ref
				}
				return Ink2At(ref.T, ref.Off+off)
			}

			n, T := tc.n, tc.tokens
			past := tc.kn - 1
			span := past + T
			const rowOffset, histOffset, logOffset = 3, 11, 19
			histStride := n*past + 23
			logStride := n*span + 29
			panel := T * n
			dynPanel := T * tc.heads * tc.kn
			entry := random(histOffset + lanes*histStride)
			logPoison := random(logOffset + lanes*logStride)
			outPoison := random(rowOffset + lanes*panel + 31)
			inputs := random(len(outPoison))
			x, w := at(upload(inputs), rowOffset), upload(random(n*tc.kn))
			hist, histRef := upload(entry), upload(entry)
			log, logRef := upload(logPoison), upload(logPoison)
			out, outRef := upload(outPoison), upload(outPoison)
			var dyn, resid Ink2Ref
			norm := float32(1 / math.Sqrt(float64(tc.kn+1)))
			if tc.dyn {
				dyn = at(upload(random(rowOffset+lanes*dynPanel)), rowOffset)
				norm = float32(1 / math.Sqrt(float64(2*tc.kn+1)))
			}
			if tc.resid {
				resid = at(upload(random(len(outPoison))), rowOffset)
			}

			call := func(rows, count, journalStride int) (bool, error) {
				return cb.Ink2PConvFastLogBatch(x, w, dyn, at(hist, histOffset), at(log, logOffset), at(out, rowOffset), resid,
					n, tc.heads, tc.kn, norm, rows, count, histStride, journalStride)
			}
			for _, bad := range [][3]int{{T, 1, logStride}, {33, lanes, logStride}, {T, lanes, n*span - 1}} {
				if used, err := call(bad[0], bad[1], bad[2]); used || err != nil {
					t.Fatalf("fallback geometry %v returned (%v, %v)", bad, used, err)
				}
			}
			assert("refused history", read(hist, len(entry)), entry)
			assert("refused journal", read(log, len(logPoison)), logPoison)
			assert("refused output", read(out, len(outPoison)), outPoison)

			wantLog := append([]float32(nil), logPoison...)
			for lane := range lanes {
				ho, lo := histOffset+lane*histStride, logOffset+lane*logStride
				if err := cb.Ink2PConvFastLog(at(x, lane*panel), w, at(dyn, lane*dynPanel), at(histRef, ho), at(logRef, lo),
					at(outRef, rowOffset+lane*panel), at(resid, lane*panel), n, tc.heads, tc.kn, norm, T); err != nil {
					t.Fatal(err)
				}
				for c := range n {
					start := lo + c*span
					copy(wantLog[start:start+past], entry[ho+c*past:ho+(c+1)*past])
					for token := range T {
						wantLog[start+past+token] = inputs[rowOffset+lane*panel+token*n+c]
					}
				}
			}
			if used, err := call(T, lanes, logStride); !used || err != nil {
				t.Fatalf("full cohort returned (%v, %v)", used, err)
			}
			assert("output", read(out, len(outPoison)), read(outRef, len(outPoison)))
			assert("history", read(hist, len(entry)), read(histRef, len(entry)))
			assert("scalar journal", read(logRef, len(wantLog)), wantLog)
			assert("packed journal", read(log, len(wantLog)), wantLog)

			keeps := [lanes]int{0, 1, T - 1, T, 3, 1, T, 2}
			keepBits := make([]float32, lanes)
			for lane, keep := range keeps {
				keepBits[lane] = math.Float32frombits(uint32(keep))
			}
			keepDev := upload(keepBits)
			wantHist := append([]float32(nil), entry...)
			for lane, keep := range keeps {
				ho, lo := histOffset+lane*histStride, logOffset+lane*logStride
				for _, refs := range [][2]Ink2Ref{{hist, log}, {histRef, logRef}} {
					if err := cb.Ink2PConvCommitDev(at(refs[0], ho), at(refs[1], lo), at(keepDev, lane), n, past, span); err != nil {
						t.Fatal(err)
					}
				}
				for c := range n {
					start := lo + c*span + keep
					copy(wantHist[ho+c*past:ho+(c+1)*past], wantLog[start:start+past])
				}
			}
			assert("scalar commit", read(histRef, len(wantHist)), wantHist)
			assert("packed commit", read(hist, len(wantHist)), wantHist)
		})
	}
}
