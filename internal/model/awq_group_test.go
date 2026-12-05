package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestAWQGroupPackUnpackRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(0x5))
	for trial := 0; trial < 64; trial++ {
		out := 8 * (1 + rng.Intn(8)) // multiple of 8
		codes := make([]uint8, out)
		for i := range codes {
			codes[i] = uint8(rng.Intn(16))
		}
		packed := awqPackI32Row(codes, out)
		got := make([]uint8, out)
		awqUnpackI32Row(got, packed, out)
		for i := range codes {
			if got[i] != codes[i] {
				t.Fatalf("trial %d: code[%d] = %d, want %d (out=%d)", trial, i, got[i], codes[i], out)
			}
		}
	}
}

func TestAWQGroupDequantRow(t *testing.T) {
	qt := &awqGroupTensor{
		out: 1, in: 4, groupSize: 2, nGroups: 2,
		codes:  []byte{0x53, 0xf8},
		scales: []float32{0.5, 2.0}, // group0 scale 0.5, group1 scale 2.0
		zeros:  []uint8{4, 8},       // group0 zero 4, group1 zero 8
	}
	dst := make([]float32, 4)
	awqGroupDequantRow(dst, qt, 0)
	want := []float32{
		(3 - 4) * 0.5,  // -0.5
		(5 - 4) * 0.5,  //  0.5
		(8 - 8) * 2.0,  //  0.0
		(15 - 8) * 2.0, // 14.0
	}
	for i := range want {
		if !float32Close(dst[i], want[i]) {
			t.Errorf("dst[%d] = %f, want %f", i, dst[i], want[i])
		}
	}
}

func TestAWQGroupQuantizeRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(0x99))
	out, in, gs := 4, 64, 32
	w := make([]float32, out*in)
	for i := range w {
		w[i] = float32(rng.NormFloat64())
	}
	qt, _ := awqGroupQuantize(w, out, in, gs, nil, 0) // plain RTN
	buf := make([]float32, in)
	for o := 0; o < out; o++ {
		awqGroupDequantRow(buf, qt, o)
		for g := 0; g < qt.nGroups; g++ {
			scale := qt.scales[o*qt.nGroups+g]
			for i := g * gs; i < (g+1)*gs; i++ {
				diff := float64(buf[i] - w[o*in+i])
				if math.Abs(diff) > float64(scale)*0.5+1e-5 {
					t.Fatalf("o=%d i=%d: |dequant-orig|=%g > scale/2=%g", o, i, math.Abs(diff), scale*0.5)
				}
			}
		}
	}
}

func awqSyntheticLayer(rng *rand.Rand, out, in, nSalient int, salMag float64) (w []float32, mag []float64) {
	w = make([]float32, out*in)
	for i := range w {
		w[i] = float32(rng.NormFloat64() * rng.NormFloat64())
	}
	mag = make([]float64, in)
	for i := range mag {
		mag[i] = 1
	}
	salient := make(map[int]bool, nSalient)
	for len(salient) < nSalient {
		salient[rng.Intn(in)] = true
	}
	for i := range mag {
		if salient[i] {
			mag[i] = salMag // salient channels carry salMag x the activation energy
		}
	}
	return w, mag
}

func awqActVector(rng *rand.Rand, mag []float64) []float32 {
	x := make([]float32, len(mag))
	for i := range x {
		x[i] = float32(rng.NormFloat64() * mag[i])
	}
	return x
}

func fp32MatVec(w, x []float32, out, in int) []float32 {
	y := make([]float32, out)
	for o := 0; o < out; o++ {
		var acc float32
		for i := 0; i < in; i++ {
			acc += w[o*in+i] * x[i]
		}
		y[o] = acc
	}
	return y
}

func TestAWQGroupOracleFP32(t *testing.T) {
	const (
		out      = 256
		in       = 512
		gs       = 64 // a valid AWQ group size; 128 also clears the bar, with less margin
		nSalient = 16
		salMag   = 16.0
		nCalib   = 8
		nEval    = 16
	)
	rng := rand.New(rand.NewSource(1))
	w, mag := awqSyntheticLayer(rng, out, in, nSalient, salMag)
	salient := make([]int, 0, nSalient)
	for i := range mag {
		if mag[i] > 1 {
			salient = append(salient, i)
		}
	}

	Xc := make([]float32, nCalib*in)
	calib := make([]float32, in)
	for r := 0; r < nCalib; r++ {
		xr := awqActVector(rng, mag)
		copy(Xc[r*in:], xr)
		for i := range xr {
			calib[i] += float32(math.Abs(float64(xr[i])))
		}
	}
	for i := range calib {
		calib[i] /= nCalib
	}

	qt, scaleVec, alpha := awqGroupQuantizeSearch(w, out, in, gs, calib, Xc, nCalib, nil)
	rtn, _ := awqGroupQuantize(w, out, in, gs, nil, 0) // plain round-to-nearest, same 4 bits

	var sumAWQ, sumRTN, minAWQ float64
	minAWQ = 2
	for e := 0; e < nEval; e++ {
		x := awqActVector(rng, mag)
		baseline := fp32MatVec(w, x, out, in)

		xDivS := make([]float32, in)
		for i := range x {
			xDivS[i] = x[i] / scaleVec[i]
		}
		cosAWQ := float64(cosineSimilarity(baseline, awqGroupMatRows(qt, xDivS)))
		cosRTN := float64(cosineSimilarity(baseline, awqGroupMatRows(rtn, x)))
		sumAWQ += cosAWQ
		sumRTN += cosRTN
		if cosAWQ < minAWQ {
			minAWQ = cosAWQ
		}
	}
	meanAWQ, meanRTN := sumAWQ/nEval, sumRTN/nEval
	if meanAWQ < 0.995 {
		t.Errorf("AWQ mean cosine = %.5f, want >= 0.995", meanAWQ)
	}
	if meanAWQ <= meanRTN {
		t.Errorf("AWQ (%.5f) should beat plain RTN (%.5f) at the same 4 bits", meanAWQ, meanRTN)
	}
	t.Logf("fidelity: AWQ mean cosine=%.5f (min=%.5f, alpha=%.2f) vs RTN mean=%.5f",
		meanAWQ, minAWQ, alpha, meanRTN)

	wDec := make([]float32, out*in)
	copy(wDec, w)
	const win = 0
	for _, i := range salient {
		wDec[win*in+i] = 5
	}
	xDec := make([]float32, in)
	for i := range xDec {
		xDec[i] = float32(rng.NormFloat64() * 0.3)
	}
	for _, i := range salient {
		xDec[i] = float32(math.Abs(rng.NormFloat64())*salMag + salMag)
	}
	qtD, svD, _ := awqGroupQuantizeSearch(wDec, out, in, gs, calib, Xc, nCalib, nil)
	baseDec := fp32MatVec(wDec, xDec, out, in)
	if argmaxF32(baseDec) != win {
		t.Fatalf("setup: FP32 argmax = %d, want planted winner %d", argmaxF32(baseDec), win)
	}
	xdDec := make([]float32, in)
	for i := range xDec {
		xdDec[i] = xDec[i] / svD[i]
	}
	awqDec := awqGroupMatRows(qtD, xdDec)
	if argmaxF32(awqDec) != argmaxF32(baseDec) {
		t.Errorf("AWQ argmax = %d, FP32 argmax = %d (greedy token must be preserved)",
			argmaxF32(awqDec), argmaxF32(baseDec))
	}

	const P = 3
	X := make([]float32, P*in)
	for tkn := 0; tkn < P; tkn++ {
		copy(X[tkn*in:(tkn+1)*in], xdDec)
	}
	Y := awqGroupGemm(qtD, X, P)
	for tkn := 0; tkn < P; tkn++ {
		for o := 0; o < out; o++ {
			if Y[tkn*out+o] != awqDec[o] {
				t.Fatalf("GEMM token %d out %d = %v, GEMV = %v (must match)", tkn, o, Y[tkn*out+o], awqDec[o])
			}
		}
	}
}

func TestAWQGroupLoaderRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(0x10ade))
	const (
		in  = 64
		out = 16 // multiple of 8
		gs  = 32
	)
	nGroups := in / gs

	codes := make([][]uint8, in) // codes[i][o]
	for i := range codes {
		codes[i] = make([]uint8, out)
		for o := range codes[i] {
			codes[i][o] = uint8(rng.Intn(16))
		}
	}
	zeros := make([][]uint8, nGroups) // zeros[g][o]
	scales := make([][]float32, nGroups)
	for g := 0; g < nGroups; g++ {
		zeros[g] = make([]uint8, out)
		scales[g] = make([]float32, out)
		for o := 0; o < out; o++ {
			zeros[g][o] = uint8(rng.Intn(16))
			scales[g][o] = float32(0.01 + rng.Float64())
		}
	}

	colsW := out / 8
	qw := make([]uint32, in*colsW)
	for i := 0; i < in; i++ {
		p := awqPackI32Row(codes[i], out)
		copy(qw[i*colsW:(i+1)*colsW], p)
	}
	qz := make([]uint32, nGroups*colsW)
	for g := 0; g < nGroups; g++ {
		p := awqPackI32Row(zeros[g], out)
		copy(qz[g*colsW:(g+1)*colsW], p)
	}
	sc := make([]float32, nGroups*out)
	for g := 0; g < nGroups; g++ {
		copy(sc[g*out:(g+1)*out], scales[g])
	}

	dir := t.TempDir()
	writeAWQGroupSafetensors(t, dir, in, out, gs, qw, qz, sc)

	m, err := LoadAWQ(dir)
	if err != nil {
		t.Fatalf("LoadAWQ: %v", err)
	}
	if m.AWQGroupCount() != 1 {
		t.Fatalf("AWQGroupCount = %d, want 1", m.AWQGroupCount())
	}
	gotOut, gotIn, gotGS := m.AWQGroupShape("proj")
	if gotOut != out || gotIn != in || gotGS != gs {
		t.Fatalf("AWQGroupShape = (%d,%d,%d), want (%d,%d,%d)", gotOut, gotIn, gotGS, out, in, gs)
	}

	qt := m.awqGroup("proj")
	buf := make([]float32, in)
	for o := 0; o < out; o++ {
		awqGroupDequantRow(buf, qt, o)
		for i := 0; i < in; i++ {
			g := i / gs
			want := (float32(codes[i][o]) - float32(zeros[g][o])) * scales[g][o]
			if !float32Close(buf[i], want) {
				t.Fatalf("o=%d i=%d: dequant=%g want=%g", o, i, buf[i], want)
			}
		}
	}
}

// fak-test:runtime fast est=10ms
func TestAWQGroupLoaderRejectsPartialPackedWords(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name       string
		tensor     string
		payloadLen int
		padHeader  bool
	}{
		{name: "valid"},
		{name: "padded_header", padHeader: true},
		{name: "qweight_partial_word", tensor: "proj.qweight", payloadLen: 9},
		{name: "qzeros_partial_word", tensor: "proj.qzeros", payloadLen: 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tensors := map[string]tinySTTensor{
				"proj.qweight": {dtype: "I32", shape: []int{2, 1}, data: u32TestBytes([]uint32{0, 0})},
				"proj.qzeros":  {dtype: "I32", shape: []int{1, 1}, data: u32TestBytes([]uint32{0})},
				"proj.scales":  {dtype: "F32", shape: []int{1, 8}, data: f32TestBytes([]float32{1, 1, 1, 1, 1, 1, 1, 1})},
			}
			if tc.tensor != "" {
				tensor := tensors[tc.tensor]
				tensor.data = append(tensor.data, 0xff)
				tensors[tc.tensor] = tensor
			}
			data := tinySafetensorsBytes(t, tensors)
			if tc.padHeader {
				headerLen := int(binary.LittleEndian.Uint64(data[:8]))
				padded := append([]byte(nil), data[:8+headerLen]...)
				padded = append(padded, []byte("       ")...)
				padded = append(padded, data[8+headerLen:]...)
				binary.LittleEndian.PutUint64(padded[:8], uint64(headerLen+7))
				data = padded
			}
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), data, 0o644); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"llama"}`), 0o644); err != nil {
				t.Fatal(err)
			}
			m, err := LoadAWQ(dir)
			if tc.tensor == "" {
				if err != nil {
					t.Fatalf("valid AWQ rejected: %v", err)
				}
				if m.AWQGroupCount() != 1 {
					t.Fatalf("AWQGroupCount = %d, want 1", m.AWQGroupCount())
				}
				return
			}
			if err == nil || m != nil {
				t.Fatalf("partial packed word admitted: model=%v err=%v", m, err)
			}
			for _, want := range []string{tc.tensor, fmt.Sprint(tc.payloadLen), "4-byte"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q lacks %q", err, want)
				}
			}
		})
	}
}

func u32TestBytes(vals []uint32) []byte {
	b := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[i*4:], v)
	}
	return b
}

func writeAWQGroupSafetensors(t *testing.T, dir string, in, out, gs int, qw, qz []uint32, sc []float32) {
	t.Helper()
	colsW := out / 8
	nGroups := in / gs
	tensors := map[string]tinySTTensor{
		"proj.qweight": {dtype: "I32", shape: []int{in, colsW}, data: u32TestBytes(qw)},
		"proj.qzeros":  {dtype: "I32", shape: []int{nGroups, colsW}, data: u32TestBytes(qz)},
		"proj.scales":  {dtype: "F32", shape: []int{nGroups, out}, data: f32TestBytes(sc)},
	}
	stBytes := tinySafetensorsBytes(t, tensors)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), stBytes, 0o644); err != nil {
		t.Fatalf("write model.safetensors: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"llama"}`), 0o644); err != nil {
		t.Fatalf("write config.json: %v", err)
	}
}
