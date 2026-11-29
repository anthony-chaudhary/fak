//go:build cuda && cgo

package compute

import (
	"math"
	"slices"
	"testing"
)

func TestCUDAInk2DFlashSelect(t *testing.T) {
	device := cudaOrSkip(t)
	for _, tc := range []struct {
		name   string
		mutate func(logits, proj []float32)
		cap    float32
		cand   bool
	}{
		{name: "single_slice_exact_top16_and_chain", cap: 4, cand: true},
		{name: "no_candidate_output"},
		{name: "nan_outside_shortlist", mutate: func(logits, _ []float32) {
			logits[dfSelectStride+dfSelectVocab-1] = float32(math.NaN())
		}, cap: 4, cand: true},
		{name: "negative_infinity_outside_shortlist", mutate: func(logits, _ []float32) {
			logits[dfSelectStride+dfSelectVocab-1] = float32(math.Inf(-1))
		}, cap: 4, cand: true},
		{name: "nonfinite_edge", mutate: func(_, proj []float32) {
			proj[dfSelectRank+1] = float32(math.Inf(1))
		}, cap: 4, cand: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logits, proj, pred, succ := dfSelectFixture()
			if tc.mutate != nil {
				tc.mutate(logits, proj)
			}
			wantPath, wantCand := dfSelectReference(logits, proj, pred, succ, tc.cap)
			upload := func(data []float32) Tensor {
				t.Helper()
				tensor := mkResident(device, []int{len(data)}, data)
				t.Cleanup(func() { device.Free(tensor) })
				return tensor
			}
			alloc := func(words int) Ink2Ref {
				t.Helper()
				tensor, err := device.Ink2Alloc(words)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { device.Free(tensor) })
				return Ink2At(tensor, 0)
			}
			uploadBF16 := func(data []float32) Tensor {
				words := make([]float32, (len(data)+1)/2)
				for i, v := range data {
					bits := math.Float32bits(v) >> 16
					bits = math.Float32bits(words[i/2]) | bits<<uint(16*(i%2))
					words[i/2] = math.Float32frombits(bits)
				}
				tensor := upload(words)
				tensor.Dtype, tensor.Shape = BF16, []int{dfSelectVocab, dfSelectRank}
				return tensor
			}
			deviceLogits, deviceProj := Ink2At(upload(logits), 0), Ink2At(upload(proj), 0)
			devicePred, deviceSucc := uploadBF16(pred), uploadBF16(succ)
			anchor := Ink2At(upload([]float32{math.Float32frombits(dfSelectAnchor)}), 0)
			path := alloc(dfSelectRows)
			var candidates Ink2Ref
			if tc.cand {
				candidates = alloc(dfSelectRows * dfSelectTopK)
			}
			invoke := func(scratch Ink2Ref) error {
				return device.ink2DFSelectCUDA(deviceLogits, dfSelectRows, dfSelectStride, dfSelectVocab, dfSelectTopK,
					deviceProj, devicePred, deviceSucc, anchor, tc.cap, scratch, path, candidates)
			}
			words := ink2DFSelectCUDAScratchWords(dfSelectRows, dfSelectTopK)
			scratch := alloc(words)
			if err := invoke(scratch); err != nil {
				t.Fatal(err)
			}
			actual, err := device.Ink2ReadInts(path, dfSelectRows)
			if err != nil || !slices.Equal(actual, wantPath) {
				t.Fatalf("path got %v, want %v, error %v", actual, wantPath, err)
			}
			if tc.cand {
				actual, err := device.Ink2ReadInts(candidates, dfSelectRows*dfSelectTopK)
				if err != nil || !slices.Equal(actual, wantCand) {
					t.Fatalf("candidates got %v, want %v, error %v", actual, wantCand, err)
				}
			}
			if err := invoke(Ink2At(scratch.T, 1)); err == nil {
				t.Fatal("one-word short scratch accepted")
			}
		})
	}
}
