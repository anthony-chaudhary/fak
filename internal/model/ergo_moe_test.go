package model

import (
	"math"
	"reflect"
	"testing"
)

func assertFloat32SliceClose(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length = %d, want %d (got=%v want=%v)", name, len(got), len(want), got, want)
	}
	for i := range want {
		diff := math.Abs(float64(got[i]) - float64(want[i]))
		if diff > tol || math.IsNaN(diff) {
			t.Fatalf("%s[%d] = %.8f, want %.8f (diff=%.3e > tol=%.3e)", name, i, got[i], want[i], diff, tol)
		}
	}
}

// fak-test:runtime fast est=1ms
func TestErgoSigmoidTopKRouteBiasSelectionVsUnbiasedWeight(t *testing.T) {
	x := []float32{1, 0}
	wRouter := []float32{
		2.0, 0.0,
		0.0, 0.0,
		-1.0, 0.0,
		-3.0, 0.0,
	}
	bias := []float32{0.0, 0.0, 0.6, 0.0}

	res, err := ErgoSigmoidTopKRoute(x, wRouter, bias, 4, 2, ErgoDefaultRoutedScalingFactor)
	if err != nil {
		t.Fatalf("ErgoSigmoidTopKRoute: %v", err)
	}
	if !reflect.DeepEqual(res.ExpertIndices, []int{0, 2}) {
		t.Fatalf("ExpertIndices = %v, want [0 2]", res.ExpertIndices)
	}

	s0 := 1.0 / (1.0 + math.Exp(-2.0))
	s2 := 1.0 / (1.0 + math.Exp(1.0))
	scale := float64(ErgoDefaultRoutedScalingFactor) / (s0 + s2 + 1e-20)
	wantWeights := []float32{float32(s0 * scale), float32(s2 * scale)}
	assertFloat32SliceClose(t, "Weights", res.Weights, wantWeights, 1e-6)

	var weightSum float64
	for _, w := range res.Weights {
		weightSum += float64(w)
	}
	if math.Abs(weightSum-2.8284271247461903) > 1e-5 {
		t.Fatalf("sum(Weights) = %.10f, want 2.8284271247461903", weightSum)
	}
}

// fak-test:runtime fast est=1ms
func TestErgoExpertOutputRMSNormInvariance(t *testing.T) {
	raw := []float32{3.0, -4.0}
	scaled := []float32{30.0, -40.0}
	unitW := []float32{1.0, 1.0}
	expertW := []float32{2.0, 0.5}

	n1, err := ErgoExpertOutputRMSNorm(raw, unitW, ErgoDefaultRMSNormEps)
	if err != nil {
		t.Fatalf("ErgoExpertOutputRMSNorm(raw): %v", err)
	}
	n2, err := ErgoExpertOutputRMSNorm(scaled, unitW, ErgoDefaultRMSNormEps)
	if err != nil {
		t.Fatalf("ErgoExpertOutputRMSNorm(scaled): %v", err)
	}
	assertFloat32SliceClose(t, "RMSNorm scale invariance", n2, n1, 1e-6)

	invRMS := 1.0 / math.Sqrt(12.5+1e-12)
	wantExpert := []float32{
		float32(3.0 * invRMS * 2.0),
		float32(-4.0 * invRMS * 0.5),
	}
	nExpert, err := ErgoExpertOutputRMSNorm(raw, expertW, ErgoDefaultRMSNormEps)
	if err != nil {
		t.Fatalf("ErgoExpertOutputRMSNorm(expertW): %v", err)
	}
	assertFloat32SliceClose(t, "RMSNorm per-expert weight", nExpert, wantExpert, 1e-6)
}

// fak-test:runtime fast est=1ms
func TestErgoMoELayerForwardOracle(t *testing.T) {
	x := []float32{1, 2}
	wRouter := []float32{
		1, 0,
		0, 1,
		-2, -2,
	}

	expertUp := [][]float32{
		{1, 0, 0, 1},
		{2, 0, -1, 0},
		{0, 0, 0, 0},
	}
	expertDown := [][]float32{
		{1, 0, 0, 1},
		{1, 0, 1, 0},
		{0, 0, 0, 0},
	}
	expertNorm := [][]float32{
		{1, 2},
		{0.5, 1.5},
		{1, 1},
	}

	sharedUp := []float32{1, 1, 0, -1}
	sharedDown := []float32{0.5, 0, -0.5, 0}
	sharedNorm := []float32{2, 2}

	params := ErgoMoELayerParams{
		HiddenSize:              2,
		NumExperts:              3,
		TopK:                    2,
		MoEIntermediateSize:     2,
		SharedIntermediateSize:  2,
		RoutedScalingFactor:     ErgoDefaultRoutedScalingFactor,
		RMSNormEps:              ErgoDefaultRMSNormEps,
		WRouter:                 wRouter,
		ExpertUpProj:            expertUp,
		ExpertDownProj:          expertDown,
		ExpertOutputNormWeights: expertNorm,
		SharedUpProj:            sharedUp,
		SharedDownProj:          sharedDown,
		SharedNormWeight:        sharedNorm,
	}

	got, err := ErgoMoELayerForward(x, params)
	if err != nil {
		t.Fatalf("ErgoMoELayerForward: %v", err)
	}

	s0 := 1.0 / (1.0 + math.Exp(-1.0))
	s1 := 1.0 / (1.0 + math.Exp(-2.0))
	scale := float64(ErgoDefaultRoutedScalingFactor) / (s0 + s1 + 1e-20)
	w0 := s0 * scale
	w1 := s1 * scale

	invRMS0 := 1.0 / math.Sqrt(8.5+1e-12)
	e0 := []float64{1.0 * invRMS0 * 1.0, 4.0 * invRMS0 * 2.0}
	invRMS1 := 1.0 / math.Sqrt(16.0+1e-12)
	e1 := []float64{4.0 * invRMS1 * 0.5, 4.0 * invRMS1 * 1.5}
	invRMSShared := 1.0 / math.Sqrt(20.25+1e-12)
	sh := []float64{4.5 * invRMSShared * 2.0, -4.5 * invRMSShared * 2.0}

	want := []float32{
		float32(w1*e1[0] + w0*e0[0] + sh[0]),
		float32(w1*e1[1] + w0*e0[1] + sh[1]),
	}
	assertFloat32SliceClose(t, "ErgoMoELayerForward", got, want, 1e-5)
}
