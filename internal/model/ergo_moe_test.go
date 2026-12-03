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
	// 4 experts, topK=2, hiddenSize=2.
	// x = [1, 0], WRouter[:, 0] = [2.0, 0.0, -1.0, -3.0]
	// logits = [2.0, 0.0, -1.0, -3.0]
	// unbiased sigmoid scores:
	//   s0 = sigmoid(2.0)  ~= 0.88079708
	//   s1 = sigmoid(0.0)  =  0.50000000
	//   s2 = sigmoid(-1.0) ~= 0.26894142
	//   s3 = sigmoid(-3.0) ~= 0.04742587
	// Without bias, top-2 would be [0, 1].
	// With e_score_correction_bias = [0.0, 0.0, 0.6, 0.0]:
	//   biased = [0.88079708, 0.50000000, 0.86894142, 0.04742587]
	//   top-2 selected on biased scores = [0, 2]!
	// Weights MUST be gathered from UN-BIASED scores [s0, s2], normalized by (s0+s2+1e-20),
	// and scaled by ErgoDefaultRoutedScalingFactor (2.8284271247461903).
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
	// Scaling an expert's raw output by any positive constant c > 0 must yield
	// the same RMSNormed vector (up to tiny rms_norm_eps=1e-12), while distinct
	// per-expert norm weights scale the output proportionally.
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

	// rms([3, -4]) = sqrt((9+16)/2) = sqrt(12.5)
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
	// Deterministic end-to-end oracle:
	// HiddenSize=2, NumExperts=3, TopK=2, MoEIntermediateSize=2, SharedIntermediateSize=2.
	// x = [1, 2]
	// WRouter = [[1, 0], [0, 1], [-2, -2]] -> logits = [1, 2, -6]
	// Bias = [0, 0, 0] -> top-2 = [1, 0] (sorted by score desc).
	x := []float32{1, 2}
	wRouter := []float32{
		1, 0,
		0, 1,
		-2, -2,
	}

	// Expert 0: up=[1, 0; 0, 1] -> [1, 2] -> ReLU2=[1, 4]; down=[1, 0; 0, 1] -> [1, 4]
	//   normWeight[0] = [1, 2] -> rms([1,4])=sqrt(8.5) -> [1/sqrt(8.5), 8/sqrt(8.5)]
	// Expert 1: up=[2, 0; -1, 0] -> [2, -1] -> ReLU2=[4, 0]; down=[1, 0; 1, 0] -> [4, 4]
	//   normWeight[1] = [0.5, 1.5] -> rms([4,4])=4 -> [0.5, 1.5]
	// Expert 2 (unselected): zeros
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

	// Shared expert: up=[1, 1; 0, -1] -> [3, -2] -> ReLU2=[9, 0]; down=[0.5, 0; -0.5, 0] -> [4.5, -4.5]
	//   SharedNormWeight=[2, 2] -> rms([4.5, -4.5])=4.5 -> [2, -2]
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
