package model

import (
	"reflect"
	"testing"
)

// fak-test:runtime fast est=1ms lane=default
func TestV41IndexerPublicationReuseAndOwnership(t *testing.T) {
	q := []float32{
		1, 1, // head 0: dot = k0 + k1
		1, -1, // head 1: dot = k0 - k1
	}
	keys := []float32{
		1, 1, // t0: head0=+2, head1=0
		1, -1, // t1: head0=0,  head1=+2
		2, 2, // t2: head0=+4, head1=0
		3, -1, // t3: head0=+2, head1=+4
	}
	weights := []float32{0.5, 2.0}
	const nHeads, headDim, compressLen = 2, 2, 4

	got, err := V41IndexerScore(q, keys, weights, nHeads, headDim, compressLen)
	if err != nil {
		t.Fatal(err)
	}
	want := v41RefIndexerScoreExec(q, keys, weights, nHeads, headDim, compressLen)
	if expect := []float32{1, 4, 2, 9}; !reflect.DeepEqual(want, expect) || !reflect.DeepEqual(got, expect) {
		t.Fatalf("score = %v, independent transcription %v, want %v", got, want, expect)
	}

	flipScore, err := V41IndexerScore(q, keys, []float32{1.0, -2.0}, nHeads, headDim, compressLen)
	if err != nil {
		t.Fatal(err)
	}
	if flipScore[3] != -6 {
		t.Fatalf("ReLU-before-reduction control: t3 = %g, want -6 (post-reduction ReLU would give 0)", flipScore[3])
	}

	pub, err := NewV41IndexerPublication(0, q, keys, weights, nHeads, headDim, compressLen, 1, 2, 3, 100)
	if err != nil {
		t.Fatal(err)
	}
	wantMask := []bool{false, false, true, true}
	if gotMask := pub.Candidates(); !v41RefMaskEqual(gotMask, wantMask) {
		t.Fatalf("published candidates = %v, want %v", gotMask, wantMask)
	}
	if wantRows := []int32{-1, 102, 103}; !v41RefRowsEqual(pub.Rows(), wantRows) {
		t.Fatalf("published rows = %v, want %v", pub.Rows(), wantRows)
	}

	directMask, err := V41SelectCandidateBlocks(got, compressLen, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	directRows, err := V41SelectIndexRows(got, compressLen, 3, 100, directMask)
	if err != nil {
		t.Fatal(err)
	}
	if !v41RefRowsEqual(pub.Rows(), directRows) || !v41RefMaskEqual(pub.Candidates(), directMask) {
		t.Fatalf("publication (%v, %v) diverges from direct selector (%v, %v)",
			pub.Candidates(), pub.Rows(), directMask, directRows)
	}

	for i := 0; i < 2; i++ {
		reuseRows, err := pub.Reuse(q, keys, weights, nHeads, headDim, compressLen, 3, 100)
		if err != nil {
			t.Fatal(err)
		}
		if !v41RefRowsEqual(reuseRows, pub.Rows()) {
			t.Fatalf("reuse %d rows = %v, want published %v", i, reuseRows, pub.Rows())
		}
	}

	reader := pub.Candidates()
	reader[0] = true
	if pub.Candidates()[0] {
		t.Fatalf("reader mutated the published candidate mask")
	}
	rowsCopy := pub.Rows()
	rowsCopy[2] = -99
	if pub.Rows()[2] != 103 {
		t.Fatalf("reader mutated the published rows")
	}

	readerPub, err := NewV41IndexerPublication(1, q, keys, weights, nHeads, headDim, compressLen, 0, 0, 2, 50)
	if err != nil {
		t.Fatal(err)
	}
	if readerPub.Candidates() != nil {
		t.Fatalf("non-source layer published candidates: %v", readerPub.Candidates())
	}
	if wantRows := []int32{51, 53}; !v41RefRowsEqual(readerPub.Rows(), wantRows) {
		t.Fatalf("non-source rows = %v, want %v", readerPub.Rows(), wantRows)
	}

	if _, err := NewV41IndexerPublication(0, q, keys, weights, nHeads, headDim, compressLen, 1, 2, -1, 0); err == nil {
		t.Fatalf("negative top-k publication returned nil error")
	}
	if _, err := pub.Reuse(q, keys, weights, nHeads, headDim, compressLen+1, 3, 0); err == nil {
		t.Fatalf("reuse with a mismatched compress length returned nil error")
	}
	if _, err := (*V41IndexerPublication)(nil).Reuse(q, keys, weights, nHeads, headDim, compressLen, 3, 0); err == nil {
		t.Fatalf("reuse on nil publication returned nil error")
	}
}
