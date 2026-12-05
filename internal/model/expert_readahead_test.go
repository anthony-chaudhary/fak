package model

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func expertCrossLayerModel(t *testing.T, hidden, experts, topK int) *Model {
	t.Helper()
	cfg := expertHALTestConfig(hidden)
	cfg.NumLayers = 2
	cfg.NumExperts = experts
	cfg.NumExpertsPerTok = topK
	m := &Model{Cfg: cfg, q4kw: map[string]*q4kTensor{}}
	for l := 0; l < 2; l++ {
		m.q4kw[routerName(l)] = &q4kTensor{out: experts, in: hidden, nblk: hidden / qkK, raw: buildRawQ4K(t, experts, hidden, 7)}
		for e := 0; e < experts; e++ {
			for i, suffix := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
				name := expertName(l, e, suffix)
				m.q4kw[name] = &q4kTensor{out: hidden, in: hidden, nblk: hidden / qkK, raw: buildRawQ4K(t, hidden, hidden, 101+e*3+i)}
			}
		}
	}
	return m
}

func expertCrossLayerSession(m *Model, ringBytes int64) (*Session, *expertOrderRecordingBackend) {
	be := &expertOrderRecordingBackend{Backend: compute.Default()}
	return &Session{
		M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{},
		ExpertRingBytes: ringBytes,
	}, be
}

func expertIDs(picks []routePick) []int {
	out := make([]int, len(picks))
	for i, p := range picks {
		out[i] = p.expert
	}
	return out
}

func TestCrossLayerGatePrefetchRecordsPrecisionRecall(t *testing.T) {
	const H, E, K = 256, 8, 2
	m := expertCrossLayerModel(t, H, E, K)
	perWeight := expertRingWeightBytes(t, m)

	s, _ := expertCrossLayerSession(m, perWeight*3*E) // holds the whole activated set
	defer s.Close()

	SetCrossLayerGatePrefetch(true)
	defer SetCrossLayerGatePrefetch(false)

	x := expertRingTestInput(H)
	mat := sessionQ4KKernel{s: s}

	moeFFN{}.apply(m, 0, x, mat)
	predicted := predictNextLayerExperts(m, 0, x, mat)
	if len(predicted) == 0 {
		t.Fatal("prediction came back empty with the gate ON and a 2-layer model; the witness is vacuous")
	}
	s.prefetchNextLayerGateExperts(0, predicted)
	actual := route(m, 1, x, mat)
	s.recordNextLayerActual(1, actual)

	st := CrossLayerPrefetchStatsFor(s)
	if st.Predicted <= 0 {
		t.Fatalf("Predicted=%d after %d predicted picks; the meter never counted a prediction", st.Predicted, len(predicted))
	}
	if st.Actual <= 0 {
		t.Fatalf("Actual=%d after %d realized picks; the meter never counted a realization", st.Actual, len(actual))
	}
	if p := st.Precision(); p < 0 || p > 1 {
		t.Fatalf("Precision()=%v out of [0,1]", p)
	}
	if r := st.Recall(); r < 0 || r > 1 {
		t.Fatalf("Recall()=%v out of [0,1]", r)
	}
	if st.Hits <= 0 {
		t.Fatalf("Hits=%d: identical layer routers should overlap the same top-k; predicted=%v actual=%v",
			st.Hits, expertIDs(predicted), expertIDs(actual))
	}
	if st.Predicted != len(predicted) || st.Actual != len(actual) {
		t.Fatalf("ledger totals predicted/actual=%d/%d, want %d/%d (expert-slot accounting)",
			st.Predicted, st.Actual, len(predicted), len(actual))
	}
	t.Logf("cross-layer gate prefetch: predicted=%d actual=%d hits=%d precision=%.2f recall=%.2f",
		st.Predicted, st.Actual, st.Hits, st.Precision(), st.Recall())
}

func TestCrossLayerGatePrefetchMispredictDoesNotChangeOutputs(t *testing.T) {
	const H, E, K = 256, 8, 2
	m := expertCrossLayerModel(t, H, E, K)
	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 3 * E
	x := expertRingTestInput(H)

	SetCrossLayerGatePrefetch(false)
	off, _ := expertCrossLayerSession(m, budget)
	defer off.Close()
	matOff := sessionQ4KKernel{s: off}
	moeFFN{}.apply(m, 0, x, matOff)
	offOut := moeFFN{}.apply(m, 1, x, matOff)

	on, _ := expertCrossLayerSession(m, budget)
	defer on.Close()
	matOn := sessionQ4KKernel{s: on}
	SetCrossLayerGatePrefetch(true)
	defer SetCrossLayerGatePrefetch(false)
	moeFFN{}.apply(m, 0, x, matOn)
	predicted := predictNextLayerExperts(m, 0, x, matOn)
	on.prefetchNextLayerGateExperts(0, predicted)
	onOut := moeFFN{}.apply(m, 1, x, matOn)
	on.recordNextLayerActual(1, route(m, 1, x, matOn))

	if len(offOut) != len(onOut) {
		t.Fatalf("layer-1 output length %d with prefetch ON vs %d OFF", len(onOut), len(offOut))
	}
	for i := range offOut {
		if math.Float32bits(offOut[i]) != math.Float32bits(onOut[i]) {
			t.Fatalf("cross-layer prefetch changed the layer output at %d: off=%v (%#x) on=%v (%#x) ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â a mispredict must never alter arithmetic",
				i, offOut[i], math.Float32bits(offOut[i]), onOut[i], math.Float32bits(onOut[i]))
		}
	}
}

func TestCrossLayerGatePrefetchDefaultOffIsInert(t *testing.T) {
	const H, E, K = 256, 8, 2
	m := expertCrossLayerModel(t, H, E, K)
	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 3 * E
	x := expertRingTestInput(H)

	SetCrossLayerGatePrefetch(false)
	s, _ := expertCrossLayerSession(m, budget)
	defer s.Close()
	mat := sessionQ4KKernel{s: s}
	moeFFN{}.apply(m, 0, x, mat)

	if got := predictNextLayerExperts(m, 0, x, mat); got != nil {
		t.Fatalf("predictNextLayerExperts returned %v with the gate OFF, want nil", expertIDs(got))
	}
	s.prefetchNextLayerGateExperts(0, nil)
	if st := CrossLayerPrefetchStatsFor(s); st != (CrossLayerPrefetchStats{}) {
		t.Fatalf("cross-layer stats=%+v with the gate OFF, want the zero value", st)
	}

	plain, _ := expertCrossLayerSession(m, budget)
	defer plain.Close()
	matPlain := sessionQ4KKernel{s: plain}
	moeFFN{}.apply(m, 0, x, matPlain)
	moeFFN{}.apply(m, 1, x, matPlain)
	moeFFN{}.apply(m, 1, x, mat)

	if a, b := s.ExpertRing(), plain.ExpertRing(); a.Prefetched != b.Prefetched || a.PageIns != b.PageIns {
		t.Fatalf("gate OFF changed the ring ledger: prefetched=%d/%d pageIns=%d/%d",
			a.Prefetched, b.Prefetched, a.PageIns, b.PageIns)
	}
}

func TestCrossLayerGatePrefetchStagesBeforeNextLayerGEMM(t *testing.T) {
	const H, E, K = 256, 8, 2
	m := expertCrossLayerModel(t, H, E, K)
	perWeight := expertRingWeightBytes(t, m)

	s, be := expertCrossLayerSession(m, perWeight*3*E)
	defer s.Close()

	SetCrossLayerGatePrefetch(true)
	defer SetCrossLayerGatePrefetch(false)

	x := expertRingTestInput(H)
	mat := sessionQ4KKernel{s: s}

	moeFFN{}.apply(m, 0, x, mat)
	if len(be.events) == 0 {
		t.Fatal("layer 0 recorded no upload/GEMM events; the ordering witness is vacuous")
	}
	predicted := predictNextLayerExperts(m, 0, x, mat)
	if len(predicted) == 0 {
		t.Fatal("predictor returned no picks for layer 1; the ordering witness is vacuous")
	}

	for _, pk := range predicted {
		for _, suffix := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
			if !s.expertRing.isResident("q4k:" + expertName(1, pk.expert, suffix)) {
				t.Fatalf("predicted layer-1 expert %d's %s was not resident after layer 0's cross-layer prefetch and before layer 1's GEMM",
					pk.expert, suffix)
			}
		}
	}

	hitsBefore := s.ExpertRing().Hits
	moeFFN{}.apply(m, 1, x, mat)
	if st := s.ExpertRing(); st.Hits <= hitsBefore {
		t.Fatalf("layer 1 recorded no new ring hits after a cross-layer prefetch: hits %d -> %d; the hints were not resident when demanded",
			hitsBefore, st.Hits)
	}
}

func fusedExpertFixture(t *testing.T, experts, out, in int) (path string, base, stride int64, data []byte) {
	t.Helper()
	stride = int64(out * in * 4) // f32
	total := int64(experts) * stride
	data = make([]byte, total)
	for i := range data {
		data[i] = byte(i)
	}
	name := "model.layers.0.mlp.experts.gate_up_proj"
	buf := tinySafetensorsBytes(t, map[string]tinySTTensor{
		name: {dtype: "F32", shape: []int{experts, out, in}, data: data},
	})
	path = filepath.Join(t.TempDir(), "model.safetensors")
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatalf("write fused expert safetensors: %v", err)
	}
	hdr, dataBase, err := parseSafetensorsHeader(buf)
	if err != nil {
		t.Fatalf("parse header: %v", err)
	}
	var e stEntry
	if err := json.Unmarshal(hdr[name], &e); err != nil {
		t.Fatalf("decode entry: %v", err)
	}
	base = int64(dataBase) + int64(e.DataOffsets[0])
	return path, base, stride, data
}

func TestReadExpertSliceAvoidsReadAmplification(t *testing.T) {
	const experts, out, in = 8, 2, 1
	path, base, stride, data := fusedExpertFixture(t, experts, out, in)
	buf, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}

	rr := &v4ExpertSourceReaderAt{data: buf}
	sf, err := newSafetensorsFile(rr, int64(len(buf)), nil)
	if err != nil {
		t.Fatalf("newSafetensorsFile: %v", err)
	}
	rr.dataBase = sf.dataBase
	if sf.data != nil {
		t.Fatalf("expected the ReadAt path (sf.data must be nil)")
	}

	whole, err := sf.readExpertSlice(base, 0, 1, int64(experts)*stride)
	if err != nil {
		t.Fatalf("whole-block read: %v", err)
	}
	wholeBytes := rr.tensorBytes
	if int64(len(whole)) != int64(experts)*stride || wholeBytes != int64(experts)*stride {
		t.Fatalf("whole-block read moved %d bytes (len %d), want %d", wholeBytes, len(whole), int64(experts)*stride)
	}

	rr.tensorReads, rr.tensorBytes = 0, 0
	picks := []int{1, 4, 6}
	for _, e := range picks {
		got, err := sf.readExpertSlice(base, e, experts, stride)
		if err != nil {
			t.Fatalf("readExpertSlice(e=%d): %v", e, err)
		}
		want := data[int64(e)*stride : int64(e+1)*stride]
		if string(got) != string(want) {
			t.Fatalf("expert %d bytes=%v, want %v", e, got, want)
		}
	}
	pickedBytes := rr.tensorBytes
	if want := int64(len(picks)) * stride; pickedBytes != want || rr.tensorReads != len(picks) {
		t.Fatalf("top-k route moved %d bytes over %d reads, want %d over %d", pickedBytes, rr.tensorReads, want, len(picks))
	}
	if pickedBytes >= wholeBytes {
		t.Fatalf("read amplification NOT avoided: top-k moved %d bytes, whole block %d", pickedBytes, wholeBytes)
	}
	t.Logf("read-amplification avoidance: top-%d/%d route moved %d/%d bytes (%.0f%% of the layer)",
		len(picks), experts, pickedBytes, wholeBytes, 100*float64(pickedBytes)/float64(wholeBytes))
}

func TestExpertSliceBoundsAndWillneed(t *testing.T) {
	const experts, out, in = 8, 2, 1
	path, base, stride, _ := fusedExpertFixture(t, experts, out, in)
	buf, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	sf, err := newSafetensorsFile(&v4ExpertSourceReaderAt{data: buf}, int64(len(buf)), nil)
	if err != nil {
		t.Fatalf("newSafetensorsFile: %v", err)
	}

	if _, err := sf.readExpertSlice(base, experts, experts, stride); err == nil {
		t.Fatal("readExpertSlice accepted an out-of-range expert index")
	}
	if _, err := sf.readExpertSlice(base, 0, 1, int64(experts)*stride+4); err == nil {
		t.Fatal("readExpertSlice accepted a slice that overruns the data region")
	}

	if sf.willneedExpertSlice(base, 0, experts, stride) {
		t.Fatal("willneedExpertSlice fired on the ReadAt path (sf.data is nil)")
	}

	msf, err := openSafetensorsFileMmap(path)
	if err != nil {
		t.Logf("mmap unsupported (%v); skipping the WILLNEED/zero-copy leg", err)
		return
	}
	defer msf.Close()
	if msf.data == nil {
		t.Fatal("mmap open returned no mapped bytes")
	}
	if !msf.willneedExpertSlice(base, 1, experts, stride) {
		t.Fatal("willneedExpertSlice did not fire on the mmap path")
	}
	got, err := msf.readExpertSlice(base, 1, experts, stride)
	if err != nil {
		t.Fatalf("mmap readExpertSlice: %v", err)
	}
	if int64(len(got)) != stride {
		t.Fatalf("mmap slice len=%d, want %d", len(got), stride)
	}
}
