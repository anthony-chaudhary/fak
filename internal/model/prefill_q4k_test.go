package model

import (
	"encoding/binary"
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"math/rand"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func fillQ4KW(t *testing.T, m *Model, names [][2]any, seed int64) {
	t.Helper()
	rng := rand.New(rand.NewSource(seed))
	if m.q4kw == nil {
		m.q4kw = make(map[string]*q4kTensor, len(names))
	}
	blk := make([]byte, q4kBlockBytes)
	for _, nm := range names {
		name := nm[0].(string)
		out := nm[1].(int)
		meta, ok := m.manifest[name]
		if !ok {
			t.Fatalf("fillQ4KW: tensor %s missing from manifest", name)
		}
		in := meta.Shape[len(meta.Shape)-1]
		if in%qkK != 0 {
			t.Fatalf("fillQ4KW: %s reduction dim %d not a multiple of %d (Q4_K precondition)", name, in, qkK)
		}
		nblk := in / qkK
		raw := make([]byte, out*nblk*q4kBlockBytes)
		for i := 0; i < out*nblk; i++ {
			randQ4KBlockBounded(rng, blk, 2, 6) // d/min magnitude ~1e-4..4e-4 → weights ~0.1
			copy(raw[i*q4kBlockBytes:(i+1)*q4kBlockBytes], blk)
		}
		m.q4kw[name] = quantizeQ4KFromRaw(raw, out, in)
	}
}

func randQ4KBlockBounded(rng *rand.Rand, blk []byte, expMin, expMax int) {
	for i := range blk {
		blk[i] = byte(rng.Intn(256))
	}
	if expMin < 1 {
		expMin = 1
	}
	if expMax > 30 {
		expMax = 30
	}
	for s := 0; s < 2; s++ {
		hi := blk[s*2+1]
		exp := expMin + rng.Intn(expMax-expMin+1)
		blk[s*2+1] = (hi & 0x83) | byte(exp<<2)
	}
}

func TestQ4KGemmMatchesMatRows(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })
	const out, in, P = 32, 768, 8 // in = 3 super-blocks/row; P prompt tokens
	nblk := in / qkK
	rng := rand.New(rand.NewSource(11))
	raw := make([]byte, out*nblk*q4kBlockBytes)
	blk := make([]byte, q4kBlockBytes)
	for i := 0; i < out*nblk; i++ {
		randQ4KBlock(rng, blk)
		copy(raw[i*q4kBlockBytes:(i+1)*q4kBlockBytes], blk)
	}
	qt := quantizeQ4KFromRaw(raw, out, in)

	X := make([]float32, P*in)
	for i := range X {
		X[i] = float32(rng.NormFloat64())
	}
	Y := q4kGemm(qt, X, P)

	for tr := 0; tr < P; tr++ {
		yRef := make([]float32, out)
		q4kMatRowsRange(qt, X[tr*in:(tr+1)*in], yRef, 0, out)
		for o := 0; o < out; o++ {
			got := Y[tr*out+o]
			if math.Float32bits(got) != math.Float32bits(yRef[o]) {
				t.Fatalf("token %d row %d: q4kGemm %v != q4kMatRows %v (NOT bit-identical)", tr, o, got, yRef[o])
			}
		}
	}
}

func TestQ4KGemmInt8ExtractOnceMatchesMatRowsInt8(t *testing.T) {
	const out, in, P = 32, 768, 8 // in = 3 super-blocks/row; P prompt tokens
	nblk := in / qkK
	rng := rand.New(rand.NewSource(13))
	raw := make([]byte, out*nblk*q4kBlockBytes)
	blk := make([]byte, q4kBlockBytes)
	for i := 0; i < out*nblk; i++ {
		randQ4KBlock(rng, blk)
		copy(raw[i*q4kBlockBytes:(i+1)*q4kBlockBytes], blk)
	}
	qt := quantizeQ4KFromRaw(raw, out, in)

	X := make([]float32, P*in)
	for i := range X {
		X[i] = float32(rng.NormFloat64())
	}
	qp := quantizeBatchPanel(X, P, in)
	Y := make([]float32, P*out)
	q4kGemmExtractOnceInt8Into(qt, qp, Y)

	yRef := make([]float32, out)
	var sumSq, maxRel float64
	for tr := 0; tr < P; tr++ {
		qv := quantizeVecQ8(X[tr*in : (tr+1)*in])
		q4kMatRowsRangeInt8(qt, qv, yRef, 0, out)
		for o := 0; o < out; o++ {
			want := yRef[o]
			got := Y[tr*out+o]
			sumSq += float64(want) * float64(want)
			if rel := math.Abs(float64(got - want)); rel > maxRel {
				maxRel = rel
			}
		}
	}
	rms := math.Sqrt(sumSq / float64(P*out))
	if rms < 1e-9 {
		t.Fatalf("int8 reference RMS ~0; bad test data")
	}
	if maxRel/rms > 1e-4 {
		t.Fatalf("q4kGemm extract-once int8 max-abs/RMS %.3e > 1e-4 (abs=%.3e rms=%.3e)", maxRel/rms, maxRel, rms)
	}
	t.Logf("q4kGemm extract-once int8 max-abs/RMS = %.3e", maxRel/rms)
}

func TestQ4KGemmExtractOnceSelectAMD64(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("amd64 production selector witness")
	}
	priorForce := q4kSDOTForce
	setQ4KSDOTForTest(true)
	t.Cleanup(func() { q4kSDOTForce = priorForce })

	const out, in, P = 32, 768, 8
	nblk := in / qkK
	rng := rand.New(rand.NewSource(9743))
	raw := make([]byte, out*nblk*q4kBlockBytes)
	blk := make([]byte, q4kBlockBytes)
	for i := 0; i < out*nblk; i++ {
		randQ4KBlock(rng, blk)
		copy(raw[i*q4kBlockBytes:(i+1)*q4kBlockBytes], blk)
	}
	qt := quantizeQ4KFromRaw(raw, out, in)
	X := make([]float32, P*in)
	for i := range X {
		X[i] = float32(rng.NormFloat64())
	}

	got := make([]float32, P*out)
	q4kGemmInto(qt, X, P, got)
	qp := quantizeBatchPanel(X, P, in)
	want := make([]float32, P*out)
	q4kGemmExtractOnceInt8Into(qt, qp, want)
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("production output[%d]=%v, direct extract-once=%v", i, got[i], want[i])
		}
	}

	qvs := make([]q8Vec, P)
	for token := 0; token < P; token++ {
		qvs[token] = quantizeVecQ8(X[token*in : (token+1)*in])
	}
	legacy := make([]float32, P*out)
	q4kGemmRangeInt8(qt, qvs, P, legacy, 0, out)
	distinguished := false
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(legacy[i]) {
			distinguished = true
			break
		}
	}
	if !distinguished {
		t.Fatal("fixture does not distinguish extract-once from legacy per-token reduction")
	}
}

// fak-test:runtime fast est=20ms
func TestQ4KGemmExtractOnceAMD64TilesMatchFullExtraction(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("amd64 row-tile extraction witness")
	}
	kernel, _ := q8DecodeKernel()
	if kernel != "avx2" && kernel != "avx512" {
		t.Skip("requires an already-resolved amd64 SIMD tier")
	}
	priorMode := qgemmMode
	qgemmMode = qgemmModeTile
	t.Cleanup(func() { qgemmMode = priorMode })

	for _, shape := range [][2]int{{2, 1}, {17, 7}} {
		out, P := shape[0], shape[1]
		const in = 768
		rng := rand.New(rand.NewSource(14042))
		raw := make([]byte, out*(in/qkK)*q4kBlockBytes)
		for off := 0; off < len(raw); off += q4kBlockBytes {
			randQ4KBlock(rng, raw[off:off+q4kBlockBytes])
		}
		qt := quantizeQ4KFromRaw(raw, out, in)
		X := make([]float32, P*in)
		for i := range X {
			X[i] = float32(rng.NormFloat64())
		}
		qp := quantizeBatchPanel(X, P, in)
		rawBefore := append([]byte(nil), qt.raw...)
		qBefore := append([]int8(nil), qp.q...)
		dBefore := append([]float32(nil), qp.d...)

		ex := q4kExtractGemmWeights(qt)
		want := make([]float32, P*out)
		qGemm8Into(ex.qt, qp, want)
		sums := q8PanelBlockSums(qp)
		q4kSubtractGemmMinTerm(ex.minScale, sums, qp.d, P, out, ex.qt.nblk, want)

		const sentinel = float32(-1234.5)
		guarded := make([]float32, P*out+2)
		for i := range guarded {
			guarded[i] = sentinel
		}
		got := guarded[1 : len(guarded)-1]
		if !q4kGemmExtractOnceInt8IntoArch(qt, qp, got) {
			t.Fatalf("row-tile hook declined resolved %s", kernel)
		}
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("%s out=%d P=%d output[%d]=%v, full extraction=%v", kernel, out, P, i, got[i], want[i])
			}
		}
		if guarded[0] != sentinel || guarded[len(guarded)-1] != sentinel {
			t.Fatal("row-tile GEMM wrote outside its output")
		}
		if !slices.Equal(qt.raw, rawBefore) || !slices.Equal(qp.q, qBefore) || !slices.Equal(qp.d, dBefore) {
			t.Fatal("row-tile GEMM modified immutable weights or activation panel")
		}
		for _, mode := range []string{qgemmModeLegacy, qgemmModeAccel} {
			qgemmMode = mode
			if q4kGemmExtractOnceInt8IntoArch(qt, qp, got) || !slices.Equal(got, want) {
				t.Fatalf("%s route must decline without modifying output", mode)
			}
		}
		qgemmMode = qgemmModeTile
	}
}

func TestQ4KGemmExtractOnceSelectAMD64Source(t *testing.T) {
	amd64File := parseModelTestFile(t, "quant_amd64_q4k.go")
	selector := findModelTestFunc(t, amd64File, "q4kExtractOnceGemmEnabled")
	if !returnsModelTestBool(selector, true) {
		t.Fatal("amd64 q4kExtractOnceGemmEnabled must return true inside the existing int8 gate")
	}
	archHook := findModelTestFunc(t, amd64File, "q4kGemmExtractOnceInt8IntoArch")
	if got := countModelTestCalls(archHook, "q4kGemmExtractOnceInt8IntoAMD64"); got != 1 {
		t.Fatalf("amd64 row-tile dispatch call sites=%d, want exactly 1", got)
	}
	tileFile := parseModelTestFile(t, "quant_amd64_q4k_gemm.go")
	tile := findModelTestFunc(t, tileFile, "q4kGemmExtractOnceInt8IntoAMD64")
	if got := countModelTestCalls(tile, "q4kExtractGemmRow"); got != 1 {
		t.Fatalf("amd64 row-extraction call sites=%d, want exactly 1 inside the row loop", got)
	}
	if countModelTestCalls(tile, "q4kExtractGemmWeights") != 0 {
		t.Fatal("amd64 row tiles must not materialize the full expanded weight")
	}

	sharedFile := parseModelTestFile(t, "quant_q4k.go")
	dispatch := findModelTestFunc(t, sharedFile, "q4kGemmInto")
	if got := countModelTestCalls(dispatch, "q4kGemmExtractOnceInt8Into"); got != 1 {
		t.Fatalf("q4kGemmInto extract-once call sites=%d, want exactly 1", got)
	}
	extract := findModelTestFunc(t, sharedFile, "q4kExtractGemmWeights")
	if got := countModelTestCalls(extract, "q4kExtractGemmRow"); got != 1 {
		t.Fatalf("q4kExtractGemmWeights row-extraction call sites=%d, want exactly 1 inside the output-row loop", got)
	}
}

func parseModelTestFile(t *testing.T, path string) *ast.File {
	t.Helper()
	f, err := parser.ParseFile(token.NewFileSet(), path, nil, 0)
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	return f
}

func findModelTestFunc(t *testing.T, f *ast.File, name string) *ast.FuncDecl {
	t.Helper()
	for _, decl := range f.Decls {
		if fn, ok := decl.(*ast.FuncDecl); ok && fn.Name.Name == name {
			return fn
		}
	}
	t.Fatalf("function %s not found", name)
	return nil
}

func returnsModelTestBool(fn *ast.FuncDecl, want bool) bool {
	if fn.Body == nil || len(fn.Body.List) != 1 {
		return false
	}
	ret, ok := fn.Body.List[0].(*ast.ReturnStmt)
	if !ok || len(ret.Results) != 1 {
		return false
	}
	ident, ok := ret.Results[0].(*ast.Ident)
	if !ok {
		return false
	}
	return ident.Name == map[bool]string{true: "true", false: "false"}[want]
}

func countModelTestCalls(node ast.Node, name string) int {
	count := 0
	ast.Inspect(node, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		if ident, ok := call.Fun.(*ast.Ident); ok && ident.Name == name {
			count++
		}
		return true
	})
	return count
}

func TestPrefillBatchedQ4KMatchesSerial(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })
	cfg := Config{
		HiddenSize: 256, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 64,
		IntermediateSize: 256, VocabSize: 64, RMSNormEps: 1e-6, AttnSoftcap: 50.0, RopeTheta: 10000.0,
	}
	m := NewSynthetic(cfg)

	projs := [][2]any{}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		nHhd := cfg.NumHeads * cfg.HeadDim
		nKVhd := cfg.NumKVHeads * cfg.HeadDim
		projs = append(projs,
			[2]any{p + "self_attn.q_proj.weight", nHhd},
			[2]any{p + "self_attn.k_proj.weight", nKVhd},
			[2]any{p + "self_attn.v_proj.weight", nKVhd},
			[2]any{p + "self_attn.o_proj.weight", cfg.HiddenSize},
			[2]any{p + "mlp.gate_proj.weight", cfg.IntermediateSize},
			[2]any{p + "mlp.up_proj.weight", cfg.IntermediateSize},
			[2]any{p + "mlp.down_proj.weight", cfg.HiddenSize},
		)
	}
	fillQ4KW(t, m, projs, 99)

	prompt := make([]int, 16)
	for i := range prompt {
		prompt[i] = (i*7 + 3) % cfg.VocabSize
	}

	ref := m.NewSession()
	ref.Q4K = true
	var refHidden []float32
	for _, id := range prompt {
		refHidden = ref.tokenHiddenQ(id, ref.Cache.Len())
	}

	bat := m.NewSession()
	bat.Q4K = true
	batHidden := bat.prefillBatchedQ4K(prompt)

	if cos := cosine(refHidden, batHidden); cos < 0.999 {
		t.Fatalf("last-hidden cosine %.6f < 0.999 (batched Q4K vs per-token Q4K)", cos)
	}
	mx, _ := maxAbsDiff(refHidden, batHidden)
	if mx > 1e-2 {
		t.Fatalf("last-hidden max-abs %.4e > 1e-2 (dispatch/wiring bug suspected)", mx)
	}
	t.Logf("last-hidden cosine=%.6f max-abs=%.3e", cosine(refHidden, batHidden), mx)

	if bat.Cache.Len() != ref.Cache.Len() {
		t.Fatalf("cache len %d != %d", bat.Cache.Len(), ref.Cache.Len())
	}
	for l := 0; l < cfg.NumLayers; l++ {
		check := func(name string, a, b []float32) {
			t.Helper()
			if len(a) != len(b) {
				t.Fatalf("layer %d %s len %d != %d", l, name, len(a), len(b))
			}
			var refSq, mx float64
			for i := range a {
				d := float64(a[i] - b[i])
				if ad := math.Abs(d); ad > mx {
					mx = ad
				}
				refSq += float64(a[i]) * float64(a[i])
			}
			rms := math.Sqrt(refSq / float64(len(a)))
			if rms < 1e-12 {
				return // a ~zero vector; max-abs is the only meaningful bound
			}
			if mx/rms > 2e-3 {
				t.Fatalf("layer %d %s: max-abs/RMS %.3e > 2e-3 (abs=%.3e rms=%.3e)", l, name, mx/rms, mx, rms)
			}
		}
		check("K", ref.Cache.K[l], bat.Cache.K[l])
		check("Kraw", ref.Cache.Kraw[l], bat.Cache.Kraw[l])
		check("V", ref.Cache.V[l], bat.Cache.V[l])
	}
	for i := range ref.Cache.pos {
		if ref.Cache.pos[i] != bat.Cache.pos[i] {
			t.Fatalf("pos[%d] %d != %d", i, ref.Cache.pos[i], bat.Cache.pos[i])
		}
	}
}

func TestPrefillBatchedQ4KDeterministic(t *testing.T) {
	cfg := Config{
		HiddenSize: 256, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 64,
		IntermediateSize: 256, VocabSize: 64, RMSNormEps: 1e-6, AttnSoftcap: 50.0, RopeTheta: 10000.0,
	}
	m := NewSynthetic(cfg)
	projs := [][2]any{}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		nHhd := cfg.NumHeads * cfg.HeadDim
		nKVhd := cfg.NumKVHeads * cfg.HeadDim
		projs = append(projs,
			[2]any{p + "self_attn.q_proj.weight", nHhd},
			[2]any{p + "self_attn.k_proj.weight", nKVhd},
			[2]any{p + "self_attn.v_proj.weight", nKVhd},
			[2]any{p + "self_attn.o_proj.weight", cfg.HiddenSize},
			[2]any{p + "mlp.gate_proj.weight", cfg.IntermediateSize},
			[2]any{p + "mlp.up_proj.weight", cfg.IntermediateSize},
			[2]any{p + "mlp.down_proj.weight", cfg.HiddenSize},
		)
	}
	fillQ4KW(t, m, projs, 99)

	prompt := make([]int, 12)
	for i := range prompt {
		prompt[i] = (i*5 + 1) % cfg.VocabSize
	}

	s1 := m.NewSession()
	s1.Q4K = true
	h1 := s1.prefillBatchedQ4K(prompt)
	s2 := m.NewSession()
	s2.Q4K = true
	h2 := s2.prefillBatchedQ4K(prompt)

	for i := range h1 {
		if math.Float32bits(h1[i]) != math.Float32bits(h2[i]) {
			t.Fatalf("hidden[%d]: run1 %v != run2 %v (non-deterministic)", i, h1[i], h2[i])
		}
	}
	for l := 0; l < cfg.NumLayers; l++ {
		for _, pair := range [][3]any{{"K", s1.Cache.K[l], s2.Cache.K[l]}, {"V", s1.Cache.V[l], s2.Cache.V[l]}} {
			name := pair[0].(string)
			a := pair[1].([]float32)
			b := pair[2].([]float32)
			for i := range a {
				if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
					t.Fatalf("layer %d %s[%d]: run1 != run2 (non-deterministic)", l, name, i)
				}
			}
		}
	}
}

func TestQ4KGemmGroupDispatchDeclinesWithoutMetal(t *testing.T) {
	m := &Model{}
	s := m.NewSession() // MetalQ4K defaults false
	if got := s.q4kGemmGroupDispatch([]string{"a", "b"}, make([]float32, 8), 2); got != nil {
		t.Fatalf("q4kGemmGroupDispatch without MetalQ4K = %v, want nil (default prefill path must be untouched)", got)
	}
}

func TestQ4KDecodeGroupDispatchDeclinesWithoutMetal(t *testing.T) {
	m := &Model{}
	s := m.NewSession() // MetalQ4K defaults false
	if got := s.q4kGroupDispatch([]string{"a", "b"}, make([]float32, 8), []int{4, 4}); got != nil {
		t.Fatalf("q4kGroupDispatch without MetalQ4K = %v, want nil (default decode path must be untouched)", got)
	}
}

func TestPrefillBatchedQ4K_ResidentKQuantAndOnDemandQ8(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	cfg := Config{
		HiddenSize: 256, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 64,
		IntermediateSize: 256, VocabSize: 64, RMSNormEps: 1e-6, AttnSoftcap: 50.0, RopeTheta: 10000.0,
	}
	m := NewSynthetic(cfg)

	projs := [][2]any{}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		nHhd := cfg.NumHeads * cfg.HeadDim
		nKVhd := cfg.NumKVHeads * cfg.HeadDim
		projs = append(projs,
			[2]any{p + "self_attn.q_proj.weight", nHhd},
			[2]any{p + "self_attn.k_proj.weight", nKVhd},
			[2]any{p + "self_attn.o_proj.weight", cfg.HiddenSize},
			[2]any{p + "mlp.gate_proj.weight", cfg.IntermediateSize},
			[2]any{p + "mlp.up_proj.weight", cfg.IntermediateSize},
		)
		if l != 0 {
			projs = append(projs,
				[2]any{p + "self_attn.v_proj.weight", nKVhd},
				[2]any{p + "mlp.down_proj.weight", cfg.HiddenSize},
			)
		}
	}
	fillQ4KW(t, m, projs, 99)

	vName := layerPrefix(0) + "self_attn.v_proj.weight"
	vMeta := m.manifest[vName]
	vOut, vIn := vMeta.Shape[0], vMeta.Shape[len(vMeta.Shape)-1]
	vNblk := vIn / qkK
	vRaw := make([]byte, vOut*vNblk*q6kBlockBytes)
	for o := 0; o < vOut; o++ {
		for b := 0; b < vNblk; b++ {
			blk := vRaw[(o*vNblk+b)*q6kBlockBytes:]
			binary.LittleEndian.PutUint16(blk[q6kBlockBytes-2:], f16One)
		}
	}
	if m.kqw == nil {
		m.kqw = make(map[string]*kQuantTensor)
	}
	m.kqw[vName] = quantizeKQuantFromRaw(vRaw, vOut, vIn, kindQ6K)

	downName := layerPrefix(0) + "mlp.down_proj.weight"

	prompt := make([]int, 8)
	for i := range prompt {
		prompt[i] = (i*7 + 3) % cfg.VocabSize
	}

	s := m.NewSession()
	s.Q4K = true

	hidden := s.prefillBatchedQ4K(prompt)
	if len(hidden) != cfg.HiddenSize {
		t.Fatalf("prefillBatchedQ4K returned len %d, want %d", len(hidden), cfg.HiddenSize)
	}
	for i, v := range hidden {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("hidden[%d] is not finite: %v", i, v)
		}
	}

	if m.q8w != nil && m.q8w[vName] != nil {
		t.Fatalf("v_proj was unexpectedly quantized into q8w; should have dispatched to kqw")
	}

	if m.q8w == nil || m.q8w[downName] == nil {
		t.Fatalf("down_proj was not quantized on-demand into q8w")
	}
}

func TestQ8OnDemandQuantize(t *testing.T) {
	cfg := Config{
		HiddenSize: 256, NumLayers: 1, NumHeads: 4, NumKVHeads: 2, HeadDim: 64,
		IntermediateSize: 256, VocabSize: 64, RMSNormEps: 1e-6, AttnSoftcap: 50.0, RopeTheta: 10000.0,
	}
	m := NewSynthetic(cfg)
	name := layerPrefix(0) + "mlp.down_proj.weight"

	qt := m.q8(name)
	if qt == nil {
		t.Fatalf("m.q8(%q) returned nil", name)
	}
	if m.q8w == nil || m.q8w[name] != qt {
		t.Fatalf("m.q8w[%q] not cached", name)
	}
	if qt2 := m.q8(name); qt2 != qt {
		t.Fatalf("second m.q8 call returned different pointer: %p != %p", qt2, qt)
	}

	func() {
		defer func() {
			r := recover()
			if r == nil {
				t.Fatalf("expected panic on nonexistent tensor, got none")
			}
			msg, ok := r.(string)
			if !ok || !strings.Contains(msg, "q8 tensor not built") {
				t.Fatalf("unexpected panic message: %v", r)
			}
		}()
		m.q8("nonexistent.tensor.weight")
	}()

	func() {
		defer func() {
			r := recover()
			if r == nil {
				t.Fatalf("expected panic on 1D tensor, got none")
			}
			msg, ok := r.(string)
			if !ok || !strings.Contains(msg, "q8 tensor not built") {
				t.Fatalf("unexpected panic message: %v", r)
			}
		}()
		normName := layerPrefix(0) + "input_layernorm.weight"
		m.q8(normName)
	}()
}
