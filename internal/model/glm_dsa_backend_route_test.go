package model

import (
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type recordingBackend struct {
	compute.Backend
	mu          sync.Mutex
	shapes      map[[2]int]int            // [out,in] -> MatMul call count
	sites       map[compute.Buffer]string // weight buffer -> upload site ("hal-weight <name>")
	names       map[string]int            // weight NAME -> MatMul call count (resolved from sites)
	sparseCalls int                       // DSASparseAttend call count (the sparse-attention device op)
	sparseSel   int                       // total selected keys handed to DSASparseAttend (proves real work, not an empty call)
	indexCalls  int                       // DSAIndexSelect call count (the indexer score + top-k device op)
	indexKeys   int                       // total cached keys scored by DSAIndexSelect (proves real selection work)
}

func newRecordingBackend(be compute.Backend) *recordingBackend {
	return &recordingBackend{Backend: be, shapes: map[[2]int]int{}, sites: map[compute.Buffer]string{}, names: map[string]int{}}
}

func (r *recordingBackend) UploadClass(t compute.Tensor, as compute.Dtype, class compute.MemoryClass, site string) compute.Tensor {
	if b := t.Buf(); b != nil {
		r.mu.Lock()
		r.sites[b] = site
		r.mu.Unlock()
	}
	return r.Backend.Upload(t, as)
}

func (r *recordingBackend) DSASparseAttend(q, selK, selV compute.Tensor, nSel, nH, qkHead, vHead int, scale float32) compute.Tensor {
	r.mu.Lock()
	r.sparseCalls++
	r.sparseSel += nSel
	r.mu.Unlock()
	return r.Backend.(compute.DSASparseBackend).DSASparseAttend(q, selK, selV, nSel, nH, qkHead, vHead, scale)
}

func (r *recordingBackend) sparse() (calls, sel int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.sparseCalls, r.sparseSel
}

func (r *recordingBackend) DSAIndexSelect(indexQ, indexK, weights compute.Tensor, nKeys, nH, indexDim, queryPos, topK int, scale float32) []int {
	r.mu.Lock()
	r.indexCalls++
	r.indexKeys += nKeys
	r.mu.Unlock()
	return r.Backend.(compute.DSAIndexBackend).DSAIndexSelect(indexQ, indexK, weights, nKeys, nH, indexDim, queryPos, topK, scale)
}

func (r *recordingBackend) index() (calls, keys int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.indexCalls, r.indexKeys
}

func (r *recordingBackend) record(w compute.Tensor) {
	if len(w.Shape) != 2 {
		return
	}
	r.mu.Lock()
	r.shapes[[2]int{w.Shape[0], w.Shape[1]}]++
	if site, ok := r.sites[w.Buf()]; ok {
		r.names[weightNameFromSite(site)]++
	}
	r.mu.Unlock()
}

func (r *recordingBackend) MatMul(w, x compute.Tensor) compute.Tensor {
	r.record(w)
	return r.Backend.MatMul(w, x)
}

func (r *recordingBackend) BatchedMatMul(w, X compute.Tensor, P int) compute.Tensor {
	r.record(w)
	return r.Backend.BatchedMatMul(w, X, P)
}

func (r *recordingBackend) saw(out, in int) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.shapes[[2]int{out, in}] > 0
}

func (r *recordingBackend) count(out, in int) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.shapes[[2]int{out, in}]
}

func (r *recordingBackend) namesSeen() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]string, 0, len(r.names))
	for name := range r.names {
		out = append(out, name)
	}
	return out
}

func (r *recordingBackend) sawName(name string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.names[name] > 0
}

func weightNameFromSite(site string) string {
	const p = "hal-weight "
	if strings.HasPrefix(site, p) {
		return site[len(p):]
	}
	return site
}

func TestGLMMoeDsaBackendRoutesAttentionProjections(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensors(t)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	if !m.Cfg.isGLMMoeDsa() {
		t.Fatalf("model family = %q, want glm_moe_dsa", m.Cfg.archFamilyKey())
	}
	prompt := []int{3, 17, 5, 23}

	rec := newRecordingBackend(compute.Default())
	sBE := m.NewBackendSession(rec)
	if sBE.Backend == nil {
		t.Fatalf("NewBackendSession produced a nil-backend session")
	}
	lBE := sBE.Prefill(prompt)

	nH := cfg.NumHeads
	qkHead := cfg.QKNopeHeadDim + cfg.QKRopeHeadDim
	want := []struct {
		name    string
		out, in int
	}{
		{"q_a_proj", cfg.QLoraRank, cfg.HiddenSize},
		{"q_b_proj", nH * qkHead, cfg.QLoraRank},
		{"kv_a_proj_with_mqa", cfg.KVLoraRank + cfg.QKRopeHeadDim, cfg.HiddenSize},
		{"kv_b_proj", nH * (cfg.QKNopeHeadDim + cfg.VHeadDim), cfg.KVLoraRank},
		{"o_proj", cfg.HiddenSize, nH * cfg.VHeadDim},
		{"indexer.wq_b", cfg.IndexNHeads * cfg.IndexHeadDim, cfg.QLoraRank},
		{"indexer.wk", cfg.IndexHeadDim, cfg.HiddenSize},
		{"indexer.weights_proj", cfg.IndexNHeads, cfg.HiddenSize},
	}
	for _, w := range want {
		if !rec.saw(w.out, w.in) {
			t.Errorf("GLM-DSA attention projection %s [%d,%d] never reached backend MatMul (still host-resident)", w.name, w.out, w.in)
		}
	}

	lCPU := m.NewSession().Prefill(prompt)
	if len(lCPU) != cfg.VocabSize || len(lBE) != cfg.VocabSize {
		t.Fatalf("logits shape cpu=%d be=%d want vocab=%d", len(lCPU), len(lBE), cfg.VocabSize)
	}
	aCPU, aBE := glmDsaArgmax(lCPU), glmDsaArgmax(lBE)
	if aCPU != aBE {
		t.Fatalf("GLM-DSA backend (incl. attention projections) argmax %d != CPU argmax %d", aBE, aCPU)
	}
	d, at := maxAbsDiff(lCPU, lBE)
	if d > 1e-3 {
		t.Fatalf("GLM-DSA backend forward max|Δ|=%.3e at %d (> 1e-3 f32-order floor) — routing bug", d, at)
	}
	t.Logf("GLM-DSA attention projections on backend %q: all 8 reached MatMul; argmax-exact (%d), max|Δ|=%.3e vs all-host",
		rec.Name(), aBE, d)
}

func TestGLMMoeDsaBackendRoutesSparseAttention(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensors(t)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	if !m.Cfg.isGLMMoeDsa() {
		t.Fatalf("model family = %q, want glm_moe_dsa", m.Cfg.archFamilyKey())
	}
	prompt := []int{3, 17, 5, 23}

	rec := newRecordingBackend(compute.Default())
	if _, ok := compute.Backend(rec).(compute.DSASparseBackend); !ok {
		t.Fatalf("recordingBackend over %q is not a DSASparseBackend — sparse attend would fall back to host", rec.Name())
	}
	sBE := m.NewBackendSession(rec)
	if sBE.Backend == nil {
		t.Fatalf("NewBackendSession produced a nil-backend session")
	}
	lBE := sBE.Prefill(prompt)

	calls, sel := rec.sparse()
	if calls == 0 {
		t.Fatalf("GLM-DSA sparse attention never reached the backend DSASparseAttend (still host-resident)")
	}
	if sel == 0 {
		t.Fatalf("GLM-DSA sparse attention reached the backend but over 0 selected keys (empty/no-op routing)")
	}

	lCPU := m.NewSession().Prefill(prompt)
	if len(lCPU) != cfg.VocabSize || len(lBE) != cfg.VocabSize {
		t.Fatalf("logits shape cpu=%d be=%d want vocab=%d", len(lCPU), len(lBE), cfg.VocabSize)
	}
	aCPU, aBE := glmDsaArgmax(lCPU), glmDsaArgmax(lBE)
	if aCPU != aBE {
		t.Fatalf("GLM-DSA backend (incl. sparse attention) argmax %d != CPU argmax %d", aBE, aCPU)
	}
	d, at := maxAbsDiff(lCPU, lBE)
	if d > 1e-3 {
		t.Fatalf("GLM-DSA backend forward max|Δ|=%.3e at %d (> 1e-3 f32-order floor) — sparse-attend routing bug", d, at)
	}
	t.Logf("GLM-DSA sparse attention on backend %q: %d DSASparseAttend calls over %d selected keys; argmax-exact (%d), max|Δ|=%.3e vs all-host",
		rec.Name(), calls, sel, aBE, d)
}
