//go:build darwin && arm64 && cgo

package model

import (
	"fmt"
	"os"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

var (
	metalDecMu     sync.Mutex
	metalDecReady  = map[*Model]bool{} // models whose decode topology is registered + uploaded
	metalDecFailed = map[*Model]bool{} // models whose decode topology upload/config declined
	metalKVSession *Session
	metalKVLen     int

	metalDecodeEnvOnce sync.Once
	metalDecodeEnv     bool
)

func metalDecodeEnabled(s *Session) bool {
	metalDecodeEnvOnce.Do(func() { metalDecodeEnv = os.Getenv("FAK_METAL_DECODE") != "" })
	return s.Metal || metalDecodeEnv
}

func (m *Model) metalDecodeConfig() bool {
	metalDecMu.Lock()
	defer metalDecMu.Unlock()
	if metalDecReady[m] {
		return true
	}
	if metalDecFailed[m] {
		return false
	}
	fail := func(cache bool) bool {
		if cache {
			metalDecFailed[m] = true
		}
		return false
	}
	cfg := m.Cfg
	if cfg.IsQwen35Hybrid() || cfg.IsMoE() || cfg.QKNorm {
		return fail(true) // resident decode forward v0 is the dense, no-QK-norm architecture only
	}
	if m.q8layers == nil {
		return fail(false) // Q8 layer cache not built (Quantize not run / not a Q8 session)
	}
	up := func(qt *q8Tensor) int {
		w := metalgemm.UploadQ8(qt.q, qt.d, qt.out, qt.in)
		if w == nil {
			return -1
		}
		return w.ID()
	}
	scale := cfg.attnScale()
	metalgemm.DecodeConfig(cfg.NumLayers, cfg.HiddenSize, cfg.HeadDim, cfg.NumHeads, cfg.NumKVHeads,
		cfg.IntermediateSize, float32(cfg.RMSNormEps), float32(cfg.RopeTheta), scale, cfg.AttentionBias)
	for l := 0; l < cfg.NumLayers; l++ {
		ql := m.q8Layer(l)
		qid, kid, vid, oid := up(ql.qProj), up(ql.kProj), up(ql.vProj), up(ql.oProj)
		gid, uid, did := up(ql.gateProj), up(ql.upProj), up(ql.downProj)
		if qid < 0 || kid < 0 || vid < 0 || oid < 0 || gid < 0 || uid < 0 || did < 0 {
			return fail(true)
		}
		inN := metalgemm.UploadVec(ql.inputNorm)
		postN := metalgemm.UploadVec(ql.postNorm)
		qb, kb, vb := -1, -1, -1
		if cfg.AttentionBias {
			qb = metalgemm.UploadVec(ql.qBias)
			kb = metalgemm.UploadVec(ql.kBias)
			vb = metalgemm.UploadVec(ql.vBias)
		}
		metalgemm.DecodeLayer(l, qid, kid, vid, oid, gid, uid, did, inN, postN, qb, kb, vb)
	}
	finalNorm := metalgemm.UploadVec(m.tensor("model.norm.weight"))
	headWid := up(m.q8Head())
	if finalNorm < 0 || headWid < 0 {
		return fail(true)
	}
	metalgemm.DecodeHead(finalNorm, headWid, cfg.VocabSize)
	metalDecReady[m] = true
	if os.Getenv("FAK_QPROFILE") != "" || os.Getenv("FAK_METAL_DECODE") != "" {
		fmt.Fprintf(os.Stderr, "[metal-decode] GPU-resident Q8 decode forward engaged: %d layers, H=%d nH=%d nKV=%d I=%d bias=%v\n",
			cfg.NumLayers, cfg.HiddenSize, cfg.NumHeads, cfg.NumKVHeads, cfg.IntermediateSize, cfg.AttentionBias)
	}
	return true
}

func (s *Session) metalDecodeLogitsQ8(id, pos int) []float32 {
	m, cfg := s.M, s.M.Cfg
	if !metalDecodeEnabled(s) || !s.Quant || !metalgemm.Available() || !m.metalDecodeConfig() {
		return nil
	}
	H, hd := cfg.HiddenSize, cfg.HeadDim
	w := cfg.NumKVHeads * hd
	L := pos // cache length == the new token's absolute position

	metalDecMu.Lock()
	seed := metalKVSession != s || metalKVLen != L
	metalDecMu.Unlock()

	var Kctx, Vctx []float32
	if seed && L > 0 {
		Kctx = make([]float32, cfg.NumLayers*L*w)
		Vctx = make([]float32, cfg.NumLayers*L*w)
		for l := 0; l < cfg.NumLayers; l++ {
			if len(s.Cache.K[l]) < L*w || len(s.Cache.V[l]) < L*w {
				return nil // cache shorter than expected — defer to the CPU path
			}
			copy(Kctx[l*L*w:(l+1)*L*w], s.Cache.K[l][:L*w])
			copy(Vctx[l*L*w:(l+1)*L*w], s.Cache.V[l][:L*w])
		}
	}

	embed := m.embedRows()
	x := make([]float32, H)
	copy(x, embed[id*H:(id+1)*H])
	scaleEmbedInPlace(x, cfg) // Gemma; no-op for Llama/Qwen

	_, newKpost, newV, logits, ok := metalgemm.DecodeStep(x, Kctx, Vctx, L, cfg.NumLayers, w, H, cfg.VocabSize, seed)
	if !ok || logits == nil {
		return nil // append out of sync (cross-session) or backend declined — caller uses CPU
	}
	metalDecMu.Lock()
	metalKVSession, metalKVLen = s, L+1
	metalDecMu.Unlock()
	for l := 0; l < cfg.NumLayers; l++ {
		s.Cache.K[l] = append(s.Cache.K[l], newKpost[l*w:(l+1)*w]...)
		s.Cache.V[l] = append(s.Cache.V[l], newV[l*w:(l+1)*w]...)
	}
	s.Cache.appendPosition(pos, id)
	logitScaleInPlace(logits, cfg) // Cohere/Gemma2; no-op for Llama/Qwen
	return logits
}
