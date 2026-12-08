package model

import (
	"errors"
	"fmt"
	"math"
	"os"
	"time"
)

func (s *Session) VerifyForward(ids []int, pos []int, allow func(q, k int) bool) [][]float32 {
	P := len(ids)
	if P == 0 {
		return nil
	}
	if os.Getenv("FAK_MODEL_RAGGED_VERIFY_PACK") == "1" {
		_, _ = NewRaggedVerifyPack([]int{P})
	}
	if !verifyForwardBatchedOK(s) {
		if allow != nil {
			return nil // tree verify needs the masked batched attention; unsupported regime
		}
		return s.verifyForwardSequential(ids) // chain fallback: correct, universal, not single-pass
	}
	if isMetalQwenHybridVerifyEnvelope(s) {
		return s.verifyForwardQwenHybrid(ids, pos, allow)
	}
	return s.verifyForwardBatched(ids, pos, allow)
}

func (s *Session) verifyForwardQwenHybrid(ids []int, pos []int, allow func(q, k int) bool) [][]float32 {
	if allow != nil {
		return nil // tree verify needs masked batched attention; unsupported regime for recurrent GDN
	}
	if len(ids) == 0 {
		return nil
	}
	rows, err := s.qwen35VerifyPanel(ids, nil)
	if err != nil {
		return s.verifyForwardSequential(ids)
	}
	return rows
}

const (
	targetVerificationReceiptSchema      = "fak-target-verification/1"
	targetVerificationEngine             = "fak-native"
	targetVerificationBatchedPath        = "fak-native/batched-target-verify-v1"
	targetVerificationQwen38Path         = "fak-native/f32/qwen3.8-whole-sequence-target-verify-v1"
	targetVerificationQwen38PanelPath    = "fak-native/f32/qwen3.8-incremental-target-verify-v1"
	targetVerificationQwen38DevicePath   = "fak-native/device/qwen3.8-sequence-target-verify-v1"
	targetVerificationBoundaryRejectPath = "fak-native/boundary-target-reject-v1"
	// Kept as the explicit panel spelling for internal callers and tests.
	targetVerificationQwen38DevicePanelPath = targetVerificationQwen38DevicePath
	targetVerificationDecodePath            = "fak-native/ordinary-target-decode-v1"
	qwen38VerifyBoundaryTolerance           = float32(2e-5)
)

func (s *Session) verifyQwen35MTPPanel(ids []int, boundaryLogits []float32) (rows [][]float32, receipt TargetVerificationReceipt, err error) {
	if qwen35DevicePanelAdvertised(s) {
		return s.verifyQwen35DevicePanel(ids, boundaryLogits)
	}
	receipt = TargetVerificationReceipt{Schema: targetVerificationReceiptSchema, Engine: targetVerificationEngine, Path: targetVerificationDecodePath, DraftTokens: len(ids)}
	setup := time.Now()
	err = s.admitQwen35VerifyPanel(ids)
	if err == nil && len(boundaryLogits) != s.M.Cfg.VocabSize {
		err = targetVerificationDowngrade("incremental target boundary logits width differs from vocabulary")
	}
	receipt.Accounting.Setup = measuredSpeculativeCost(setup)
	if err != nil {
		return nil, receipt, err
	}
	receipt.Path = targetVerificationQwen38PanelPath
	receipt.TargetVerificationOperations = 1
	started := time.Now()
	defer func() {
		receipt.Accounting.TargetVerification = measuredSpeculativeCost(started)
		if recovered := recover(); recovered != nil {
			rows = nil
			err = fmt.Errorf("model: incremental Qwen3.8 target verification: %v", recovered)
		}
	}()
	rows, err = s.qwen35VerifyPanel(ids, nil)
	if err != nil {
		return nil, receipt, err
	}
	if len(rows) != len(ids) {
		return nil, receipt, fmt.Errorf("model: incremental target returned %d rows for %d drafts", len(rows), len(ids))
	}
	for _, row := range rows {
		if len(row) != s.M.Cfg.VocabSize {
			return nil, receipt, fmt.Errorf("model: incremental target returned malformed logits")
		}
	}
	receipt.OneOperation = true
	return rows, receipt, nil
}

// fak-native target decode; it must not count that N-step path as one verify.
var ErrTargetVerificationDowngrade = errors.New("model: one-operation target verification downgraded")

type TargetVerificationDowngradeError struct {
	Reason string
}

func (e *TargetVerificationDowngradeError) Error() string {
	if e == nil || e.Reason == "" {
		return ErrTargetVerificationDowngrade.Error()
	}
	return fmt.Sprintf("%v: %s; use ordinary fak-native target decode", ErrTargetVerificationDowngrade, e.Reason)
}

func (e *TargetVerificationDowngradeError) Unwrap() error {
	return ErrTargetVerificationDowngrade
}

type qwen38TargetForward func(*Model, []int) *Activations

func (s *Session) VerifyForwardOneOperation(ids []int, boundaryLogits []float32) (rows [][]float32, receipt TargetVerificationReceipt, err error) {
	scope := s.beginBackendExecution()
	defer scope.finishError(&err)
	return s.verifyForwardOneOperation(ids, boundaryLogits, nil)
}

func (s *Session) verifyForwardOneOperation(ids []int, boundaryLogits []float32, forward qwen38TargetForward) (rows [][]float32, receipt TargetVerificationReceipt, err error) {
	receipt = TargetVerificationReceipt{
		Schema:      targetVerificationReceiptSchema,
		Engine:      targetVerificationEngine,
		Path:        targetVerificationDecodePath,
		DraftTokens: len(ids),
	}
	setupStart := time.Now()
	setupMeasured := false
	finishSetup := func() {
		if setupMeasured {
			return
		}
		receipt.Accounting.Setup.Nanoseconds += time.Since(setupStart).Nanoseconds()
		receipt.Accounting.Setup.Measured = true
		setupMeasured = true
	}
	defer func() {
		finishSetup()
	}()
	if len(ids) == 0 {
		receipt.OneOperation = true
		return nil, receipt, nil
	}
	if s == nil || s.M == nil || s.Cache == nil {
		return nil, receipt, targetVerificationDowngrade("target session or host cache is unavailable")
	}
	if forward == nil && verifyForwardBatchedOK(s) && !isMetalQwenHybridVerifyEnvelope(s) {
		finishSetup()
		started := time.Now()
		rows = s.verifyForwardBatched(ids, nil, nil)
		receipt.Accounting.TargetVerification = measuredSpeculativeCost(started)
		receipt.Path = targetVerificationBatchedPath
		receipt.TargetVerificationOperations = 1
		receipt.OneOperation = true
		return rows, receipt, nil
	}

	prefix, reason := qwen38OneOperationPrefix(s)
	if reason != "" {
		return nil, receipt, targetVerificationDowngrade(reason)
	}
	if len(prefix) == 0 {
		return nil, receipt, targetVerificationDowngrade("target token lineage prefix is empty")
	}
	if len(boundaryLogits) != s.M.Cfg.VocabSize {
		return nil, receipt, targetVerificationDowngrade(fmt.Sprintf(
			"boundary logits width %d differs from Qwen3.8 vocabulary %d",
			len(boundaryLogits), s.M.Cfg.VocabSize,
		))
	}
	if forward == nil {
		forward = func(m *Model, tokens []int) *Activations { return m.Forward(tokens) }
	}
	tokens := append(prefix, ids...)
	finishSetup()
	started := time.Now()
	receipt.TargetVerificationOperations = 1
	defer func() {
		if recovered := recover(); recovered != nil {
			rows = nil
			err = fmt.Errorf("model: Qwen3.8 one-operation target verification: %v", recovered)
			receipt.Accounting.Recovery = measuredSpeculativeCost(started)
		}
	}()
	act := forward(s.M, tokens)
	receipt.Accounting.TargetVerification = measuredSpeculativeCost(started)
	if act == nil || len(act.Logits) != len(tokens) {
		return nil, receipt, fmt.Errorf("model: Qwen3.8 one-operation target verification returned %d rows for %d tokens", verificationRows(act), len(tokens))
	}
	boundary := act.Logits[len(prefix)-1]
	if len(boundary) != len(boundaryLogits) || argmaxF32(boundary) != argmaxF32(boundaryLogits) ||
		maxAbsF32Delta(boundary, boundaryLogits) > qwen38VerifyBoundaryTolerance {
		receipt.DowngradeReason = "cacheless Qwen3.8 boundary calibration diverged from the live target"
		return nil, receipt, targetVerificationDowngrade(receipt.DowngradeReason)
	}
	rows = make([][]float32, len(ids))
	for i := range rows {
		rows[i] = append([]float32(nil), act.Logits[len(prefix)+i]...)
	}
	receipt.Path = targetVerificationQwen38Path
	receipt.OneOperation = true
	return rows, receipt, nil
}

func qwen38OneOperationPrefix(s *Session) ([]int, string) {
	if !s.M.Cfg.IsQwen35Hybrid() && !s.M.Cfg.isQwen35TextFamily() {
		return nil, "target architecture is not the witnessed Qwen3.8 hybrid"
	}
	if s.Backend != nil || s.Quant || s.Q4 || s.Q4K || s.F16 || s.GPTQ ||
		s.MetalQ4K || s.PrecisionPolicy != nil {
		return nil, "only the native f32/Metal Qwen3.8 target is admitted"
	}
	cfg := s.M.Cfg
	if cfg.IsMoE() || cfg.DenseMLP || cfg.Alibi || cfg.BlockTopology != PreNorm ||
		!cfg.AttnOutputGate || !cfg.NormGain1p || cfg.LayerNorm || cfg.hasLayerSpecificRopeTheta() ||
		cfg.usesMLAMoELayout() {
		return nil, "Qwen3.8 target topology is outside the witnessed dense PreNorm hybrid envelope"
	}
	if s.Cache.lineage.fault != "" {
		return nil, "target token lineage is invalid: " + s.Cache.lineage.fault
	}
	if len(s.Cache.pos) == 0 || len(s.Cache.pos) != len(s.Cache.lineage.ids) {
		return nil, fmt.Sprintf("target token lineage positions=%d ids=%d", len(s.Cache.pos), len(s.Cache.lineage.ids))
	}
	prefix := make([]int, len(s.Cache.lineage.ids))
	for i, pos := range s.Cache.pos {
		if pos != i {
			return nil, fmt.Sprintf("target prefix position %d carries absolute position %d", i, pos)
		}
		token := uint64(s.Cache.lineage.ids[i])
		if token >= uint64(s.M.Cfg.VocabSize) {
			return nil, fmt.Sprintf("target prefix token %d is outside vocabulary %d", token, s.M.Cfg.VocabSize)
		}
		prefix[i] = int(token)
	}
	return prefix, ""
}

func targetVerificationDowngrade(reason string) *TargetVerificationDowngradeError {
	return &TargetVerificationDowngradeError{Reason: reason}
}

func measuredSpeculativeCost(started time.Time) SpeculativeCostComponent {
	return SpeculativeCostComponent{Nanoseconds: max(time.Since(started).Nanoseconds(), 1), Measured: true}
}

func verificationRows(act *Activations) int {
	if act == nil {
		return 0
	}
	return len(act.Logits)
}

func maxAbsF32Delta(a, b []float32) float32 {
	if len(a) != len(b) {
		return float32(math.Inf(1))
	}
	var max float32
	for i := range a {
		d := a[i] - b[i]
		if d < 0 {
			d = -d
		}
		if d > max {
			max = d
		}
	}
	return max
}

func (s *Session) verifyForwardSequential(ids []int) [][]float32 {
	scope := s.beginBackendExecution()
	defer scope.finish()
	return s.verifyForwardSequentialOwned(ids)
}

func (s *Session) verifyForwardSequentialOwned(ids []int) [][]float32 {
	out := make([][]float32, len(ids))
	for i, id := range ids {
		out[i] = append([]float32(nil), s.stepOwned(id)...)
	}
	return out
}

func isMetalQwenHybridVerifyEnvelope(s *Session) bool {
	if s == nil || s.M == nil || s.Cache == nil {
		return false
	}
	cfg := s.M.Cfg
	if !cfg.IsQwen35Hybrid() && !cfg.isQwen35TextFamily() {
		return false
	}
	if s.Backend != nil || s.PrecisionPolicy != nil || s.GPTQ || s.Q4 || s.F16 || s.Quant || s.Q4K || s.MetalQ4K {
		return false
	}
	if cfg.IsMoE() || cfg.DenseMLP || cfg.Alibi || cfg.BlockTopology != PreNorm ||
		!cfg.AttnOutputGate || !cfg.NormGain1p || cfg.LayerNorm || cfg.hasLayerSpecificRopeTheta() ||
		cfg.usesMLAMoELayout() {
		return false
	}
	if s.M.lora != nil || cfg.EnableResidualHook || s.activeTap() != nil {
		return false
	}
	return true
}

func verifyForwardBatchedOK(s *Session) bool {
	if s == nil || s.M == nil || s.Cache == nil {
		return false
	}
	if isMetalQwenHybridVerifyEnvelope(s) {
		return true
	}
	if s.Backend != nil || s.Quant || s.Q4 || s.Q4K || s.GPTQ || s.Metal || s.MetalQ4K || s.PrecisionPolicy != nil {
		return false
	}
	cfg := s.M.Cfg
	if cfg.usesMLAMoELayout() || s.prefillNeedsTokenLoop() {
		return false
	}
	return true
}

func (s *Session) verifyForwardBatched(ids []int, pos []int, allow func(q, k int) bool) [][]float32 {
	dispatchWorkers := currentWorkerCount()
	m, cfg := s.M, s.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	grp := cfg.GroupSize()
	eps := float32(cfg.RMSNormEps)
	w := nKV * hd
	scale := cfg.attnScale()
	attnCap := float32(cfg.AttnSoftcap)
	P := len(ids)
	base := s.Cache.Len()
	if pos == nil {
		pos = make([]int, P)
		for q := 0; q < P; q++ {
			pos[q] = base + q
		}
	}

	embed := m.embedRows()
	X := make([]float32, P*H)
	for q, id := range ids {
		copy(X[q*H:(q+1)*H], embed[id*H:(id+1)*H])
		scaleEmbedInPlace(X[q*H:(q+1)*H], cfg)
	}

	cosP := make([][]float32, P)
	sinP := make([][]float32, P)
	for q := 0; q < P; q++ {
		cosP[q], sinP[q] = ropeRow(cfg, pos[q])
	}

	var treeKeys [][]int
	maxKeys := 0
	if allow != nil {
		treeKeys = make([][]int, P)
		for q := 0; q < P; q++ {
			keys := make([]int, 0, base+P)
			for j := 0; j < base; j++ {
				keys = append(keys, j)
			}
			for k := 0; k < P; k++ {
				if allow(q, k) {
					keys = append(keys, base+k)
				}
			}
			treeKeys[q] = keys
			maxKeys = max(maxKeys, len(keys))
		}
	}

	for l := 0; l < cfg.NumLayers; l++ {
		lp := func(str string) string { return layerName(l, str) }

		Xn := make([]float32, P*H)
		parFor(P, dispatchWorkers, func(lo, hi int) {
			wIn := m.tensor(lp("input_layernorm.weight"))
			bIn := m.tensorOptional(lp("input_layernorm.bias"))
			for q := lo; q < hi; q++ {
				copy(Xn[q*H:(q+1)*H], normCfg(X[q*H:(q+1)*H], wIn, bIn, eps, cfg))
			}
		})

		Q := matMulBatch(m.tensor(lp("self_attn.q_proj.weight")), Xn, nH*hd, H, P)
		K := matMulBatch(m.tensor(lp("self_attn.k_proj.weight")), Xn, w, H, P)
		V := matMulBatch(m.tensor(lp("self_attn.v_proj.weight")), Xn, w, H, P)
		for q := 0; q < P; q++ {
			m.applyProjBias(l, Q[q*nH*hd:(q+1)*nH*hd], K[q*w:(q+1)*w], V[q*w:(q+1)*w])
			m.applyLayerQKNorm(l, Q[q*nH*hd:(q+1)*nH*hd], K[q*w:(q+1)*w])
		}

		Kraw := append([]float32(nil), K...)
		parFor(P, dispatchWorkers, func(lo, hi int) {
			for q := lo; q < hi; q++ {
				ropeRowQKInto(Q[q*nH*hd:(q+1)*nH*hd], K[q*w:(q+1)*w], cosP[q], sinP[q], hd, nH, nKV)
			}
		})

		Kl, Vl, Wl, attnOut := preparePrefillAttention(s.Cache, l, Kraw, K, V, cfg, P, nH, hd)
		if allow == nil {
			parFor(P, dispatchWorkers, func(lo, hi int) {
				for q := lo; q < hi; q++ {
					nPos := base + q + 1
					j0 := windowLoContig(nPos, base+q, Wl)
					for h := 0; h < nH; h++ {
						kvh := h / grp
						qh := packedHead(Q, q, nH*hd, h, hd)
						scores := make([]float32, nPos-j0)
						fillAttentionScores(scores, qh, Kl, j0, nPos, w, kvh, hd, scale, dot)
						softcapInPlace(scores, attnCap)
						softmaxInPlace(scores)
						out := packedHead(attnOut, q, nH*hd, h, hd)
						accumulateAttentionValues(out, Vl, scores, j0, nPos, w, kvh, hd)
					}
				}
			})
		} else {
			parFor(P, dispatchWorkers, func(lo, hi int) {
				scratch := make([]float32, maxKeys)
				for q := lo; q < hi; q++ {
					keys := treeKeys[q]
					for h := 0; h < nH; h++ {
						kvh := h / grp
						qh := Q[q*nH*hd+h*hd : q*nH*hd+(h+1)*hd]
						scores := scratch[:len(keys)]
						for idx, j := range keys {
							kh := Kl[j*w+kvh*hd : j*w+(kvh+1)*hd]
							scores[idx] = dot(qh, kh) * scale
						}
						softcapInPlace(scores, attnCap)
						softmaxInPlace(scores)
						out := attnOut[q*nH*hd+h*hd : q*nH*hd+(h+1)*hd]
						for idx, j := range keys {
							vh := Vl[j*w+kvh*hd : j*w+(kvh+1)*hd]
							wj := scores[idx]
							saxpy(out, vh, wj)
						}
					}
				}
			})
		}

		O := matMulBatch(m.tensor(lp("self_attn.o_proj.weight")), attnOut, H, nH*hd, P)
		for q := 0; q < P; q++ {
			m.addBiasIfPresent(O[q*H:(q+1)*H], lp("self_attn.o_proj.bias"))
		}
		for i := range X {
			X[i] += O[i]
		}

		if cfg.IsMoE() {
			m.prefillRowFFN(l, X, P, H, eps, cfg, f32Kernel{m})
			continue
		}

		Xn2 := make([]float32, P*H)
		parFor(P, dispatchWorkers, func(lo, hi int) {
			wPost := m.tensor(lp("post_attention_layernorm.weight"))
			bPost := m.tensorOptional(lp("post_attention_layernorm.bias"))
			for q := lo; q < hi; q++ {
				copy(Xn2[q*H:(q+1)*H], normCfg(X[q*H:(q+1)*H], wPost, bPost, eps, cfg))
			}
		})
		Down := m.batchedGatedMLP(lp, Xn2, P, H, cfg.IntermediateSize, cfg)
		for i := range X {
			X[i] += Down[i]
		}
	}

	for q := 0; q < P; q++ {
		s.Cache.appendPosition(pos[q], ids[q])
	}
	out := make([][]float32, P)
	for q := 0; q < P; q++ {
		out[q] = s.head(m.finalNorm(X[q*H : (q+1)*H]))
	}
	return out
}
