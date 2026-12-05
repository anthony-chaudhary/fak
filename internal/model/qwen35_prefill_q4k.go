package model

import (
	"fmt"
	"math"
	"os"
	"time"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

func q4kQwen35HybridPrefillOK(cfg Config, promptLen int) bool {
	return qwen35HybridPrefillArchOK(cfg, promptLen)
}

func q4kQwen35HybridPrefillAtPositionOK(cfg Config, promptLen, base int) bool {
	return q4kQwen35HybridPrefillAtPositionOKFor(cfg, promptLen, base, false)
}

const qwen35HybridMetalResidentMinPrompt = 2

func q4kQwen35HybridPrefillAtPositionOKFor(cfg Config, promptLen, base int, metalResident bool) bool {
	if promptLen <= 0 || base < 0 {
		return false
	}
	if base == 0 {
		minFresh := qwen35HybridQBatchMinPrompt
		if metalResident {
			minFresh = qwen35HybridMetalResidentMinPrompt
		}
		if promptLen < minFresh {
			return false
		}
	}
	return q4kQwen35HybridPrefillOK(cfg, max(promptLen, qwen35HybridQBatchMinPrompt))
}

var qwen35ResidentDecodeAutoDisable bool

func SetQwen35ResidentDecodeAuto(on bool) { qwen35ResidentDecodeAutoDisable = !on }

func qwen35ResidentDecodeAutoDisabled() bool { return qwen35ResidentDecodeAutoDisable }

func (s *Session) qwen35ResidentDecodeAutoEligible() bool {
	if s == nil || s.M == nil || s.Cache == nil || s.Backend != nil || !s.Q4K || !s.MetalQ4K {
		return false
	}
	if s.M.prism != nil {
		return false // fused Metal block has no signed Hadamard input stage
	}
	if qwen35ResidentDecodeAutoDisabled() {
		return false
	}
	if newQwen35MetalGDNSequenceBackend == nil || !s.M.Cfg.IsQwen35Hybrid() {
		return false
	}
	if s.qwen35HAL != nil && (s.qwen35HAL.sequenceAccepted || s.qwen35HAL.decodeAccepted) {
		return false
	}
	if _, err := qwen38MetalQ8RuntimeNames(s.M.Cfg); err != nil {
		return false // not a topology the fused block/owner is proven on
	}
	return true
}

type hybridQ4KProj func(name string, Xf []float32, Xq *q8Panel) []float32

type hybridQ4KGroup func(names []string, Xf []float32, Xq *q8Panel) [][]float32

const qwen35PromptPanelQuantum = 32

const qwen35PromptPanelNarrowRows = 128

const qwen35PromptPanelWideLayerWidth = 32 * 2560

// qwen35PromptPanelMaxRows is the widest prompt panel the walk issues for cfg.
func qwen35PromptPanelMaxRows(cfg Config) int {
	if cfg.NumLayers*cfg.HiddenSize <= qwen35PromptPanelWideLayerWidth {
		return metalgemm.PromptPanelMaxTokens
	}
	return min(qwen35PromptPanelNarrowRows, metalgemm.PromptPanelMaxTokens)
}

func qwen35PromptPanelEnds(n, maxRows int) []int {
	if n < qwen35PromptPanelQuantum {
		return nil
	}
	panels := (n + maxRows - 1) / maxRows
	base, wider := n/panels, n%panels
	ends := make([]int, panels)
	end := 0
	for i := range ends {
		end += base
		if i < wider {
			end++
		}
		ends[i] = end
	}
	return ends
}

func (s *Session) tryPrefillQwen35HybridQ4K(ids []int, wantLogits bool) ([]float32, bool) {
	if !q4kQwen35HybridPrefillAtPositionOKFor(s.M.Cfg, len(ids), s.Cache.Len(), s.qwen35HybridMetalResidentPrefill()) {
		return nil, false
	}
	if s.M.Cfg.IsMoE() {
		return s.tryPrefillQwen35MoEHybridQ4K(ids, wantLogits)
	}
	if err := s.demoteQwen35ResidentGDNDecodeToHost(); err != nil {
		panic(err)
	}
	autoAdmitted := false
	if s.qwen35ResidentDecodeAutoEligible() {
		if err := s.EnableQwen35MetalGDNPreprojectedSequence(); err == nil {
			autoAdmitted = true
		}
	}
	if autoAdmitted {
		defer func() { _, _ = s.FinalizeQwen35MetalGDNPreprojectedSequence() }()
	}
	var hidden []float32
	if s.qwen35HAL != nil && s.qwen35HAL.sequenceAccepted {
		if runner, ok := s.qwen35HAL.sequenceBackend.(qwen35MetalForwardSequenceRunner); ok {
			panelEnds := qwen35PromptPanelEnds(len(ids), qwen35PromptPanelMaxRows(s.M.Cfg))
			panelCover := 0
			if len(panelEnds) > 0 {
				panelCover = panelEnds[len(panelEnds)-1]
			}
			if panelCover > 0 {
				nPanels := len(panelEnds)
				var deviceKV *metalgemm.DeviceKV
				var deviceAdmitter qwen35MetalDeviceKVAdmitter
				deviceRetained := false
				deviceBase := s.Cache.Len()
				if admitter, ok := s.qwen35HAL.sequenceBackend.(qwen35MetalDeviceKVAdmitter); ok {
					if kv := admitter.AdmitDeviceKV(s, panelCover); kv != nil {
						deviceAdmitter = admitter
						deviceKV = kv
						s.q4kHybridPrefillDevicePanels = 0
						s.q4kHybridPrefillDeviceRows = 0
					}
				}
				if deviceKV != nil {
					defer func() {
						if deviceRetained {
							return
						}
						if attached := deviceAdmitter.DetachDeviceKV(); attached != nil {
							attached.Close()
						}
					}()
				}
				var agg Qwen35MetalForwardSequenceReceipt
				var aggValid bool
				selectedPanels := nPanels
				executedPanels := 0
				executedRows := 0
				start := 0
				for _, end := range panelEnds {
					panelIDs := ids[start:end]
					start = end
					h, receipt, accepted, err := runner.Qwen35MetalForwardSequence(s, panelIDs)
					if !accepted {
						break
					}
					if err != nil {
						if !receipt.Available {
							break
						}
						panic(s.failQwen35MetalForwardSequence(err))
					}
					hidden = h
					executedPanels++
					executedRows += len(panelIDs)
					if !aggValid {
						agg = receipt
						agg.SelectedPanels = selectedPanels
						agg.ExecutedPanels = 1
						agg.FallbackCount = 0
						agg.Device = metalgemm.DeviceName()
						agg.SourceRevision = qwen35MetalReceiptSourceRevision
						agg.ArtifactSHA256 = qwen35MetalReceiptArtifactSHA256
						aggValid = true
					} else {
						agg.ExecutedPanels++
						agg.Tokens += receipt.Tokens
						agg.CommandBuffers += receipt.CommandBuffers
						agg.Encoders += receipt.Encoders
						agg.IntermediateWaits += receipt.IntermediateWaits
						agg.IntermediateReadbacks += receipt.IntermediateReadbacks
						agg.TerminalWaits += receipt.TerminalWaits
						agg.TerminalReadbacks += receipt.TerminalReadbacks
						agg.HostUploadBytes += receipt.HostUploadBytes
						agg.HostReadbackBytes += receipt.HostReadbackBytes
						agg.AllocatedBuffers = max(agg.AllocatedBuffers, receipt.AllocatedBuffers)
						agg.RetainedBufferBytes = max(agg.RetainedBufferBytes, receipt.RetainedBufferBytes)
						agg.Committed = agg.Committed && receipt.Committed
						agg.CompletedWait = agg.CompletedWait && receipt.CompletedWait
						agg.TimingAvailable = agg.TimingAvailable && receipt.TimingAvailable
						agg.GPUMilliseconds += receipt.GPUMilliseconds
						agg.WaitMilliseconds += receipt.WaitMilliseconds
						if receipt.StateIdentity != nil {
							agg.StateIdentity = receipt.StateIdentity
						}
					}
				}
				if executedPanels > 0 {
					covered := executedRows
					if deviceAdmitter != nil && deviceKV != nil {
						if err := deviceAdmitter.ReconcileDeviceKV(s, deviceBase, covered); err != nil {
							panic(s.failQwen35MetalForwardSequence(err))
						}
						if keeper, ok := deviceAdmitter.(qwen35MetalDeviceKVKeeper); ok {
							deviceRetained = keeper.KeepDeviceKV(s)
						}
						if !deviceRetained {
							if attached := deviceAdmitter.DetachDeviceKV(); attached != nil {
								attached.Close()
							}
						}
					}
					rem := ids[covered:]
					if len(rem) > 0 {
						hidden = s.prefillQwen35HybridQ4KHidden(rem)
						agg.Tokens += len(rem)
					}
					s.qwen35HAL.setMetalForwardReceipt(agg)
					if !wantLogits {
						return nil, true
					}
					return s.headResident(hidden), true
				}
			}
		}
	}
	hidden = s.prefillQwen35HybridQ4KHidden(ids)
	if !wantLogits {
		return nil, true
	}
	return s.headResident(hidden), true
}

func (s *Session) tryPrefillQwen35MoEHybridQ4K(ids []int, wantLogits bool) ([]float32, bool) {
	if s.MetalQ4K || s.Metal || s.Backend != nil || s.qwen35HAL != nil || !s.qwen35HybridPrefillObserversOK() {
		return nil, false
	}
	hidden := s.prefillQwen35HybridQ4KHidden(ids)
	if !wantLogits {
		return nil, true
	}
	return s.headResident(hidden), true
}

func (s *Session) prefillQwen35HybridQ4KHidden(ids []int) []float32 {
	return s.prefillQwen35HybridQ4KHiddenWithNormWorkspace(ids, s.newQwen35PrefillNormWorkspace(len(ids)))
}

func (s *Session) prefillQwen35HybridQ4KHiddenWithNormWorkspace(ids []int, normWorkspace *qwen35PrefillNormWorkspace) []float32 {
	return s.prefillQwen35HybridQ4KHiddenWithGDNMode(ids, normWorkspace, qwen35GDNHostBuildSelected)
}

func (s *Session) prefillQwen35HybridQ4KHiddenWithGDNMode(ids []int, normWorkspace *qwen35PrefillNormWorkspace, gdnMode qwen35GDNHostMode) []float32 {
	if len(ids) == 0 {
		return nil
	}
	base := s.Cache.Len()
	X := s.prefillQwen35HybridQ4KBandRange(ids, nil, 0, s.M.Cfg.NumLayers, normWorkspace, gdnMode)
	return s.finishQwen35HybridQ4KPanel(ids, X, base)
}

func (s *Session) prefillQwen35HybridQ4KBandRange(ids []int, panel []float32, lo, hi int, normWorkspace *qwen35PrefillNormWorkspace, gdnMode qwen35GDNHostMode) []float32 {
	m, cfg := s.M, s.M.Cfg
	H := cfg.HiddenSize
	P := len(ids)
	if P == 0 || (panel == nil && lo != 0) || (panel != nil && len(panel) != P*H) || lo < 0 || hi > cfg.NumLayers || lo > hi {
		panic(fmt.Sprintf("model: qwen35 q4k hybrid band [%d,%d) with panel %d floats for %d tokens x %d hidden", lo, hi, len(panel), P, H))
	}
	profile := os.Getenv("FAK_QPROFILE") != ""
	var start time.Time
	if profile {
		start = time.Now()
	}
	var gemmTime time.Duration
	var q4kTime, q8Time, q6kTime time.Duration
	var q4kGPUCompute time.Duration
	base := s.Cache.Len()
	eps := float32(cfg.RMSNormEps)

	scratch := &q8Panel{}
	qz := func(X []float32, rows, width int, names ...string) *q8Panel {
		if !profile && s.qwen35PrefillQ8PanelUnused(X, rows, width, names) {
			return nil
		}
		t := s.phaseStart()
		quantizeBatchPanelInto(scratch, X, rows, width)
		s.phaseEnd("q8_panel_quantize", t)
		return scratch
	}
	projectRotated := func(name string, Xrot []float32, Xq *q8Panel) []float32 {
		if qt := m.q4kw[name]; qt != nil {
			return s.q4kGemmDispatch(name, qt, Xrot, P)
		}
		if qt := m.kqw[name]; qt != nil {
			return s.kQuantGemmDispatch(name, qt, Xrot, P)
		}
		if qt := m.q2w[name]; qt != nil {
			return q2MatRowsBatch(qt, Xrot, P)
		}
		if m.prism != nil && m.prism.weightWidth[name] != 0 {
			panel := &q8Panel{}
			quantizeBatchPanelInto(panel, Xrot, P, m.prism.weightWidth[name])
			Xq = panel
		}
		return s.q8GemmDispatch(name, m.q8(name), Xq)
	}
	proj := func(name string, Xf []float32, Xq *q8Panel) []float32 {
		return projectRotated(name, m.prismProjectPanel(name, Xf, P), Xq)
	}
	if profile {
		rawProj := proj
		proj = func(name string, Xf []float32, Xq *q8Panel) []float32 {
			t0 := time.Now()
			Y := rawProj(name, Xf, Xq)
			dt := time.Since(t0)
			gemmTime += dt
			switch {
			case m.q4kw[name] != nil:
				q4kTime += dt
				q4kGPUCompute += time.Duration(metalgemm.LastGEMMGPUMs() * float64(time.Millisecond))
			case m.kqw[name] != nil, m.q2w[name] != nil:
				q6kTime += dt
			default:
				q8Time += dt
			}
			return Y
		}
	}
	pgroup := func(names []string, Xf []float32, Xq *q8Panel) [][]float32 {
		out := make([][]float32, len(names))
		t0 := time.Now()
		q4out := s.q4kGemmGroupDispatch(names, Xf, P)
		if profile {
			dt := time.Since(t0)
			if q4out != nil {
				gemmTime += dt
				q4kTime += dt
				q4kGPUCompute += time.Duration(metalgemm.LastGEMMGPUMs() * float64(time.Millisecond))
			}
		}
		if q4out != nil {
			for i := range q4out {
				out[i] = q4out[i]
			}
		}
		t0 = time.Now()
		q8out := s.q8GemmGroupDispatch(names, Xq, P)
		if profile {
			dt := time.Since(t0)
			if q8out != nil {
				gemmTime += dt
				q8Time += dt
			}
		}
		if q8out != nil {
			for i := range q8out {
				if out[i] == nil {
					out[i] = q8out[i]
				}
			}
		}
		allPending := true
		for _, result := range out {
			if result != nil {
				allPending = false
				break
			}
		}
		if !profile && allPending {
			if rotated := s.prismPrefillGroupPanel(names, Xf, P); rotated != nil {
				for i, name := range names {
					out[i] = projectRotated(name, rotated, Xq)
				}
				return out
			}
		}
		for i, name := range names {
			if out[i] == nil {
				out[i] = proj(name, Xf, Xq) // per-weight fallback (already time-accounted by proj)
			}
		}
		return out
	}

	t := s.phaseStart()
	X := panel
	if X == nil {
		X = s.qwen35HybridQ4KEmbedPanel(ids)
	}
	s.phaseEnd("embed", t)

	s.prefillQwen35HybridQ4KMetalUpload()
	ropeRows := s.newQwen35PrefillRopeRows(base, P)

	for l := lo; l < hi; l++ {
		s.prefillQwen35HybridQ4KLayerWithGDNMode(l, X, P, base, eps, proj, pgroup, qz, !s.MetalQ4K && s.Backend == nil, ropeRows, normWorkspace, gdnMode)
	}

	if profile {
		s.profileQwen35HybridQ4KPrefill(P, start, gemmTime, q4kTime, q8Time, q6kTime, q4kGPUCompute)
	}
	return X
}

func (s *Session) finishQwen35HybridQ4KPanel(ids []int, X []float32, base int) []float32 {
	m, cfg := s.M, s.M.Cfg
	H := cfg.HiddenSize
	P := len(ids)
	eps := float32(cfg.RMSNormEps)
	t := s.phaseStart()
	for t := 0; t < P; t++ {
		s.Cache.appendPosition(base+t, ids[t])
	}
	s.phaseEnd("cache_positions", t)
	t = s.phaseStart()
	xf := rmsnormCfg(X[(P-1)*H:P*H], m.tensor("model.norm.weight"), eps, cfg)
	s.phaseEnd("final_norm", t)
	s.q4kHybridPrefillChunks++
	s.q4kHybridPrefillLastBase = base
	return xf
}

func (s *Session) qwen35HybridQ4KEmbedPanel(ids []int) []float32 {
	m, cfg := s.M, s.M.Cfg
	H := cfg.HiddenSize
	X := make([]float32, len(ids)*H)
	if m.Q2KEmbedding != nil {
		scale := cfg.embedScale()
		for t, id := range ids {
			if err := m.Q2KEmbedding.GatherRow(id, X[t*H:(t+1)*H], scale); err != nil {
				panic(err)
			}
		}
		return X
	}
	embed := m.embedRows()
	for t, id := range ids {
		copy(X[t*H:(t+1)*H], embed[id*H:(id+1)*H])
		m.prismInverseEmbeddingRow("model.embed_tokens.weight", X[t*H:(t+1)*H])
		scaleEmbedInPlace(X[t*H:(t+1)*H], cfg)
	}
	return X
}

// ownsQF is private producer provenance, not an inference about nonnil callbacks.
// Only the local builtin proj/pgroup closures in prefillQwen35HybridQ4KHidden
// grant it. Arbitrary callback callers must use the non-owning wrapper above.
func (s *Session) prefillQwen35HybridQ4KLayerOwnedQF(l int, X []float32, P, base int, eps float32, proj hybridQ4KProj, pgroup hybridQ4KGroup, qz hybridQ4KQuantize, ownsQF bool) {
	s.prefillQwen35HybridQ4KLayerWithRopeRows(l, X, P, base, eps, proj, pgroup, qz, ownsQF, nil)
}

func (s *Session) prefillQwen35HybridQ4KLayerWithRopeRows(l int, X []float32, P, base int, eps float32, proj hybridQ4KProj, pgroup hybridQ4KGroup, qz hybridQ4KQuantize, ownsQF bool, ropeRows *qwen35PrefillRopeRows) {
	// Callback entry points never grant reuse of their activation inputs.
	s.prefillQwen35HybridQ4KLayerWithScratch(l, X, P, base, eps, proj, pgroup, qz, ownsQF, ropeRows, nil)
}

func (s *Session) prefillQwen35HybridQ4KLayerWithScratch(l int, X []float32, P, base int, eps float32, proj hybridQ4KProj, pgroup hybridQ4KGroup, qz hybridQ4KQuantize, ownsQF bool, ropeRows *qwen35PrefillRopeRows, normWorkspace *qwen35PrefillNormWorkspace) {
	s.prefillQwen35HybridQ4KLayerWithGDNMode(l, X, P, base, eps, proj, pgroup, qz, ownsQF, ropeRows, normWorkspace, qwen35GDNHostBuildSelected)
}

func (s *Session) prefillQwen35HybridQ4KLayerWithGDNMode(l int, X []float32, P, base int, eps float32, proj hybridQ4KProj, pgroup hybridQ4KGroup, qz hybridQ4KQuantize, ownsQF bool, ropeRows *qwen35PrefillRopeRows, normWorkspace *qwen35PrefillNormWorkspace, gdnMode qwen35GDNHostMode) {
	dispatchWorkers := currentWorkerCount()
	m, cfg := s.M, s.M.Cfg
	H := cfg.HiddenSize
	lp := func(str string) string { return layerName(l, str) }
	Xn := normWorkspace.panel(P, H)
	wIn := m.tensor(lp("input_layernorm.weight"))
	t := s.phaseStart()
	parFor(P, dispatchWorkers, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			if cfg.NormGain1p || cfg.LayerNorm {
				qwen35PrefillNormIntoDisjoint(Xn[t*H:(t+1)*H], X[t*H:(t+1)*H], wIn, eps, cfg)
			} else {
				rmsnormInto(Xn[t*H:(t+1)*H], X[t*H:(t+1)*H], wIn, eps)
			}
		}
	})
	s.phaseEnd("input_norm", t)

	var o []float32
	if cfg.isLinearAttnLayer(l) {
		o = s.prefillQwen35LinearLayerQ4KWithHostChunks(l, Xn, P, proj, pgroup, qz, ownsQF && qwen35GDNHostModeAllows(gdnMode))
	} else {
		o = s.prefillQwen35FullAttnLayerQ4KWithRopeRows(l, Xn, P, base, proj, pgroup, qz, ownsQF, ropeRows)
	}
	t = s.phaseStart()
	parFor(len(X), dispatchWorkers, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			X[i] += o[i]
		}
	})
	s.phaseEnd("attn_residual", t)

	if cfg.IsMoE() {
		t = s.phaseStart()
		s.prefillQwen35RowFFNQ(l, X, P)
		s.phaseEnd("qwen35_moe_row_ffn", t)
		return
	}

	Xn2 := normWorkspace.panel(P, H)
	wPost := m.tensor(lp("post_attention_layernorm.weight"))
	t = s.phaseStart()
	parFor(P, dispatchWorkers, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			if cfg.NormGain1p || cfg.LayerNorm {
				qwen35PrefillNormIntoDisjoint(Xn2[t*H:(t+1)*H], X[t*H:(t+1)*H], wPost, eps, cfg)
			} else {
				rmsnormInto(Xn2[t*H:(t+1)*H], X[t*H:(t+1)*H], wPost, eps)
			}
		}
	})
	s.phaseEnd("post_attn_norm", t)
	I := cfg.IntermediateSize
	gateUpNames := []string{lp("mlp.gate_proj.weight"), lp("mlp.up_proj.weight")}
	Xn2q := qz(Xn2, P, H, gateUpNames...)
	t = s.phaseStart()
	gu := pgroup(gateUpNames, Xn2, Xn2q)
	G, U := gu[0], gu[1]
	s.phaseEnd("mlp_gate_up_proj", t)
	for t := 0; t < P; t++ {
		m.addBiasIfPresent(G[t*I:(t+1)*I], lp("mlp.gate_proj.bias"))
		m.addBiasIfPresent(U[t*I:(t+1)*I], lp("mlp.up_proj.bias"))
	}
	t = s.phaseStart()
	parFor(len(G), dispatchWorkers, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			G[i] = act(G[i], cfg) * U[i]
		}
	})
	s.phaseEnd("mlp_activation", t)
	t = s.phaseStart()
	downName := lp("mlp.down_proj.weight")
	Down := proj(downName, G, qz(G, P, I, downName))
	s.phaseEnd("mlp_down_proj", t)
	for t := 0; t < P; t++ {
		m.addBiasIfPresent(Down[t*H:(t+1)*H], lp("mlp.down_proj.bias"))
	}
	t = s.phaseStart()
	parFor(len(X), dispatchWorkers, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			X[i] += Down[i]
		}
	})
	s.phaseEnd("mlp_residual", t)
}

func (s *Session) prefillQwen35HybridQ4KMetalUpload() {
	if !s.MetalQ4K {
		return
	}
	m := s.M
	m.metalQ4KWeights()
	m.metalQ8Weights()
}

func (s *Session) profileQwen35HybridQ4KPrefill(P int, start time.Time, gemmTime, q4kTime, q8Time, q6kTime, q4kGPUCompute time.Duration) {
	total := time.Since(start)
	rest := total - gemmTime
	if rest < 0 {
		rest = 0
	}
	ms := func(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e6 }
	fmt.Fprintf(os.Stderr, "[metalprof-hybrid P=%d] total=%.1f  gemm+roundtrip=%.1f  rest(recurrence/attn/norm)=%.1f ms path=q4k\n",
		P, ms(total), ms(gemmTime), ms(rest))
	fmt.Fprintf(os.Stderr, "[metalprof-split P=%d] q4k_metal=%.1f  q8_cpu=%.1f  q6k=%.1f ms  (sum=gemm+roundtrip=%.1f) path=q4k\n",
		P, ms(q4kTime), ms(q8Time), ms(q6kTime), ms(gemmTime))
	q4kRoundtrip := q4kTime - q4kGPUCompute
	if q4kRoundtrip < 0 {
		q4kRoundtrip = 0
	}
	fmt.Fprintf(os.Stderr, "[metalprof-q4ksplit P=%d] q4k_gpu_compute=%.1f  q4k_roundtrip=%.1f ms  (sum=q4k_metal=%.1f) path=q4k\n",
		P, ms(q4kGPUCompute), ms(q4kRoundtrip), ms(q4kTime))
}

// ordinaryHost is only granted by the builtin producer; custom callbacks keep
// the original recurrence even in a chunked-host qualification build.
func (s *Session) prefillQwen35LinearLayerQ4KWithHostChunks(l int, Xn []float32, P int, proj hybridQ4KProj, pgroup hybridQ4KGroup, qz hybridQ4KQuantize, ordinaryHost bool) []float32 {
	dispatchWorkers := currentWorkerCount()
	m, cfg := s.M, s.M.Cfg
	H := cfg.HiddenSize
	nK, nV, kHd, vHd, keyDim, valDim, convDim := cfg.linearAttnDims()
	K := cfg.LinearConvKernelDim
	eps := float32(cfg.RMSNormEps)
	p := func(str string) string { return layerName(l, str) }
	if s.Cache.linear == nil {
		s.Cache.linear = newLinearAttnCache(cfg)
	}
	lst := s.Cache.linear.layer(cfg, l)

	inputNames := []string{
		p("linear_attn.in_proj_qkv.weight"), p("linear_attn.in_proj_z.weight"),
		p("linear_attn.in_proj_b.weight"), p("linear_attn.in_proj_a.weight"),
	}
	Xnq := qz(Xn, P, H, inputNames...)
	t := s.phaseStart()
	ip := pgroup(inputNames, Xn, Xnq)
	mixed, zAll, bvec, avec := ip[0], ip[1], ip[2], ip[3]
	s.phaseEnd("qwen35_linear_in_proj", t)

	conv := m.tensor(p("linear_attn.conv1d.weight"))
	aLog := m.tensor(p("linear_attn.A_log"))
	dtBias := m.tensor(p("linear_attn.dt_bias"))
	normW := m.tensor(p("linear_attn.norm.weight"))
	if result, accepted, err := s.tryQwen35GDNPreprojectedSequence(Qwen35GDNPreprojectedSequenceRequest{
		Layer: l, Tokens: P, Mixed: mixed, Z: zAll, B: bvec, A: avec,
		Conv1D: conv, ALog: aLog, DTBias: dtBias, Norm: normW, RMSNormEpsilon: eps,
	}); accepted {
		if err != nil {
			panic(err)
		}
		t = s.phaseStart()
		outName := p("linear_attn.out_proj.weight")
		out := proj(outName, result.Core, qz(result.Core, P, valDim, outName))
		s.phaseEnd("qwen35_linear_out_proj", t)
		return out
	}
	convOut := make([]float32, P*convDim)
	hist := lst.conv
	t = s.phaseStart()
	if K != 4 || !qwen35PrefillConv4(convOut, mixed, conv, hist, P, convDim, dispatchWorkers) {
		parFor(P, dispatchWorkers, func(lo, hi int) {
			for t := lo; t < hi; t++ {
				outRow := convOut[t*convDim : (t+1)*convDim]
				for c := 0; c < convDim; c++ {
					var acc float32
					cb := c * K
					for j := 0; j < K; j++ {
						src := t + j - (K - 1)
						var row []float32
						switch {
						case src >= 0:
							row = mixed[src*convDim : (src+1)*convDim]
						default:
							idx := len(hist) + src
							if idx < 0 {
								continue
							}
							row = hist[idx]
						}
						acc += conv[cb+j] * row[c]
					}
					outRow[c] = silu(acc)
				}
			}
		})
	}
	s.phaseEnd("qwen35_linear_conv", t)
	if !lst.pushConvPrefillTail(mixed, P, convDim, K-1) {
		for t := 0; t < P; t++ {
			lst.pushConvRow(mixed[t*convDim:(t+1)*convDim], K-1)
		}
	}

	scale := float32(1.0 / math.Sqrt(float64(kHd)))
	repeat := nV / nK
	aExp := make([]float32, nV)
	for h := 0; h < nV; h++ {
		aExp[h] = float32(math.Exp(float64(aLog[h])))
	}
	core := make([]float32, P*valDim)
	qNormAll := make([]float32, P*keyDim)
	kNormAll := make([]float32, P*keyDim)
	t = s.phaseStart()
	parFor(P, dispatchWorkers, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			row := convOut[t*convDim : (t+1)*convDim]
			q := row[0:keyDim]
			k := row[keyDim : 2*keyDim]
			qNorm := qNormAll[t*keyDim : (t+1)*keyDim]
			kNorm := kNormAll[t*keyDim : (t+1)*keyDim]
			for h := 0; h < nK; h++ {
				l2normInto(qNorm[h*kHd:(h+1)*kHd], q[h*kHd:(h+1)*kHd], 1e-6)
				l2normInto(kNorm[h*kHd:(h+1)*kHd], k[h*kHd:(h+1)*kHd], 1e-6)
				for i := h * kHd; i < (h+1)*kHd; i++ {
					qNorm[i] *= scale
				}
			}
		}
	})
	s.phaseEnd("qwen35_linear_qk_norm", t)
	t = s.phaseStart()
	vectorized := os.Getenv("FAK_VECTORIZED_DELTANET") == "1" && HasVectorizedDeltaNetFor(kHd, vHd)
	recurrentPhase := "qwen35_linear_recurrent"
	chunked := false
	if s.qwen35GDNHostSelected(ordinaryHost, vectorized, P) {
		result, ok := qwen35GDNHostCompute(qwen35GDNHostInput{
			tokens: P, keyHeads: nK, valueHeads: nV, keyWidth: kHd, valueWidth: vHd,
			q: qNormAll, k: kNormAll, conv: convOut, a: avec, b: bvec,
			aExp: aExp, dtBias: dtBias, state: lst.recurrent,
		}, dispatchWorkers)
		if ok {
			core = result.core
			for h := range lst.recurrent {
				copy(lst.recurrent[h], result.state[h])
			}
			chunked = true
			recurrentPhase = "qwen35_linear_chunked_host"
		}
	}
	if !chunked {
		parFor(nV, dispatchWorkers, func(lo, hi int) {
			for h := lo; h < hi; h++ {
				kh := h / repeat
				st := lst.recurrent[h]
				a := aExp[h]
				dtB := dtBias[h]
				kvmem := make([]float32, vHd)
				delta := make([]float32, vHd)
				for t := 0; t < P; t++ {
					row := convOut[t*convDim : (t+1)*convDim]
					qn := qNormAll[t*keyDim+kh*kHd : t*keyDim+(kh+1)*kHd]
					kn := kNormAll[t*keyDim+kh*kHd : t*keyDim+(kh+1)*kHd]
					vh := row[2*keyDim+h*vHd : 2*keyDim+(h+1)*vHd]
					bt := sigmoidf(bvec[t*nV+h])
					dt := softplus(avec[t*nV+h] + dtB)
					g := float32(math.Exp(float64(-a * dt)))
					if vectorized && qwen35PrefillVectorizedStep(st, qn, kn, vh, core, kvmem, delta, bt, g, t, valDim, h) {
						continue
					}
					if !qwen35PrefillDecayRead(st, kn, kvmem, g, kHd, vHd) {
						for i := range st {
							st[i] *= g
						}
						for d := range kvmem {
							kvmem[d] = 0
						}
						for i := 0; i < kHd; i++ {
							ki := kn[i]
							base := i * vHd
							for d := 0; d < vHd; d++ {
								kvmem[d] = gdnFMA32(st[base+d], ki, kvmem[d])
							}
						}
					}
					for d := 0; d < vHd; d++ {
						delta[d] = (vh[d] - kvmem[d]) * bt
					}
					od := core[t*valDim+h*vHd : t*valDim+(h+1)*vHd]
					for i := 0; i < kHd; i++ {
						ki := kn[i]
						qi := qn[i]
						base := i * vHd
						for d := 0; d < vHd; d++ {
							st[base+d] = gdnFMA32(ki, delta[d], st[base+d])
							od[d] = gdnFMA32(st[base+d], qi, od[d])
						}
					}
				}
			}
		})
	}
	s.phaseEnd(recurrentPhase, t)
	t = s.phaseStart()
	parFor(P*nV, dispatchWorkers, func(lo, hi int) {
		for idx := lo; idx < hi; idx++ {
			t := idx / nV
			h := idx - t*nV
			rmsNormGatedInPlace(
				core[t*valDim+h*vHd:t*valDim+(h+1)*vHd],
				normW,
				zAll[t*valDim+h*vHd:t*valDim+(h+1)*vHd],
				eps,
			)
		}
	})
	s.phaseEnd("qwen35_linear_gated_norm", t)
	t = s.phaseStart()
	outName := p("linear_attn.out_proj.weight")
	O := proj(outName, core, qz(core, P, valDim, outName))
	s.phaseEnd("qwen35_linear_out_proj", t)
	return O
}

func (s *Session) prefillQwen35FullAttnLayerQ4K(l int, Xn []float32, P, base int, proj hybridQ4KProj, pgroup hybridQ4KGroup, qz hybridQ4KQuantize) []float32 {
	return s.prefillQwen35FullAttnLayerQ4KOwnedQF(l, Xn, P, base, proj, pgroup, qz, false)
}

// See prefillQwen35HybridQ4KLayerOwnedQF for the only production loan authority.
func (s *Session) prefillQwen35FullAttnLayerQ4KOwnedQF(l int, Xn []float32, P, base int, proj hybridQ4KProj, pgroup hybridQ4KGroup, qz hybridQ4KQuantize, ownsQF bool) []float32 {
	return s.prefillQwen35FullAttnLayerQ4KWithRopeRows(l, Xn, P, base, proj, pgroup, qz, ownsQF, nil)
}

func (s *Session) prefillQwen35FullAttnLayerQ4KWithRopeRows(l int, Xn []float32, P, base int, proj hybridQ4KProj, pgroup hybridQ4KGroup, qz hybridQ4KQuantize, ownsQF bool, ropeRows *qwen35PrefillRopeRows) []float32 {
	dispatchWorkers := currentWorkerCount()
	m, cfg := s.M, s.M.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	nH, nKV := cfg.NumHeads, cfg.NumKVHeads
	qWidth := nH * hd
	w := nKV * hd
	grp := cfg.GroupSize()
	scale := cfg.attnScale()
	attnCap := float32(cfg.AttnSoftcap)
	p := func(str string) string { return layerName(l, str) }
	qkvNames := []string{p("self_attn.q_proj.weight"), p("self_attn.k_proj.weight"), p("self_attn.v_proj.weight")}
	Xnq := qz(Xn, P, H, qkvNames...)
	t := s.phaseStart()
	// q/k/v all read the same post-norm panel Xn → one command buffer for the group.
	qkv := pgroup(qkvNames, Xn, Xnq)
	qf, Kp, V := qkv[0], qkv[1], qkv[2]
	s.phaseEnd("qwen35_full_qkv_proj", t)
	Q := make([]float32, P*qWidth)
	gate := make([]float32, P*qWidth)
	t = s.phaseStart()
	parFor(P, dispatchWorkers, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			src := qf[t*2*qWidth : (t+1)*2*qWidth]
			for h := 0; h < nH; h++ {
				copy(Q[t*qWidth+h*hd:t*qWidth+(h+1)*hd], src[h*2*hd:h*2*hd+hd])
				copy(gate[t*qWidth+h*hd:t*qWidth+(h+1)*hd], src[h*2*hd+hd:h*2*hd+2*hd])
			}
		}
	})
	s.phaseEnd("qwen35_full_split_gate", t)
	t = s.phaseStart()
	parFor(P, dispatchWorkers, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			m.applyProjBias(l, Q[t*qWidth:(t+1)*qWidth], Kp[t*w:(t+1)*w], V[t*w:(t+1)*w])
			m.applyLayerQKNorm(l, Q[t*qWidth:(t+1)*qWidth], Kp[t*w:(t+1)*w])
		}
	})
	s.Cache.Kraw[l] = append(s.Cache.Kraw[l], Kp...)
	reuseRope := ropeRows.prepare(cfg, l, base, P)
	parFor(P, dispatchWorkers, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			var cos, sin []float32
			if reuseRope {
				cos, sin = ropeRows.row(t)
			} else {
				cos, sin = ropeRowForLayer(cfg, l, base+t)
			}
			ropeRowQKInto(Q[t*qWidth:(t+1)*qWidth], Kp[t*w:(t+1)*w], cos, sin, hd, nH, nKV)
		}
	})
	s.Cache.K[l] = append(s.Cache.K[l], Kp...)
	s.Cache.V[l] = append(s.Cache.V[l], V...)
	s.phaseEnd("qwen35_full_qk_norm_rope", t)

	attnOut := make([]float32, P*qWidth)
	t = s.phaseStart()
	W := cfg.windowForLayer(l)
	tiled := qwen35PrefillTiledAttentionQualification && ownsQF && !s.Metal && !s.MetalQ4K && s.Backend == nil && m.prism == nil &&
		!cfg.Alibi && !m.hasWeight(p("self_attn.sinks")) &&
		qwen35PrefillTiledAttentionInto(attnOut, Q, s.Cache.K[l], s.Cache.V[l], qf, P, base, nH, hd, w, grp, W, scale, attnCap, s.M.attnObs)
	if !tiled && (!ownsQF || s.MetalQ4K || s.Backend != nil || !attnPrefillGQA3FDotInto(attnOut, Q, s.Cache.K[l], s.Cache.V[l], qf, P, base, nH, hd, w, grp, W, scale, attnCap, s.M.attnObs)) {
		s.attnPrefillDispatch(s.MetalQ4K, attnOut, Q, s.Cache.K[l], s.Cache.V[l], P, base, nH, hd, w, grp, W, l, scale, attnCap, fdot, s.M.attnObs)
	}
	s.phaseEnd("qwen35_full_attn", t)
	t = s.phaseStart()
	qwen35PrefillGateDisjoint(attnOut, gate, P, qWidth)
	s.phaseEnd("qwen35_full_gate", t)
	t = s.phaseStart()
	outName := p("self_attn.o_proj.weight")
	O := proj(outName, attnOut, qz(attnOut, P, qWidth, outName))
	s.phaseEnd("qwen35_full_o_proj", t)
	for t := 0; t < P; t++ {
		m.addBiasIfPresent(O[t*H:(t+1)*H], p("self_attn.o_proj.bias"))
	}
	return O
}
