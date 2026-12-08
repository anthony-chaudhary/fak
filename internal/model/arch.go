package model

import (
	"errors"
	"fmt"
	"math"

	"github.com/anthony-chaudhary/fak/internal/model/activation"
	"github.com/anthony-chaudhary/fak/internal/model/ffn"
)

func applyRopeScaling(cfg Config, inv []float64) {
	switch cfg.RopeScaling {
	case "", "none":
		return
	case "linear":
		factor := cfg.RopeFactor
		if factor == 0 {
			factor = cfg.effectiveRopeParameters().Factor
		}
		if factor <= 0 || math.IsNaN(factor) || math.IsInf(factor, 0) {
			return
		}
		for j := range inv {
			inv[j] /= factor
		}
	case "llama3":
		factor := cfg.RopeFactor
		lowFreqFactor := cfg.RopeLowFreqFactor
		highFreqFactor := cfg.RopeHighFreqFactor
		origCtx := float64(cfg.RopeOrigContext)
		if factor == 0 || lowFreqFactor == 0 || highFreqFactor == 0 || origCtx == 0 {
			// Misconfigured llama3 scaling: leave inv_freq bare rather than divide by zero.
			return
		}
		lowFreqWavelen := origCtx / lowFreqFactor
		highFreqWavelen := origCtx / highFreqFactor
		for j := range inv {
			wavelen := 2 * math.Pi / inv[j]
			switch {
			case wavelen > lowFreqWavelen:
				// long-wavelength (low-freq) band: fully scaled down by factor.
				inv[j] = inv[j] / factor
			case wavelen < highFreqWavelen:
				// short-wavelength (high-freq) band: untouched.
			default:
				// smooth interpolation band between the two.
				smooth := (origCtx/wavelen - lowFreqFactor) / (highFreqFactor - lowFreqFactor)
				inv[j] = (1-smooth)*(inv[j]/factor) + smooth*inv[j]
			}
		}
	case "yarn":
		rp := cfg.yarnInvFrequencyParameters()
		factor, origCtx, base := rp.Factor, rp.OriginalMaxPositionEmbeddings, rp.RopeTheta
		if factor == 0 || origCtx == 0 || base == 0 {
			return
		}
		dim := cfg.rotaryDim()
		betaFast := rp.BetaFast
		if betaFast == 0 {
			betaFast = 32
		}
		betaSlow := rp.BetaSlow
		if betaSlow == 0 {
			betaSlow = 1
		}
		truncate := true
		if rp.Truncate != nil {
			truncate = *rp.Truncate
		}
		low, high := yarnCorrectionRange(betaFast, betaSlow, dim, base, float64(origCtx), truncate)
		for j := range inv {
			ramp := yarnLinearRamp(float64(j), low, high)
			inv[j] = inv[j]*(1-ramp) + (inv[j]/factor)*ramp
		}
	default:
	}
}

func (c Config) defaultRopeParameters() (RopeScaling, bool) {
	rp, ok := c.RopeParameters["default"]
	return rp, ok
}

func (c Config) effectiveRopeParameters() RopeScaling {
	if rp, ok := c.defaultRopeParameters(); ok {
		return rp
	}
	if c.LongRope != nil && c.LongRope.kind() == "yarn" {
		return *c.LongRope
	}
	return RopeScaling{}
}

func (c Config) yarnInvFrequencyParameters() RopeScaling {
	params := c.effectiveRopeParameters()
	if params.Factor == 0 {
		params.Factor = c.RopeFactor
	}
	if params.OriginalMaxPositionEmbeddings == 0 {
		params.OriginalMaxPositionEmbeddings = c.RopeOrigContext
	}
	if params.RopeTheta == 0 {
		params.RopeTheta = c.RopeTheta
	}
	return params
}

func (c Config) ropeInvCacheParams() (rp RopeScaling, factor float64, origCtx int, correctionThetaBits uint64) {
	factor = c.RopeFactor
	origCtx = c.RopeOrigContext
	switch c.RopeScaling {
	case "yarn":
		rp = c.yarnInvFrequencyParameters()
		factor = rp.Factor
		origCtx = rp.OriginalMaxPositionEmbeddings
		correctionThetaBits = math.Float64bits(rp.RopeTheta)
	case "linear":
		if factor == 0 {
			factor = c.effectiveRopeParameters().Factor
		}
	}
	return rp, factor, origCtx, correctionThetaBits
}

func yarnCorrectionRange(lowRot, highRot float64, dim int, base, maxPos float64, truncate bool) (float64, float64) {
	correctionDim := func(rot float64) float64 {
		return (float64(dim) * math.Log(maxPos/(rot*2*math.Pi))) / (2 * math.Log(base))
	}
	low := correctionDim(lowRot)
	high := correctionDim(highRot)
	if truncate {
		low = math.Floor(low)
		high = math.Ceil(high)
	}
	if low < 0 {
		low = 0
	}
	hiMax := float64(dim - 1)
	if high > hiMax {
		high = hiMax
	}
	return low, high
}

func yarnLinearRamp(idx, low, high float64) float64 {
	if low == high {
		high += 0.001
	}
	v := (idx - low) / (high - low)
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func (c Config) ropeAttentionFactor() float64 {
	if c.RopeScaling != "yarn" {
		return 1
	}
	rp := c.effectiveRopeParameters()
	if rp.AttentionFactor != 0 {
		return rp.AttentionFactor
	}
	factor := rp.Factor
	if factor == 0 {
		factor = c.RopeFactor
	}
	mscale := rp.MScale
	mscaleAllDim := rp.MScaleAllDim
	getMScale := func(scale, m float64) float64 {
		if scale <= 1 {
			return 1
		}
		if m == 0 {
			m = 1
		}
		return 0.1*m*math.Log(scale) + 1
	}
	if mscale != 0 && mscaleAllDim != 0 {
		return getMScale(factor, mscale) / getMScale(factor, mscaleAllDim)
	}
	return getMScale(factor, 1)
}

func (m *Model) addBiasIfPresent(y []float32, name string) {
	if m.has(name) {
		addBias(y, m.tensor(name))
	}
}

func (m *Model) fuseGatedMLPPanels(lp func(string) string, G, U []float32, N, I int, cfg Config) {
	if len(G) == 0 {
		return
	}
	for row := 0; row < N; row++ {
		m.addBiasIfPresent(G[row*I:(row+1)*I], lp("mlp.gate_proj.bias"))
		m.addBiasIfPresent(U[row*I:(row+1)*I], lp("mlp.up_proj.bias"))
	}
	activate := func(v float32) float32 { return act(v, cfg) }
	if err := ffn.ApplyInPlace(G, U, activate); err != nil {
		panic(err)
	}
}

func (m *Model) batchedGatedMLP(lp func(string) string, Xn2 []float32, N, H, I int, cfg Config) []float32 {
	G := matMulBatch(m.tensor(lp("mlp.gate_proj.weight")), Xn2, I, H, N)
	U := matMulBatch(m.tensor(lp("mlp.up_proj.weight")), Xn2, I, H, N)
	m.fuseGatedMLPPanels(lp, G, U, N, I, cfg)
	Down := matMulBatch(m.tensor(lp("mlp.down_proj.weight")), G, H, I, N)
	for row := 0; row < N; row++ {
		m.addBiasIfPresent(Down[row*H:(row+1)*H], lp("mlp.down_proj.bias"))
	}
	return Down
}

func (m *Model) applyProjBias(l int, q, k, v []float32) {
	cfg := m.Cfg
	p := func(s string) string { return layerName(l, s) }
	if cfg.AttentionBias {
		addBias(q, m.tensor(p("self_attn.q_proj.bias")))
		addBias(k, m.tensor(p("self_attn.k_proj.bias")))
		addBias(v, m.tensor(p("self_attn.v_proj.bias")))
		return
	}
	m.addBiasIfPresent(q, p("self_attn.q_proj.bias"))
	m.addBiasIfPresent(k, p("self_attn.k_proj.bias"))
	m.addBiasIfPresent(v, p("self_attn.v_proj.bias"))
}

func (m *Model) applyLayerQKNorm(l int, q, k []float32) {
	m.tpApplyQKNormBand(l, q, k, m.Cfg.NumHeads, m.Cfg.NumKVHeads)
}

func applyQKNorm(hv, w []float32, nHeads, hd int, eps float32) {
	applyQKNormCfg(hv, w, nHeads, hd, eps, Config{})
}

func applyQKNormCfg(hv, w []float32, nHeads, hd int, eps float32, cfg Config) {
	if cfg.QKNormPerHeadWeight && hd > 0 && len(w) == nHeads*hd && len(hv) == nHeads*hd {
		for h := 0; h < nHeads; h++ {
			applyNormInPlaceCfg(hv[h*hd:(h+1)*hd], w[h*hd:(h+1)*hd], eps, cfg)
		}
		return
	}
	if len(w) == len(hv) {
		applyRMSNormInPlaceCfg(hv, w, eps, cfg)
		return
	}
	if len(w) != hd {
		panic("model: qk-norm weight length does not match head_dim or projection width")
	}
	for h := 0; h < nHeads; h++ {
		head := hv[h*hd : (h+1)*hd]
		applyRMSNormInPlaceCfg(head, w, eps, cfg)
	}
}

func applyNormInPlaceCfg(x, w []float32, eps float32, cfg Config) {
	if !cfg.LayerNorm {
		applyRMSNormInPlaceCfg(x, w, eps, cfg)
		return
	}
	var mean float32
	for _, v := range x {
		mean += v
	}
	mean /= float32(len(x))
	var ss float32
	for _, v := range x {
		d := v - mean
		ss += d * d
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	for i, v := range x {
		gain := w[i]
		if cfg.NormGain1p {
			gain = 1 + gain
		}
		x[i] = (v - mean) * inv * gain
	}
}

func applyRMSNormInPlace(x, w []float32, eps float32) {
	applyRMSNormInPlaceCfg(x, w, eps, Config{})
}

func applyRMSNormInPlaceCfg(x, w []float32, eps float32, cfg Config) {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	for i := range x {
		gain := w[i]
		if cfg.NormGain1p {
			gain = 1 + gain
		}
		x[i] = x[i] * inv * gain
	}
}

func (c Config) qkNormEps() float32 {
	if c.QKNormEps != 0 {
		return float32(c.QKNormEps)
	}
	return float32(c.RMSNormEps)
}

func (c Config) attnScale() float32 {
	denom := c.HeadDim
	if c.QueryPreAttnScalar != 0 {
		denom = c.QueryPreAttnScalar
	}
	return float32((1.0 / math.Sqrt(float64(denom))) * longropeAttnScaleMul(c))
}

func (c Config) alibiScoreBias(head, key, keyLen int) float32 {
	if !c.Alibi {
		return 0
	}
	max := c.AlibiBiasMax
	if max == 0 {
		max = 8
	}
	pow2 := 1
	for pow2 < c.NumHeads {
		pow2 <<= 1
	}
	idx := head
	if pow2 != c.NumHeads {
		ordered := make([]int, 0, pow2)
		for i := 1; i < pow2; i += 2 {
			ordered = append(ordered, i)
		}
		for i := 0; i < pow2; i += 2 {
			ordered = append(ordered, i)
		}
		idx = ordered[head]
	}
	base := float64(idx+1) * (max / float64(pow2))
	slope := 1.0 / math.Pow(2, base)
	return float32(slope * float64(key-keyLen+1))
}

func (m *Model) softmaxAttentionScores(layer, head int, scores []float32) {
	name := layerName(layer, "self_attn.sinks")
	if !m.has(name) {
		softmaxInPlace(scores)
		return
	}
	sink := m.tensor(name)
	if head < 0 || head >= len(sink) {
		softmaxInPlace(scores)
		return
	}
	softmaxDropSinkInPlace(scores, sink[head])
}

func softmaxDropSinkInPlace(scores []float32, sink float32) {
	mx := sink
	for _, v := range scores {
		if v > mx {
			mx = v
		}
	}
	sum := float32(math.Exp(float64(sink - mx)))
	for i, v := range scores {
		e := float32(math.Exp(float64(v - mx)))
		scores[i] = e
		sum += e
	}
	for i := range scores {
		scores[i] /= sum
	}
}

func softcap(z, cap float32) float32 {
	if cap <= 0 {
		return z
	}
	return cap * float32(math.Tanh(float64(z/cap)))
}

// softcapInPlace applies softcap to every element of s (no-op when cap<=0).
func softcapInPlace(s []float32, cap float32) {
	if cap <= 0 {
		return
	}
	for i := range s {
		s[i] = softcap(s[i], cap)
	}
}

func (c Config) embedScale() float32 {
	if c.EmbedScale == 0 || c.EmbedScale == 1 {
		return 1
	}
	return float32(c.EmbedScale)
}

// scaleEmbedInPlace multiplies an embedding row by the configured embed-scale (no-op at 1).
func scaleEmbedInPlace(x []float32, cfg Config) {
	s := cfg.embedScale()
	if s == 1 {
		return
	}
	for i := range x {
		x[i] *= s
	}
}

func (m *Model) embedRowsInto(X []float32, ids []int, H int, cfg Config) {
	if m.Q2KEmbedding != nil {
		scale := cfg.embedScale()
		for row, id := range ids {
			if err := m.Q2KEmbedding.GatherRow(id, X[row*H:(row+1)*H], scale); err != nil {
				panic(err)
			}
		}
		return
	}
	embed := m.embedRows()
	for row, id := range ids {
		copy(X[row*H:(row+1)*H], embed[id*H:(id+1)*H])
		m.prismInverseEmbeddingRow("model.embed_tokens.weight", X[row*H:(row+1)*H])
		scaleEmbedInPlace(X[row*H:(row+1)*H], cfg)
	}
}

func (m *Model) embedRectRowsInto(X []float32, prompts [][]int, P, H int, cfg Config) {
	for b, p := range prompts {
		m.embedRowsInto(X[b*P*H:], p, H, cfg)
	}
}

func logitScaleInPlace(logits []float32, cfg Config) {
	s := float32(1)
	if cfg.LogitScale != 0 && cfg.LogitScale != 1 {
		s = float32(cfg.LogitScale)
	}
	if s != 1 {
		for i := range logits {
			logits[i] *= s
		}
	}
	softcapInPlace(logits, float32(cfg.LogitSoftcap))
	if len(cfg.SuppressTokens) > 0 {
		negInf := float32(math.Inf(-1))
		for _, id := range cfg.SuppressTokens {
			if id >= 0 && id < len(logits) {
				logits[id] = negInf
			}
		}
	}
}

func act(z float32, cfg Config) float32 {
	if cfg.ActGeluTanh {
		return geluTanh(z)
	}
	if cfg.ActGeluErf {
		return geluErf(z)
	}
	return silu(z)
}

// geluTanh is the tanh-approximation GELU; the formula lives in internal/model/activation.
func geluTanh(x float32) float32 { return activation.GeluTanh(x) }

// geluErf is exact GELU; the formula lives in internal/model/activation.
func geluErf(x float32) float32 { return activation.GeluErf(x) }

func rmsnormCfg(x, w []float32, eps float32, cfg Config) []float32 {
	return normCfg(x, w, nil, eps, cfg)
}

func normCfg(x, w, bias []float32, eps float32, cfg Config) []float32 {
	if cfg.LayerNorm {
		return layernorm(x, w, bias, eps)
	}
	if !cfg.NormGain1p {
		return rmsnorm(x, w, eps)
	}
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * inv * (1 + w[i])
	}
	return out
}

func layernorm(x, w, bias []float32, eps float32) []float32 {
	var mean float32
	for _, v := range x {
		mean += v
	}
	mean /= float32(len(x))
	var ss float32
	for _, v := range x {
		d := v - mean
		ss += d * d
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = (v - mean) * inv * w[i]
		if bias != nil {
			out[i] += bias[i]
		}
	}
	return out
}

type BlockTopology int

const (
	PreNorm BlockTopology = iota
	PostNorm
	SandwichNorm
	ParallelResidual
)

func (t BlockTopology) String() string {
	switch t {
	case PreNorm:
		return "PreNorm"
	case PostNorm:
		return "PostNorm"
	case SandwichNorm:
		return "SandwichNorm"
	case ParallelResidual:
		return "ParallelResidual"
	default:
		return "BlockTopology(" + itoa(int(t)) + ")"
	}
}

func (t BlockTopology) IsParallel() bool { return t == ParallelResidual }

type sublayer func(normedIn []float32) []float32

type normWeights struct {
	pre        []float32
	preBias    []float32
	post       []float32
	postBias   []float32
	residScale []float32
}

func composeBlockAtLayer(layer int, t BlockTopology, x []float32, attnNorm, mlpNorm normWeights, eps float32, cfg Config, attn, mlp sublayer) {
	if t == ParallelResidual {
		xnAttn := normCfg(x, attnNorm.pre, attnNorm.preBias, eps, cfg)
		xnMLP := normCfg(x, mlpNorm.pre, mlpNorm.preBias, eps, cfg)
		o := attn(xnAttn)
		d := mlp(xnMLP)
		for i := range x {
			x[i] += o[i] + d[i]
		}
		invokeResidualHook(cfg, layer, x)
		return
	}

	// Sequential: attention updates x, then the MLP reads the updated x.
	composeSublayer(t, x, attnNorm, eps, cfg, attn)
	composeSublayer(t, x, mlpNorm, eps, cfg, mlp)
	invokeResidualHook(cfg, layer, x)
}

func composeSublayer(t BlockTopology, x []float32, n normWeights, eps float32, cfg Config, body sublayer) {
	switch t {
	case PostNorm:
		out := body(x)                                     // sub-layer reads the RAW residual stream
		nout := normCfg(out, n.post, n.postBias, eps, cfg) // ...then its output is normalized
		for i := range x {
			x[i] += nout[i]
		}
	case SandwichNorm:
		xn := normCfg(x, n.pre, n.preBias, eps, cfg) // pre-norm
		out := body(xn)
		nout := normCfg(out, n.post, n.postBias, eps, cfg) // post-norm (around the body)
		addResidual(x, nout, n.residScale)
	default: // PreNorm — the verbatim Llama path
		xn := normCfg(x, n.pre, n.preBias, eps, cfg)
		out := body(xn)
		for i := range x {
			x[i] += out[i]
		}
	}
}

type CacheClassKind uint8

const (
	CacheClassTokenKV CacheClassKind = iota
	CacheClassCompressedLatent
	CacheClassIndexerKV
	CacheClassRecurrentState
)

// String renders the kind for witnesses and operator readouts.
func (k CacheClassKind) String() string {
	switch k {
	case CacheClassTokenKV:
		return "token-kv"
	case CacheClassCompressedLatent:
		return "compressed-latent"
	case CacheClassIndexerKV:
		return "indexer-kv"
	case CacheClassRecurrentState:
		return "recurrent-state"
	default:
		return fmt.Sprintf("cache-class-kind(%d)", int(k))
	}
}

type CacheClassSpec struct {
	// Name is the stable class identity a forward request names (e.g. "kv", "indexer_kv").
	Name string
	// Kind classifies the state the class holds.
	Kind   CacheClassKind
	DType  string
	Window int
	Ratios []int
	// Layers lists the decoder layers this class applies to; empty = every layer.
	Layers []int
}

var ErrUnregisteredCacheClass = errors.New("model: forward-requested cache class is not registered in the arch manifest")

var ErrDuplicateCacheClass = errors.New("model: cache class is already registered")

type CacheClassManifest struct {
	specs map[string]CacheClassSpec
	order []string // registration order, preserved for deterministic readouts
}

func NewCacheClassManifest(specs ...CacheClassSpec) (*CacheClassManifest, error) {
	m := &CacheClassManifest{specs: make(map[string]CacheClassSpec, len(specs))}
	for _, s := range specs {
		if err := m.Register(s); err != nil {
			return nil, err
		}
	}
	return m, nil
}

func (m *CacheClassManifest) Register(spec CacheClassSpec) error {
	if err := validateCacheClass(spec); err != nil {
		return err
	}
	if _, exists := m.specs[spec.Name]; exists {
		return fmt.Errorf("%w: %q", ErrDuplicateCacheClass, spec.Name)
	}
	m.specs[spec.Name] = spec
	m.order = append(m.order, spec.Name)
	return nil
}

// Has reports whether name is a registered class.
func (m *CacheClassManifest) Has(name string) bool {
	_, ok := m.specs[name]
	return ok
}

// Spec returns the registered spec for name.
func (m *CacheClassManifest) Spec(name string) (CacheClassSpec, bool) {
	s, ok := m.specs[name]
	return s, ok
}

// Names returns the registered class names in registration order.
func (m *CacheClassManifest) Names() []string {
	out := make([]string, len(m.order))
	copy(out, m.order)
	return out
}

func (m *CacheClassManifest) LayersFor(name string, numLayers int) ([]int, error) {
	s, ok := m.specs[name]
	if !ok {
		return nil, fmt.Errorf("%w: %q", ErrUnregisteredCacheClass, name)
	}
	if numLayers <= 0 {
		return nil, fmt.Errorf("model: cache class %q needs a positive layer count, got %d", name, numLayers)
	}
	if len(s.Layers) == 0 {
		all := make([]int, numLayers)
		for i := range all {
			all[i] = i
		}
		return all, nil
	}
	for _, l := range s.Layers {
		if l < 0 || l >= numLayers {
			return nil, fmt.Errorf("model: cache class %q declares layer %d outside the 0..%d range", name, l, numLayers-1)
		}
	}
	out := make([]int, len(s.Layers))
	copy(out, s.Layers)
	return out, nil
}

func (m *CacheClassManifest) CheckForwardRequests(requested []string) error {
	for _, name := range requested {
		if !m.Has(name) {
			return fmt.Errorf("%w: %q", ErrUnregisteredCacheClass, name)
		}
	}
	return nil
}

func validateCacheClass(s CacheClassSpec) error {
	if s.Name == "" {
		return errors.New("model: cache class spec needs a non-empty name")
	}
	if s.Kind > CacheClassRecurrentState {
		return fmt.Errorf("model: cache class %q has unknown kind %s", s.Name, s.Kind.String())
	}
	if s.Window < 0 {
		return fmt.Errorf("model: cache class %q has negative window %d", s.Name, s.Window)
	}
	for _, r := range s.Ratios {
		if r <= 0 {
			return fmt.Errorf("model: cache class %q has non-positive compression ratio %d", s.Name, r)
		}
	}
	for _, l := range s.Layers {
		if l < 0 {
			return fmt.Errorf("model: cache class %q has negative layer index %d", s.Name, l)
		}
	}
	return nil
}

func DeepSeekV41FlashCacheClasses(numLayers int) (*CacheClassManifest, error) {
	if numLayers <= 0 {
		return nil, errors.New("model: DeepSeek-V4.1-Flash cache manifest needs a positive layer count")
	}
	compressedLayers := []int{2, 8, 14, 20}
	for _, l := range compressedLayers {
		if l >= numLayers {
			return nil, fmt.Errorf("model: DeepSeek-V4.1-Flash compressed latents declare layer %d but the checkpoint has %d layers", l, numLayers)
		}
	}
	manifest, err := NewCacheClassManifest(
		CacheClassSpec{Name: "kv", Kind: CacheClassTokenKV, Window: 128},
		CacheClassSpec{Name: "compressed_latent", Kind: CacheClassCompressedLatent, DType: "fp4", Ratios: []int{1, 2}, Layers: compressedLayers},
		CacheClassSpec{Name: "indexer_kv", Kind: CacheClassIndexerKV, DType: "mxfp4"},
		CacheClassSpec{Name: "compressor_state", Kind: CacheClassRecurrentState},
	)
	if err != nil {
		return nil, err
	}
	return manifest, nil
}
