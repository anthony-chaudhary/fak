package model

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sync"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func windowLo(pos []int, nPos, qpos, W int) int {
	if W < 0 {
		return 0
	}
	lower := qpos - W + 1
	if lower <= 0 {
		return 0
	}
	lo := 0
	for lo < nPos && pos[lo] < lower {
		lo++
	}
	return lo
}

func windowLoContig(nPos, qpos, W int) int {
	if W < 0 {
		return 0
	}
	lo := qpos - W + 1
	if lo <= 0 {
		return 0
	}
	if lo > nPos {
		lo = nPos
	}
	return lo
}

func windowLoStep(priorPos []int, nPos, qpos, W int) int {
	if W < 0 {
		return 0
	}
	lower := qpos - W + 1
	if lower <= 0 {
		return 0
	}
	lo := 0
	for lo < len(priorPos) && lo < nPos && priorPos[lo] < lower {
		lo++
	}
	return lo
}

const layerNameCacheLayers = 256

var layerPrefixes = func() (p [layerNameCacheLayers]string) {
	for l := range p {
		p[l] = "model.layers." + itoa(l) + "."
	}
	return p
}()

func layerPrefix(layer int) string {
	if layer >= 0 && layer < layerNameCacheLayers {
		return layerPrefixes[layer]
	}
	return "model.layers." + itoa(layer) + "."
}

type layerNameKey struct {
	layer  int
	suffix string
}

const layerNameCacheMax = 1 << 16

var layerNames struct {
	mu sync.RWMutex
	m  map[layerNameKey]string
}

type tensorLookupKind uint8

const (
	tensorLookupLayerName tensorLookupKind = iota
	tensorLookupManifest
	tensorLookupPresence
)

var tensorLookupProbe func(tensorLookupKind)

func layerName(layer int, suffix string) string {
	if tensorLookupProbe != nil {
		tensorLookupProbe(tensorLookupLayerName)
	}
	k := layerNameKey{layer, suffix}
	layerNames.mu.RLock()
	name, ok := layerNames.m[k]
	layerNames.mu.RUnlock()
	if ok {
		return name
	}
	name = layerPrefix(layer) + suffix
	layerNames.mu.Lock()
	if layerNames.m == nil {
		layerNames.m = make(map[layerNameKey]string)
	}
	if len(layerNames.m) < layerNameCacheMax {
		layerNames.m[layerNameKey{layer, name[len(name)-len(suffix):]}] = name
	}
	layerNames.mu.Unlock()
	return name
}

func (m *Model) attentionNorms(layer int) normWeights {
	preName := layerName(layer, "input_layernorm.weight")
	var pre, preBias []float32
	if m.has(preName) {
		pre = m.tensor(preName)
		preBias = m.tensorOptional(layerName(layer, "input_layernorm.bias"))
	}
	post := pre
	postBias := preBias
	if name := layerName(layer, "post_attention_layernorm.weight"); m.has(name) {
		post = m.tensor(name)
		postBias = m.tensorOptional(layerName(layer, "post_attention_layernorm.bias"))
	}
	if pre == nil {
		pre = post
		preBias = postBias
	}
	if pre == nil {
		pre = m.tensor(preName)
	}
	return normWeights{pre: pre, preBias: preBias, post: post, postBias: postBias, residScale: m.ergoResidScale(layer, ergoAttnResidScale)}
}

func (m *Model) mlpNorms(layer int) normWeights {
	preName := layerName(layer, "post_attention_layernorm.weight")
	preBiasName := layerName(layer, "post_attention_layernorm.bias")
	if name := layerName(layer, "pre_feedforward_layernorm.weight"); m.has(name) {
		preName = name
		preBiasName = layerName(layer, "pre_feedforward_layernorm.bias")
	}
	pre := m.tensor(preName)
	preBias := m.tensorOptional(preBiasName)
	post := pre
	postBias := preBias
	if name := layerName(layer, "post_feedforward_layernorm.weight"); m.has(name) {
		post = m.tensor(name)
		postBias = m.tensorOptional(layerName(layer, "post_feedforward_layernorm.bias"))
	}
	return normWeights{pre: pre, preBias: preBias, post: post, postBias: postBias, residScale: m.ergoResidScale(layer, ergoFFNResidScale)}
}

func (m *Model) parallelMLPNorms(layer int, shared normWeights) normWeights {
	if m.has(layerName(layer, "post_attention_layernorm.weight")) {
		return m.mlpNorms(layer)
	}
	return shared
}

type tensorMeta struct {
	Dtype  string `json:"dtype"`
	Shape  []int  `json:"shape"`
	Offset int    `json:"offset"`
	Nbytes int    `json:"nbytes"`
}

type NamedTensorF32 struct {
	Name  string
	Shape []int
	Data  []float32
}

type Model struct {
	// Immutable loader receipt; absent for unauthenticated acquisition.
	authenticatedArtifact *AuthenticatedArtifactIdentity
	Cfg                   Config
	fp4                   *v41FP4Holder
	manifest              map[string]tensorMeta
	raw                   []byte // all tensors, f32 LE, at the manifest offsets

	v41Hybrid *v41HybridServeState

	q8w       map[string]*q8Tensor
	q8layers  []q8Layer
	q8head    *q8Tensor
	quantized bool

	q4w    map[string]*q4Tensor
	q4head *q4Tensor // pinned at QuantizeQ4 time; headName() can shift once q8w is freed

	q4kw            map[string]*q4kTensor
	q4khead         *q4kTensor // pinned when lm_head is held raw in q4kw; headName() can't see q4kw
	q4kResidency    *q4kResidencyState
	fileWeightBytes int64

	numaInterleaveLabel string

	// numa owns the NUMA weight replication and barrier-free schedule state.
	numa *numaModelState

	kqw map[string]*kQuantTensor

	halLMHeadRoute string

	denseResidentBoundBytes int64

	denseResidentLedger *denseResidentLedger

	expertCheckpoint     *ExpertCheckpointTier
	weightCloser         *weightCloserState
	hostExpertPacked     hostExpertPackedConfig
	presolvedExpertSpill *ExpertSpillPlacement

	v41PrefillFaultBandwidth   int64
	v41PrefillFirstTokenWindow float64

	q2w                map[string]*q2Tensor
	prism              *prismHadamardState
	qwen35TiledOutProj map[string]struct{}
	awqw               map[string]*awqTensor

	awqg map[string]*awqGroupTensor

	gptqw  map[string]*gptqTensor
	nvfp4w map[string]*nvfp4Weight

	MLA *MLAConfig

	Vision *VisionTower
	// sourceDir anchors V4 lazy expert/index range reads to the admitted snapshot.
	sourceDir string

	v4ExpertOwners map[compute.Backend]*v4ExpertOwner

	sharedExpertRings map[compute.Backend]*SharedExpertRing

	Q2KEmbedding *Q2KEmbedding

	attnObs AttnObserver

	expertRouteObs      ExpertRouteObserver
	expertRouteEventObs ExpertRouteEventObserver

	routeObs RouteObserver
	routePos int

	metalObs *metalLiveState

	lora *LoRASet

	wds *WeightDeltaSource

	epRanks int

	epColl Collective

	epRank    int
	epRankSet bool

	epCoord *EPDecodeCoordinator

	v41Roles map[int]V41AttentionRole

	v41ExpertsAdmitted unsafe.Pointer

	v41NameTab  unsafe.Pointer
	v41NamesOff bool
}

func newModel(cfg Config, man map[string]tensorMeta, raw []byte) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	if cfg.IsDeepSeekV4() {
		if err := AdmitDeepSeekV4Config(cfg); err != nil {
			return nil, err
		}
	}
	if err := materializeQwen35Tensors(cfg, man); err != nil {
		return nil, err
	}
	if err := validateQwen35MTPLoadArtifact(cfg, man, raw); err != nil {
		return nil, err
	}
	var vision *VisionTower
	if RetainVision {
		vt, err := extractQwen35VisionTower(man, raw)
		if err != nil {
			return nil, err
		}
		vision = vt
	}
	if err := materializeTensorAliases(cfg, man); err != nil {
		return nil, err
	}
	if err := materializeGPTNeoXTensors(cfg, man, &raw); err != nil {
		return nil, err
	}
	if err := materializeFalconTensors(cfg, man, &raw); err != nil {
		return nil, err
	}
	if err := materializeMPTTensors(cfg, man); err != nil {
		return nil, err
	}
	if err := materializeMixtralBlockSparseTensors(cfg, man); err != nil {
		return nil, err
	}
	if cfg.GLM5Next {
		if err := validateGLM5NextManifestFor(cfg, man); err != nil {
			return nil, fmt.Errorf("model: glm5_next admission refused: %w", err)
		}
		if err := validateGLM5NextEngineManifest(cfg, man); err != nil {
			return nil, err
		}
	} else if err := refuseUnsupportedHybridArch(cfg, man); err != nil {
		return nil, err
	}
	if err := refuseUnsupportedFalconVariant(cfg, man); err != nil {
		return nil, err
	}
	if err := splitFusedProjections(cfg, man); err != nil {
		return nil, err
	}
	if err := materializeGPTOSSTensors(cfg, man, &raw); err != nil {
		return nil, err
	}
	if err := splitBatchedMoEExperts(cfg, man); err != nil {
		return nil, err
	}
	if err := materializeMiniMaxSharedExperts(cfg, man); err != nil {
		return nil, err
	}
	if err := materializeNanbeigeSharedWeights(cfg, man); err != nil {
		return nil, err
	}
	m := &Model{Cfg: cfg, manifest: man, raw: raw, Vision: vision}
	recordHostWeightResidency(m)
	return m, nil
}

func Load(dir string) (*Model, error) {
	var cfg Config
	if err := readJSON(filepath.Join(dir, "config.json"), &cfg); err != nil {
		return nil, fmt.Errorf("config: %w", err)
	}
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	var man map[string]tensorMeta
	if err := readJSON(filepath.Join(dir, "manifest.json"), &man); err != nil {
		return nil, fmt.Errorf("manifest: %w", err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "weights.f32"))
	if err != nil {
		return nil, fmt.Errorf("weights: %w", err)
	}
	if err := validateNativeManifest(man, raw); err != nil {
		return nil, err
	}
	return newHFCheckpointModel(cfg, man, raw)
}

func NewFromF32Tensors(cfg Config, tensors []NamedTensorF32) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	man := make(map[string]tensorMeta, len(tensors))
	var raw []byte
	off := 0
	for _, t := range tensors {
		t.Name = v41SourceTensorName(cfg, t.Name)
		if t.Name == "" {
			return nil, fmt.Errorf("model: empty tensor name")
		}
		if _, ok := man[t.Name]; ok {
			return nil, fmt.Errorf("model: duplicate tensor %s", t.Name)
		}
		elems, err := tensorShapeElems(t.Name, t.Shape)
		if err != nil {
			return nil, err
		}
		if elems != len(t.Data) {
			return nil, fmt.Errorf("model: tensor %s has %d values, shape wants %d", t.Name, len(t.Data), elems)
		}
		nbytes := len(t.Data) * 4
		if nbytes/4 != len(t.Data) || off > math.MaxInt-nbytes {
			return nil, fmt.Errorf("model: tensor %s byte size overflows int", t.Name)
		}
		start := len(raw)
		raw = append(raw, make([]byte, nbytes)...)
		for i, v := range t.Data {
			binary.LittleEndian.PutUint32(raw[start+i*4:], math.Float32bits(v))
		}
		shape := append([]int(nil), t.Shape...)
		man[t.Name] = tensorMeta{Dtype: "f32", Shape: shape, Offset: off, Nbytes: nbytes}
		off += nbytes
	}
	return newModel(cfg, man, raw)
}

func tensorShapeElems(name string, shape []int) (int, error) {
	if len(shape) == 0 {
		return 0, fmt.Errorf("model: tensor %s has no dimensions", name)
	}
	n := 1
	for _, d := range shape {
		if d <= 0 {
			return 0, fmt.Errorf("model: tensor %s has invalid dimension %d", name, d)
		}
		if n > math.MaxInt/d {
			return 0, fmt.Errorf("model: tensor %s element count overflows int", name)
		}
		n *= d
	}
	return n, nil
}

func manifestTensor(manifest map[string]tensorMeta, raw []byte, owner, name string) []float32 {
	meta, ok := manifest[name]
	if !ok {
		panic("model: " + owner + "missing tensor " + name)
	}
	if meta.Nbytes == 0 {
		return nil // an empty view may start at EOF, including an empty blob
	}
	n := meta.Nbytes / 4
	return unsafe.Slice((*float32)(unsafe.Pointer(&raw[meta.Offset])), n)
}

// tensor returns a zero-copy []float32 view of a named weight.
func (m *Model) tensor(name string) []float32 {
	if tensorLookupProbe != nil {
		tensorLookupProbe(tensorLookupManifest)
	}
	return manifestTensor(m.manifest, m.raw, "", name)
}

// has reports whether a tensor is present (e.g. q/k/v bias only exist on Qwen2).
func (m *Model) has(name string) bool {
	if tensorLookupProbe != nil {
		tensorLookupProbe(tensorLookupPresence)
	}
	_, ok := m.manifest[name]
	return ok
}

func (m *Model) hasWeight(name string) bool {
	if m.has(name) {
		return true
	}
	if name == "model.embed_tokens.weight" && m.Q2KEmbedding != nil {
		return true
	}
	if m.q8w != nil {
		if _, ok := m.q8w[name]; ok {
			return true
		}
	}
	if m.q4kw != nil {
		if _, ok := m.q4kw[name]; ok {
			return true
		}
	}
	if m.kqw != nil {
		if _, ok := m.kqw[name]; ok {
			return true
		}
	}
	if m.q2w != nil {
		if _, ok := m.q2w[name]; ok {
			return true
		}
	}
	if m.gptqw != nil {
		if _, ok := m.gptqw[name]; ok {
			return true
		}
	}
	if m.nvfp4w != nil {
		if _, ok := m.nvfp4w[name]; ok {
			return true
		}
	}
	return false
}

func (m *Model) tensorOptional(name string) []float32 {
	if m.has(name) {
		return m.tensor(name)
	}
	return nil
}

func (m *Model) finalNorm(x []float32) []float32 {
	return normCfg(x, m.tensor("model.norm.weight"), m.tensorOptional("model.norm.bias"), float32(m.Cfg.RMSNormEps), m.Cfg)
}

func (m *Model) embedRows() []float32 {
	if m.Q2KEmbedding != nil {
		panic(ErrPackedEmbeddingWholeTableRefused)
	}
	return m.tensor("model.embed_tokens.weight")
}

// HasQ2KEmbedding reports whether the model retains a packed Q2_K embedding table.
func (m *Model) HasQ2KEmbedding() bool { return m != nil && m.Q2KEmbedding != nil }

// HasF32 reports whether a named float32 manifest tensor is present.
func (m *Model) HasF32(name string) bool { return m != nil && m.has(name) }

func (m *Model) residentShape(name string) (out, in int, ok bool) {
	if meta, present := m.manifest[name]; present {
		if len(meta.Shape) != 2 {
			return 0, 0, false
		}
		return meta.Shape[0], meta.Shape[1], true
	}
	if qt := m.q8w[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.q4w[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.q4kw[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.kqw[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.q2w[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.gptqw[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if qt := m.nvfp4w[name]; qt != nil {
		return qt.out, qt.in, true
	}
	if m.v41PackedWKVPresent(name) {
		return 512, 5120, true
	}
	return 0, 0, false
}

func (m *Model) residentHeadName() string {
	if m.has("lm_head.weight") {
		return "lm_head.weight"
	}
	if m.q8w["lm_head.weight"] != nil ||
		m.q4w["lm_head.weight"] != nil ||
		m.q4kw["lm_head.weight"] != nil ||
		m.kqw["lm_head.weight"] != nil ||
		m.q2w["lm_head.weight"] != nil ||
		m.gptqw["lm_head.weight"] != nil ||
		m.nvfp4w["lm_head.weight"] != nil {
		return "lm_head.weight"
	}
	return "model.embed_tokens.weight"
}

// lmHead returns the [vocab, hidden] output projection. Tied -> the embedding.
func (m *Model) lmHead() []float32 {
	if m.has("lm_head.weight") {
		return m.tensor("lm_head.weight")
	}
	return m.embedRows()
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}
