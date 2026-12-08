package model

import (
	"os"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const hostFallbackV41HeadReadback = "v41_head_readback"

func init() { compute.DeclareHostFallbackStage(hostFallbackV41HeadReadback) }

const q4kMLPOutputSlabReceiptSchema = "fak-q4k-gateup-slab/v1"

type q4kMLPOutputSlabStats struct {
	Calls          uint64
	Allocations    uint64
	Reuses         uint64
	HighWaterBytes uint64
}

type Session struct {
	backendExecutionScope    *backendExecutionScope
	v41RoutedInputs          *v41RoutedInputOwner
	v41RoutedOutputs         *v41RoutedOutputOwner
	v41Inputs                *v41ResidentInputs
	cacheGeometryMu          sync.RWMutex
	cacheGeometryFailed      bool
	cacheGeometryEpoch       uint64
	M                        *Model
	Cache                    *KVCache
	Backend                  compute.Backend
	DenseGPULayers           int
	GPULayers                int
	PromptPanelHeadroomBytes int64
	Q4KGateUpOutputSlab      bool
	PersistentDecodeDeviceKV bool
	halKV                    compute.KVStore
	halKVPrecision           compute.KVPrecision
	halLineage               tokenLineage
	halW                     map[string]compute.Tensor
	borrowedHALW             map[string]struct{}
	lastLogits               []float32
	ExpertRingBytes          int64
	ExpertPinBudget          int
	ExpertUsagePath          string
	ExpertHotSetHysteresis   float64
	ExpertRingEvict          ExpertRingEvictPolicy
	ExpertPrefetch           ExpertPrefetchMode
	ExpertRingBatchAware     BatchAwareExpertCachePolicy
	ExpertAdmittedBatch      int
	dsparkVarlen             *V41DSparkVarlenPolicy
	ExpertTier               ExpertTierPolicy
	expertTier               *expertTierState
	expertRing               *pagedRing
	ergoLRU                  *ergoExpertLRU
	ergoLRUEnvChecked        bool
	sharedRing               *SharedExpertRing
	ringAgent                string
	ringDepth                int
	expertPinErr             error
	halStep                  int
	halLogitsWarm            bool
	graphCaptured            bool
	qwen35HAL                *qwen35HALState
	qwen35StateDeferred      bool
	qwen35MetalStateIdentity *qwen35MetalStateIdentityObservation
	halClosed                bool
	halFailure               error
	retainGreedyLogits       bool
	greedyLogits             compute.Tensor
	executionPolicy          ExecutionPolicy
	hostFallbackObserved     bool
	hostStagesMu             sync.Mutex
	hostStages               map[string]struct{}
	hostPathBypass           string
	hostPathBypassRelease    func()
	hostStageObserver        func(string)

	glmDsaHeadNameLogged bool

	KVPrecision KVPrecision

	Quant bool

	Q4 bool

	Q4K bool

	// fak-cuda-f16 bench engine exist (Lever 4 residual, epic #1476 C4). Inert on a
	F16 bool

	GPTQ bool

	CPUOffloadExperts bool

	ExpertSpillLayers int

	spillOnHost func(string) bool

	expertSpillGraded bool

	expertHostDecodeStep bool

	PrecisionPolicy *DynamicPrecisionPolicy
	PrecisionStats  PrecisionStats

	PrecisionSchedule Schedule
	PrecisionReceipt  *LevelReceipt

	qScratch q8Vec
	qDecode  *qDecodeBuf

	metalCommandBuffers      int
	metalGraphCommandBuffers int
	denseDecode              *denseDecodeGraphState

	Metal bool

	MetalQ4K bool

	PhaseProfiler *PhaseProfiler

	GLMSharedExpertOverlapWorkspaceBytes int64
	glmSharedExpertOverlapCount          uint64

	qwen35DecodeGraph *qwen35DecodeGraphRecorder

	q4kExpertStats Q4KExpertStats

	q4kHybridPrefillChunks       int
	q4kHybridPrefillLastBase     int
	q4kHybridPrefillDevicePanels int
	q4kHybridPrefillDeviceRows   int
	q4kPrefillGEMMLabels         []string
	q4kMLPOutputSlab             []float32
	q4kMLPOutputSlabStats        q4kMLPOutputSlabStats

	tap       *hiddenTap
	tapActive *hiddenTap

	glmDsaSharedTopK []int

	gemma4Hist   []int
	gemma4Cached *gemma4CachedContinuation
	gemma4Closed bool

	decodeScores       []float32
	decodeSplitK       splitKDecodeScratch
	linearDecode       linearDecodeScratch
	v4Expert           v4LiveExpertRuntime
	v4ExpertOwner      *v4ExpertOwner
	branchCacheMu      sync.Mutex
	branchCacheRetired bool
	closeOnce          sync.Once
	modelWeightsHeld   bool
	mixedQKV           mixedQKVSession

	qwen35WantLogits bool
	qwen35Logits     []float32

	captureTargetHidden bool
	targetHiddenMu      sync.RWMutex
	targetHidden        [][]float32
	targetHiddenTokens  []int

	qwen35TargetLayerCapture *qwen35TargetLayerCapture
	qwen35TargetFeatureTxn   *qwen35TargetFeatureTransaction

	v41Forward        *v41ForwardState
	v41CPUMissProfile *v41CPUMissProfileBinding
	v41ColdStages     *v41ColdStageRecorder
	draftKVPrecision  KVPrecision
	dsaIndexerCache   *dsaIndexerGroupCache
	qsaSharedScratch  *QSASharedScratch
}

func (s *Session) observeHostArm(stage string) {
	if s != nil && s.hostStageObserver != nil {
		s.hostStageObserver(stage)
	}
}

func (m *Model) NewSession() *Session {
	return m.NewSessionWithKVPrecision(KVPrecisionFP32)
}

func (m *Model) NewSessionWithKVPrecision(prec KVPrecision) *Session {
	if !m.holdModelWeights() {
		panic("model: weights are closing or closed")
	}
	s := &Session{
		M:                m,
		Cache:            NewKVCacheWithPrecision(m.Cfg, prec),
		KVPrecision:      prec,
		draftKVPrecision: ResolveDraftKVDtype(prec, nil, true),
		modelWeightsHeld: true,
	}
	if m.Cfg.isGLMMoeDsa() {
		s.dsaIndexerCache = newDSAIndexerGroupCache()
	}
	if os.Getenv("FAK_MODEL_QSA_SHARED_SCRATCH") == "1" {
		s.qsaSharedScratch, _ = NewQSASharedScratch(64, 16, 4)
	}
	if os.Getenv("FAK_MODEL_CHECKPOINT_POLICY") == "1" {
		_, _ = NewCheckpointerFactory().Disabled().Build()
		_ = NewResumableKeepPolicy(16, true, false)
	}
	if os.Getenv("FAK_MODEL_DRAFT_WINDOW_KV") == "1" && m.Cfg.VocabSize > 0 {
		_, _ = NewDraftTargetKVPrefixShare(m, EmbeddingTableIdentity{Name: tiedEmbeddingName, Vocab: m.Cfg.VocabSize, Hidden: m.Cfg.HiddenSize, Dtype: "f32"}, 64, 1, 16, 16, 4)
	}
	if os.Getenv("FAK_MODEL_SPARSE_PATTERNS") == "1" {
		_, _ = ClassifySparsePatterns(64, []SparseHeadProbeScores{{Layer: 0, Head: 0, StreamLLM: 1.0}})
	}
	s.initMixedQKV()
	return s
}
