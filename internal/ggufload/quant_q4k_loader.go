package ggufload

//

import (
	"context"
	"fmt"
	"slices"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/model"
)

// LoadModelQ4K loads a GGUF checkpoint through the direct-resident-Q4_K path: eligible
// Q4_K matmul tensors are held raw (no round-trip), and everything else follows the
// standard quant-on-load path (Q8_0 for the remaining matmul weights, f32 for small
// tensors). Run the returned model through a Session with Q4K=true.
func LoadModelQ4K(path string) (*model.Model, error) {
	return LoadModelQ4KContext(context.Background(), path)
}

// LoadModelQ4KContext is LoadModelQ4K with cooperative cancellation. It does not return
// until admitted tensor work has drained and the checkpoint readers have been closed.
func LoadModelQ4KContext(ctx context.Context, path string) (*model.Model, error) {
	return LoadModelQ4KProfileContext(ctx, path, nil)
}

// ExpertShard names the routed expert band [Lo,Hi) a rank owns during an expert-parallel
// load. Dense, attention, router, embeddings, and shared-expert tensors remain replicated; this
// band filters only batched routed-expert tensors before they enter the resident store.
type ExpertShard struct {
	Lo int
	Hi int
}

// ExpertShardForRank derives the contiguous expert band owned by rank under the same tiling as
// model.ExpertParallelPlan. It is a loader-facing helper so serve code can use the planner and the
// resident admission filter from one source of truth.
func ExpertShardForRank(numExperts, ranks, rank int) (ExpertShard, error) {
	plan, err := model.ExpertParallelPlan(numExperts, ranks)
	if err != nil {
		return ExpertShard{}, err
	}
	if rank < 0 || rank >= len(plan.Shards) {
		return ExpertShard{}, fmt.Errorf("gguf: expert-parallel rank %d outside [0,%d)", rank, len(plan.Shards))
	}
	shard := plan.Shards[rank]
	return ExpertShard{Lo: shard.Lo, Hi: shard.Hi}, nil
}

type q4kLoadOptions struct {
	expertShardSet       bool
	expertShard          ExpertShard
	residentDenseKQuant  bool
	residentDenseQ2K     bool
	residentDenseQ6K     bool
	residentDenseQ5K     bool
	residentDenseQ3K     bool
	residentDenseIQ      map[TensorType]bool // selective native i-quant arm (05f)
	residentDenseIQPack  map[TensorType]bool // packed-only i-quant arm: no qwen35 raw-row routes
	residentQ2KEmbedding bool
	residentQ4KEmbedding bool
	residentPQ2Embedding bool // enabled by Prism PQ2 metadata
	// tiedQ6KEmbeddingMode is the caller override; residentTiedQ6KEmbedding is the resolved
	// per-checkpoint decision (resolveTiedQ6KEmbedding, fak#13567).
	tiedQ6KEmbeddingMode     tiedQ6KEmbeddingMode
	residentTiedQ6KEmbedding bool
	streamedExperts          bool
	streamedExpertBytes      int64
	streamedExpertDeviceRing int64
	// spilledExpertLayers is the graded host-retention set (WithSpilledExpertLayers): only these MoE
	// layers' faulted experts are admitted to the host pool; the rest stream through to the device ring.
	spilledExpertLayers []int
	// expertPageCache is the resolved #1302 gate for the fused routed-expert path: when
	// true, a shard whose reader carries a mapped region is carried on its descriptor and
	// adopted by the checkpoint tier as a zero-copy read-through. Set by
	// WithExpertPageCache; default (false) keeps the historical ReadAt path byte-for-byte.
	expertPageCache      bool
	streamedDenseQ4K     bool
	streamedDenseBytes   int64
	streamedDenseBounded bool
	// streamedDensePinned names the eligible streamed-dense tensors the executing backend's kernel
	// preflight requires DEVICE-RESIDENT (WithStreamedDenseDeviceResident). A pinned tensor is
	// excluded from EVERY mirror of the streamed-dense lazy route - the estimate fold, the loader
	// dispatch, and the host-load-peak mirrors - so it keeps its device charge instead of folding
	// into the bounded host working set. Nil (the default) pins nothing.
	streamedDensePinned func(canon string) bool
	retainMTP           bool
	prismGDNVGrouped    bool // checkpoint metadata, not a caller option
	// nativeRowsOff disables the fak#13567 native-row route (qwen35NativeRowResident).
	nativeRowsOff bool
	// nativeSSMOutOff disables the tiled native out_proj route (qwen35TiledOutProjResident).
	nativeSSMOutOff bool
}

// probeQ4KLoadOptions applies opts to the zero value without the config-dependent validation, for
// callers that must inspect a request BEFORE they have a parsed checkpoint to validate it against.
func probeQ4KLoadOptions(opts []Q4KLoadOption) q4kLoadOptions {
	var out q4kLoadOptions
	for _, opt := range opts {
		if opt != nil {
			opt(&out)
		}
	}
	return out
}

// Q4KLoadOptionEffects is the observation surface of applying a Q4KLoadOption list: it reports
// the request-level toggles an option list actually sets (the loader's internal q4kLoadOptions,
// minus the fields that are not option-driven). It lets a caller assert the EFFECT of an option
// list through the same option-application path the loader uses, instead of eyeballing slice
// length. It is read-only and performs no config-dependent validation (see resolveQ4KLoadOptions).
type Q4KLoadOptionEffects struct {
	DenseKQuantResident  bool
	DenseQ2KResident     bool
	DenseQ6KResident     bool
	DenseQ5KResident     bool
	DenseQ3KResident     bool
	Q2KEmbeddingResident bool
	Q4KEmbeddingResident bool
	MTPRetention         bool
	// DenseIQRowRouteTypes are the i-quant types kept packed with the qwen35 raw-row routes
	// (WithDenseIQResident); DenseIQPackedTypes are kept packed without them (WithDenseIQPacked).
	// Each is the comma-joined type names in ascending TensorType order ("" for none), so the
	// effects struct stays comparable.
	DenseIQRowRouteTypes string
	DenseIQPackedTypes   string
	// StreamedExperts reports that the option list requests the R5 streamed-expert tier, and
	// StreamedExpertBytes is its host retention budget. A caller that must pick a loader ENTRY
	// POINT from the same option list it will thread (serve's loadResidentQ4KProfiled) reads these
	// to route to the lifetime-transferring streamed-experts entry instead of the lifetime-closing
	// one, which refuses the option by contract.
	StreamedExperts     bool
	StreamedExpertBytes int64
	// StreamedExpertDeviceRing is the declared device ring ceiling (WithStreamedExpertDeviceRing).
	StreamedExpertDeviceRing int64
	// SpilledExpertLayers is the ascending MoE ordinal set WithSpilledExpertLayers grades host
	// retention to, comma-joined ("" = ungraded: every faulted expert competes for the host pool).
	// A string keeps the effects struct comparable.
	SpilledExpertLayers string
	// ExpertPageCache reports that the option list requests the #1302 zero-copy expert
	// read-through over a shard's mapped region (WithExpertPageCache); default off.
	ExpertPageCache bool
	// StreamedDenseQ4K reports that the option list requests the streamed DENSE k-quant tier, which
	// likewise needs a checkpoint that outlives the model.
	StreamedDenseQ4K bool
	// StreamedDenseBytes is the bounded dense host working set the option list declares (the
	// WithStreamedDenseQ4KWorkingSet budget); 0 means stream-through or an unbounded request.
	StreamedDenseBytes int64
	// StreamedDenseBounded reports that the working set was explicitly declared (so 0 means
	// stream-through, not unbounded); a plain WithStreamedDenseQ4K(true) leaves it false.
	StreamedDenseBounded bool
	// ExpertShard reports that the option list carries a WithExpertShard band (an expert-parallel
	// rank load), so a caller choosing a loader entry can keep sharded loads on their own path.
	ExpertShard bool
}

// ApplyQ4KLoadOptions applies opts to the zero value and returns the observable effect set. It is
// the exported entry point to the loader's option-application path for callers (e.g. serve wiring)
// that need to assert an option list enables the residency mode it intends.
func ApplyQ4KLoadOptions(opts []Q4KLoadOption) Q4KLoadOptionEffects {
	o := probeQ4KLoadOptions(opts)
	return Q4KLoadOptionEffects{
		DenseKQuantResident:      o.residentDenseKQuant,
		DenseQ2KResident:         o.residentDenseQ2K,
		DenseQ6KResident:         o.residentDenseQ6K,
		DenseQ5KResident:         o.residentDenseQ5K,
		DenseQ3KResident:         o.residentDenseQ3K,
		Q2KEmbeddingResident:     o.residentQ2KEmbedding,
		Q4KEmbeddingResident:     o.residentQ4KEmbedding,
		MTPRetention:             o.retainMTP,
		DenseIQRowRouteTypes:     sortedTensorTypeSet(o.residentDenseIQ),
		DenseIQPackedTypes:       sortedTensorTypeSet(o.residentDenseIQPack),
		StreamedExperts:          o.streamedExperts,
		StreamedExpertBytes:      o.streamedExpertBytes,
		StreamedExpertDeviceRing: o.streamedExpertDeviceRing,
		SpilledExpertLayers:      joinSpilledExpertLayers(o.spilledExpertLayers),
		ExpertPageCache:          o.expertPageCache,
		StreamedDenseQ4K:         o.streamedDenseQ4K,
		StreamedDenseBytes:       o.streamedDenseBytes,
		StreamedDenseBounded:     o.streamedDenseBounded,
		ExpertShard:              o.expertShardSet,
	}
}

// StreamedDensePin returns the device-residency pin predicate an option list declares for eligible
// streamed-dense tensors (WithStreamedDenseDeviceResident), or nil when the list pins nothing. It is
// the plan-side mirror of the loader's internal q4kLoadOptions.streamedDensePinned, exposed so a
// caller that builds one option list per side (the fit estimate and the load) can assert the two
// agree on WHICH tensors stay device-resident without re-deriving the predicate from backend state.
func StreamedDensePin(opts []Q4KLoadOption) func(canon string) bool {
	return probeQ4KLoadOptions(opts).streamedDensePinned
}

// joinSpilledExpertLayers renders the graded spilled-layer ordinals ascending and comma-joined, the
// comparable form Q4KLoadOptionEffects carries ("" for none).
func joinSpilledExpertLayers(layers []int) string {
	ord := append([]int(nil), layers...)
	slices.Sort(ord)
	parts := make([]string, len(ord))
	for i, l := range ord {
		parts[i] = fmt.Sprint(l)
	}
	return strings.Join(parts, ",")
}

func sortedTensorTypeSet(set map[TensorType]bool) string {
	var types []TensorType
	for t, on := range set {
		if on {
			types = append(types, t)
		}
	}
	slices.Sort(types)
	names := make([]string, len(types))
	for i, t := range types {
		names[i] = t.String()
	}
	return strings.Join(names, ",")
}

func resolveQ4KLoadOptions(cfg model.Config, opts []Q4KLoadOption) (q4kLoadOptions, error) {
	out := q4kLoadOptions{residentDenseKQuant: true, retainMTP: model.RetainMTP}
	for _, opt := range opts {
		if opt != nil {
			opt(&out)
		}
	}
	if out.residentQ2KEmbedding && out.residentQ4KEmbedding {
		return out, fmt.Errorf("gguf: Q2_K and Q4_K resident embedding modes are mutually exclusive")
	}
	if out.streamedExperts {
		if out.streamedExpertBytes < 0 {
			return out, fmt.Errorf("gguf: streamed-expert host budget %d is negative", out.streamedExpertBytes)
		}
		// A streamed tier serves EVERY expert the checkpoint carries; an expert-parallel band says
		// this rank must never touch the others. Honouring both would mean silently serving a rank
		// experts it was sharded out of, so refuse instead of picking one.
		if out.expertShardSet {
			return out, fmt.Errorf("gguf: streamed routed experts and an expert-parallel shard [%d,%d) cannot both be requested",
				out.expertShard.Lo, out.expertShard.Hi)
		}
	}
	if out.streamedDenseBounded && out.streamedDenseBytes < 0 {
		return out, fmt.Errorf("gguf: streamed-dense host working set %d is negative", out.streamedDenseBytes)
	}
	if !out.expertShardSet {
		return out, nil
	}
	if cfg.NumExperts <= 0 {
		return out, fmt.Errorf("gguf: expert shard requested for non-MoE config (NumExperts=%d)", cfg.NumExperts)
	}
	if out.expertShard.Lo < 0 || out.expertShard.Hi <= out.expertShard.Lo || out.expertShard.Hi > cfg.NumExperts {
		return out, fmt.Errorf("gguf: expert shard [%d,%d) outside [0,%d)", out.expertShard.Lo, out.expertShard.Hi, cfg.NumExperts)
	}
	return out, nil
}

func (o q4kLoadOptions) keepExpert(expert int) bool {
	if !o.expertShardSet {
		return true
	}
	return expert >= o.expertShard.Lo && expert < o.expertShard.Hi
}

func (o q4kLoadOptions) keptExperts(total int) int {
	if !o.expertShardSet {
		return total
	}
	lo, hi := o.expertShard.Lo, o.expertShard.Hi
	if lo < 0 {
		lo = 0
	}
	if hi > total {
		hi = total
	}
	if hi <= lo {
		return 0
	}
	return hi - lo
}

// LoadModelQ4KProfile is LoadModelQ4K with an optional load profiler so the direct-resident-Q4_K
// path streams the same load-progress lines the lean-Q8 path does (a 466 GB GLM-5.2 resident load
// must not be silent). Nil profiler = no progress, byte-identical to the old LoadModelQ4K.
func LoadModelQ4KProfile(path string, p *LoadProfiler) (*model.Model, error) {
	return LoadModelQ4KProfileContext(context.Background(), path, p)
}

// LoadModelQ4KProfileContext is LoadModelQ4KProfile with cooperative cancellation.
func LoadModelQ4KProfileContext(ctx context.Context, path string, p *LoadProfiler) (*model.Model, error) {
	return LoadModelQ4KProfileOptionsContext(ctx, path, p)
}

// LoadModelQ4KProfileOptions is LoadModelQ4KProfile with explicit load options.
//
// It refuses WithStreamedExperts: this entry point closes the checkpoint before it returns
// (loadVia), and an R5 checkpoint tier reads through those very readers, so the model it handed
// back would fail on the first routed expert a router picked — a checkpoint whose expert bulk is
// resident nowhere else has no fallback to degrade to. Open the checkpoint yourself and keep it
// open for the model's life instead.
func LoadModelQ4KProfileOptions(path string, p *LoadProfiler, opts ...Q4KLoadOption) (*model.Model, error) {
	return LoadModelQ4KProfileOptionsContext(context.Background(), path, p, opts...)
}

// LoadModelQ4KProfileOptionsContext is LoadModelQ4KProfileOptions with cooperative
// cancellation. Reader cleanup happens synchronously, exactly once, before it returns.
func LoadModelQ4KProfileOptionsContext(ctx context.Context, path string, p *LoadProfiler, opts ...Q4KLoadOption) (*model.Model, error) {
	return loadModelQ4KProfileOptionsContext(ctx, path, p, OpenWeights, opts...)
}

// LoadQ4KModelContextWithProgress is an alias for LoadModelQ4KProfileOptionsContext.
func LoadQ4KModelContextWithProgress(ctx context.Context, path string, p *LoadProfiler, opts ...Q4KLoadOption) (*model.Model, error) {
	return LoadModelQ4KProfileOptionsContext(ctx, path, p, opts...)
}

func loadModelQ4KProfileOptionsContext(ctx context.Context, path string, p *LoadProfiler, open func(string) (*WeightSource, error), opts ...Q4KLoadOption) (*model.Model, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if o := probeQ4KLoadOptions(opts); o.streamedExperts || o.streamedDenseQ4K {
		return nil, fmt.Errorf("gguf: streamed weights need a checkpoint that outlives the model; " +
			"LoadModelQ4KProfileOptions closes it on return — use OpenWeights + (*WeightSource).QuantModelQ4KProfileOptions " +
			"and close the source only after the model is done")
	}
	ws, err := open(path)
	if err != nil {
		return nil, err
	}
	defer ws.Close()
	return ws.QuantModelQ4KProfileOptionsContext(ctx, p, opts...)
}

// LoadModelQ4KStreamedDense opens path and transfers the checkpoint lifetime to the returned model. CloseWeights must be called when serving stops.
func LoadModelQ4KStreamedDense(path string, p *LoadProfiler, opts ...Q4KLoadOption) (*model.Model, error) {
	return LoadModelQ4KStreamedDenseContext(context.Background(), path, p, opts...)
}

// LoadModelQ4KStreamedDenseContext is LoadModelQ4KStreamedDense with cooperative cancellation.
// On cancellation it closes the checkpoint before returning.
func LoadModelQ4KStreamedDenseContext(ctx context.Context, path string, p *LoadProfiler, opts ...Q4KLoadOption) (*model.Model, error) {
	ws, err := OpenWeights(path)
	if err != nil {
		return nil, err
	}
	opts = append(opts, WithStreamedDenseQ4K(true))
	m, err := ws.QuantModelQ4KProfileOptionsContext(ctx, p, opts...)
	if err != nil {
		_ = ws.Close()
		return nil, err
	}
	m.SetWeightCloser(ws)
	return m, nil
}

// LoadModelQ4KStreamedExperts opens path, attaches the bounded-resident R5 streamed-expert
// tier, and transfers the checkpoint lifetime to the returned model - the expert-set symmetric
// of LoadModelQ4KStreamedDense. The routed-expert slabs are read through the WeightSource's own
// shard readers for the life of the model, so the model owns the checkpoint and CloseWeights
// (the model's weight closer) must be called when serving stops. hostBytes is the tier's host
// retention budget; 0 is stream-through.
//
// LoadModelQ4KProfileOptions refuses WithStreamedExperts (it closes the checkpoint on return, so
// the model would fail on the first routed expert a router picked). This entry point exists so
// the serve streamed-expert arm has a load path that admits the option instead of falling into
// that refusal.
func LoadModelQ4KStreamedExperts(path string, p *LoadProfiler, hostBytes int64, opts ...Q4KLoadOption) (*model.Model, error) {
	return LoadModelQ4KStreamedExpertsContext(context.Background(), path, p, hostBytes, opts...)
}

// LoadModelQ4KStreamedExpertsContext is LoadModelQ4KStreamedExperts with cooperative
// cancellation. On cancellation it closes the checkpoint before returning.
func LoadModelQ4KStreamedExpertsContext(ctx context.Context, path string, p *LoadProfiler, hostBytes int64, opts ...Q4KLoadOption) (*model.Model, error) {
	return loadModelQ4KStreamedExpertsContext(ctx, path, p, hostBytes, OpenWeights, opts...)
}

// LoadModelQ4KStreamedExpertsMapped is LoadModelQ4KStreamedExperts over the read-only checkpoint
// map. A dense tensor held as a range descriptor then carries the mapped span, so its device upload
// copies file-backed pages straight into device memory with no anonymous host copy (fak#13668).
// Where mapping is unavailable OpenWeightsMapped falls back to ordinary readers.
func LoadModelQ4KStreamedExpertsMapped(path string, p *LoadProfiler, hostBytes int64, opts ...Q4KLoadOption) (*model.Model, error) {
	return loadModelQ4KStreamedExpertsContext(context.Background(), path, p, hostBytes, OpenWeightsMapped, opts...)
}

// loadModelQ4KStreamedExpertsContext is the open-injectable core of the streamed-experts entry,
// mirroring loadModelQ4KProfileOptionsContext: `open` supplies the checkpoint so a test can pin the
// lifetime contract without a full model load.
func loadModelQ4KStreamedExpertsContext(ctx context.Context, path string, p *LoadProfiler, hostBytes int64, open func(string) (*WeightSource, error), opts ...Q4KLoadOption) (*model.Model, error) {
	ws, err := open(path)
	if err != nil {
		return nil, err
	}
	opts = append(opts, WithStreamedExperts(hostBytes))
	m, err := ws.QuantModelQ4KProfileOptionsContext(ctx, p, opts...)
	if err != nil {
		_ = ws.Close()
		return nil, err
	}
	m.SetWeightCloser(ws)
	return m, nil
}

// LoadModelQ4KRetained loads a GGUF checkpoint through the direct-resident-Q4_K path and
// transfers the checkpoint lifetime to the returned model: the shard readers stay open for
// the life of the model, and CloseWeights retires them when serving stops. It is the
// ordinary (non-streamed) sibling of LoadModelQ4KStreamedDense / LoadModelQ4KStreamedExperts,
// for callers whose load attaches stages that borrow the WeightSource's shard readers for
// LATER reads — the DeepSeek-V4.1 Engram stage re-reads its packed table rows on every served
// forward, so the lifetime-CLOSING LoadModelQ4K entry would hand back a model whose Engram
// stream reads closed files on the first request (the witnessed P/D front-door panic). On
// cancellation or load failure the checkpoint is closed before returning.
func LoadModelQ4KRetained(path string) (*model.Model, error) {
	return LoadModelQ4KRetainedContext(context.Background(), path)
}

// LoadModelQ4KRetainedContext is LoadModelQ4KRetained with cooperative cancellation.
// On cancellation it closes the checkpoint before returning.
func LoadModelQ4KRetainedContext(ctx context.Context, path string) (*model.Model, error) {
	ws, err := OpenWeights(path)
	if err != nil {
		return nil, err
	}
	m, err := ws.QuantModelQ4KContext(ctx)
	if err != nil {
		_ = ws.Close()
		return nil, err
	}
	m.SetWeightCloser(ws)
	return m, nil
}

// QuantModelQ4K is the WeightSource form of LoadModelQ4K: QuantModelProfile with the
// eligible-Q4_K branch pulled before the dequant, so those tensors never pay the f32
// round-trip.
func (s *WeightSource) QuantModelQ4K() (*model.Model, error) {
	return s.QuantModelQ4KContext(context.Background())
}

// QuantModelQ4KContext is QuantModelQ4K with cooperative cancellation.
func (s *WeightSource) QuantModelQ4KContext(ctx context.Context) (*model.Model, error) {
	return s.QuantModelQ4KProfileContext(ctx, nil)
}

// QuantModelQ4KProfile is QuantModelQ4K with optional progress reporting (p.SetTotal/Tick).
//
// The per-tensor work (read + dequant + normalize + expert split) runs on a bounded worker
// pool (gguf_parload.go); the builder mutations + the MLA KV-b merge + the profiler are
// applied SERIALLY in original tensor order by a single collector, so the built model is
// byte-identical to a serial load — only the CPU-bound dequant is parallelized. This is the
// S1 lever against the ~100-min single-core GLM-5.2 load
// (docs/notes/GLM52-FAK-NATIVE-SERVE-LOAD-SPEED-2026-06-25.md): zero arithmetic change,
// every core busy. The collector also records the per-quant-type resident-vs-dequant
// breakdown (the S4 visibility) so the mixed-quant cost is legible without an external dump.
func (s *WeightSource) QuantModelQ4KProfile(p *LoadProfiler) (*model.Model, error) {
	return s.QuantModelQ4KProfileContext(context.Background(), p)
}

// QuantModelQ4KProfileContext is QuantModelQ4KProfile with cooperative cancellation.
func (s *WeightSource) QuantModelQ4KProfileContext(ctx context.Context, p *LoadProfiler) (*model.Model, error) {
	return s.QuantModelQ4KProfileOptionsContext(ctx, p)
}

// shapeAndBytesOrFail calls s.shapeAndBytes(info) and, on error, records it onto
// tw.err — the shared "err -> tw.err; bail" shape every shapeAndBytes call site
// in the per-tensor compute path below repeats. ok is false when the call
// failed (tw already carries the error; the caller should `return tw`
// immediately).
func (s *WeightSource) shapeAndBytesOrFail(info TensorInfo, tw *tensorWork) (shape []int, raw []byte, ok bool) {
	shape, raw, err := s.shapeAndBytes(info)
	if err != nil {
		tw.err = err
		return nil, nil, false
	}
	return shape, raw, true
}

func (s *WeightSource) validateResidentQ2KEmbedding(cfg model.Config) error {
	return s.validateResidentPackedEmbedding(cfg, TensorQ2_K, qkK, blockQ2KBytes)
}

// DeepSeek41Q2KEmbeddingResident reports whether s is a DeepSeek-V4.1 checkpoint whose distinct
// Q2_K token table can stay packed (WithQ2KEmbeddingResident) instead of expanding to F32.
func (s *WeightSource) DeepSeek41Q2KEmbeddingResident() bool {
	if s == nil || s.File == nil {
		return false
	}
	cfg, err := s.File.Config()
	if err != nil || !archIsDeepSeek41(cfg.ModelType) {
		return false
	}
	return s.validateResidentQ2KEmbedding(cfg) == nil
}

func (s *WeightSource) validateResidentQ4KEmbedding(cfg model.Config) error {
	return s.validateResidentPackedEmbedding(cfg, TensorQ4_K, qkK, blockQ4KBytes)
}

func (s *WeightSource) validateResidentPackedEmbedding(cfg model.Config, wantType TensorType, blockWeights, blockBytes uint64) error {
	format := wantType.String()
	denseQwen := cfg.IsQwen35Hybrid() && !cfg.IsMoE()
	v41Q2K := wantType == TensorQ2_K && archIsDeepSeek41(cfg.ModelType)
	if !denseQwen && !v41Q2K {
		return fmt.Errorf("gguf: resident %s embedding requires a dense Qwen3.5-family hybrid model or a DeepSeek-V4.1 Q2_K table", format)
	}
	if cfg.TieWordEmbeddings {
		return fmt.Errorf("gguf: resident %s embedding requires untied word embeddings", format)
	}
	var (
		embInfo *TensorInfo
		outInfo *TensorInfo
	)
	for i := range s.File.Tensors {
		t := &s.File.Tensors[i]
		if t.Name == "token_embd.weight" {
			embInfo = t
		} else if t.Name == "output.weight" {
			outInfo = t
		}
	}
	if embInfo == nil {
		return fmt.Errorf("gguf: token_embd.weight tensor missing")
	}
	if outInfo == nil {
		return fmt.Errorf("gguf: resident %s embedding requires distinct output.weight", format)
	}
	if embInfo.FileOffset == outInfo.FileOffset && embInfo.Offset == outInfo.Offset {
		return fmt.Errorf("gguf: output.weight is aliased to token_embd.weight")
	}
	if embInfo.Type != wantType {
		return fmt.Errorf("gguf: token_embd.weight is %s, want %s", embInfo.Type, format)
	}
	shape, err := modelShapeFromGGUFDims(embInfo.Name, embInfo.Dims)
	if err != nil {
		return err
	}
	if len(shape) != 2 {
		return fmt.Errorf("gguf: token_embd.weight rank %d != 2", len(shape))
	}
	vocab, hidden := shape[0], shape[1]
	if cfg.HiddenSize != 0 && hidden != cfg.HiddenSize {
		return fmt.Errorf("gguf: token_embd.weight hidden %d != config %d", hidden, cfg.HiddenSize)
	}
	if cfg.VocabSize != 0 && vocab != cfg.VocabSize {
		return fmt.Errorf("gguf: token_embd.weight vocab %d != config %d", vocab, cfg.VocabSize)
	}
	if uint64(hidden)%blockWeights != 0 {
		return fmt.Errorf("gguf: token_embd.weight hidden dimension %d is not divisible by %d", hidden, blockWeights)
	}
	wantPayload := uint64(vocab) * (uint64(hidden) / blockWeights) * blockBytes
	payloadBytes, err := tensorPayloadBytes(*embInfo)
	if err != nil {
		return err
	}
	if payloadBytes != wantPayload {
		return fmt.Errorf("gguf: token_embd.weight payload bytes %d != expected %d", payloadBytes, wantPayload)
	}
	return nil
}

// QuantModelQ4KProfileOptions is QuantModelQ4KProfile with explicit load options. The default
// option set is byte-compatible with QuantModelQ4KProfile; an expert shard only filters routed
// expert tensors after the GGUF batched expert split.
func (s *WeightSource) QuantModelQ4KProfileOptions(p *LoadProfiler, opts ...Q4KLoadOption) (*model.Model, error) {
	return s.QuantModelQ4KProfileOptionsContext(context.Background(), p, opts...)
}

// QuantModelQ4KProfileOptionsContext is QuantModelQ4KProfileOptions with cooperative cancellation.
func (s *WeightSource) QuantModelQ4KProfileOptionsContext(ctx context.Context, p *LoadProfiler, opts ...Q4KLoadOption) (*model.Model, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	cfg, err := s.File.Config()
	if err != nil {
		return nil, err
	}
	prism, err := s.File.PrismHadamardMeta()
	if err != nil {
		return nil, err
	}
	w3Requested := model.W3MLPRequested()
	if w3Requested && (!cfg.IsQwen35Hybrid() || cfg.IsMoE()) {
		return nil, fmt.Errorf("gguf: FAK_W3_MLP requires a dense Qwen3.5-family hybrid model")
	}
	loadOpts, expertTier, streamed, err := s.prepareQ4KLoadState(cfg, prism, opts)
	if err != nil {
		return nil, err
	}
	builder := model.NewQuantBuilder(cfg, cfg.TieWordEmbeddings)
	if err := builder.SetMTPRetention(loadOpts.retainMTP); err != nil {
		return nil, err
	}
	if loadOpts.streamedDenseBounded {
		builder.SetDenseResidentBound(loadOpts.streamedDenseBytes)
	}
	kvbHalf := map[int]glmKVBHalf{}
	qwenMTPSeen := newQwen35MTPSeenWithRetention(cfg, loadOpts.retainMTP)
	p.SetTotal(len(s.File.Tensors))
	computeFn := func(info TensorInfo, innerWorkers int) tensorWork {
		return s.computeQ4KTensorWork(info, cfg, w3Requested, streamed, loadOpts, innerWorkers)
	}
	applyFn := func(tw tensorWork) error {
		if err := applyQ4KTensorWork(tw, p, cfg, builder, kvbHalf, w3Requested); err != nil {
			return err
		}
		if tw.mtpMaterialized != "" {
			qwenMTPSeen[tw.mtpMaterialized] = true
		}
		return nil
	}
	if err := s.parallelQuantLoadContextBudget(ctx, computeFn, applyFn); err != nil {
		return nil, err
	}
	if err := glmKVBUnpaired(kvbHalf); err != nil {
		return nil, err
	}
	if err := validateQwen35MTPMaterialized(qwenMTPSeen); err != nil {
		return nil, err
	}
	if p != nil {
		p.emitQuantDequantFallbackAlerts()
		p.EmitLoadPathSummary(p.Progress)
	}
	if s.authenticatedArtifact != nil {
		if err := builder.BindAuthenticatedArtifactIdentity(*s.authenticatedArtifact); err != nil {
			return nil, err
		}
	}
	m, err := builder.Build()
	if err != nil {
		return nil, err
	}
	if err := finalizeQ4KLoadedModel(m, s, p, cfg, prism, expertTier, w3Requested); err != nil {
		return nil, err
	}
	return m, nil
}

func (s *WeightSource) prepareQ4KLoadState(cfg model.Config, prism *PrismHadamard, opts []Q4KLoadOption) (q4kLoadOptions, *model.ExpertCheckpointTier, map[string]bool, error) {
	loadOpts, err := resolveQ4KLoadOptions(cfg, opts)
	if err != nil {
		return loadOpts, nil, nil, err
	}
	loadOpts.prismGDNVGrouped = prism != nil && prism.GDNVGrouped
	if prism != nil {
		if embedding, ok := s.Tensor("token_embd.weight"); ok && embedding.Type == TensorPQ2_0 {
			loadOpts.residentPQ2Embedding = true
		}
	}
	if loadOpts.residentQ2KEmbedding {
		if err := s.validateResidentQ2KEmbedding(cfg); err != nil {
			return loadOpts, nil, nil, err
		}
	}
	if loadOpts.residentQ4KEmbedding {
		if err := s.validateResidentQ4KEmbedding(cfg); err != nil {
			return loadOpts, nil, nil, err
		}
	}
	if loadOpts.residentPQ2Embedding {
		if loadOpts.residentQ2KEmbedding || loadOpts.residentQ4KEmbedding {
			return loadOpts, nil, nil, fmt.Errorf("gguf: Prism PQ2_0 embedding conflicts with requested packed embedding format")
		}
		if err := s.validateResidentPackedEmbedding(cfg, TensorPQ2_0, 128, blockPQ2_0Bytes); err != nil {
			return loadOpts, nil, nil, err
		}
	}
	if err := s.resolveTiedQ6KEmbedding(cfg, &loadOpts); err != nil {
		return loadOpts, nil, nil, err
	}
	if !loadOpts.streamedExperts {
		return loadOpts, nil, nil, nil
	}
	shards, err := s.FusedExpertTensors(opts...)
	if err != nil {
		return loadOpts, nil, nil, err
	}
	expertTier, err := buildExpertCheckpointTier(shards, loadOpts.streamedExpertBytes, loadOpts.expertPageCache)
	if err != nil {
		return loadOpts, nil, nil, err
	}
	if expertTier == nil {
		return loadOpts, nil, nil, fmt.Errorf("gguf: streamed routed experts requested, but this %s checkpoint carries no fused expert slab the tier can serve", cfg.ModelType)
	}
	unstageable, err := s.UnstageableRoutedExpertSlabs()
	if err != nil {
		return loadOpts, nil, nil, err
	}
	if len(unstageable) > 0 {
		return loadOpts, nil, nil, fmt.Errorf("gguf: streamed routed experts requested, but %d routed-expert slab(s) carry an unstageable quant and would be eager-dequantized to f32 (materializing the expert bulk): %s", len(unstageable), strings.Join(unstageable, ", "))
	}
	if loadOpts.streamedExpertDeviceRing > 0 {
		if err := expertTier.SetDeviceRingBudget(loadOpts.streamedExpertDeviceRing); err != nil {
			return loadOpts, nil, nil, err
		}
	}
	if len(loadOpts.spilledExpertLayers) > 0 {
		retained := make(map[int]bool, len(loadOpts.spilledExpertLayers))
		for _, l := range loadOpts.spilledExpertLayers {
			retained[l] = true
		}
		expertTier.SetRetainedExpertLayers(retained)
	}
	streamed := make(map[string]bool)
	for _, sh := range shards {
		for _, f := range sh.Fused {
			streamed[f.Name] = true
		}
	}
	return loadOpts, expertTier, streamed, nil
}

func finalizeQ4KLoadedModel(m *model.Model, s *WeightSource, p *LoadProfiler, cfg model.Config, prism *PrismHadamard, expertTier *model.ExpertCheckpointTier, w3Requested bool) error {
	if prism != nil {
		spec := model.PrismHadamardSpec{
			BlockSize:   prism.BlockSize,
			SignWidths:  prism.SignWidths,
			SignValues:  prism.SignValues,
			GDNVGrouped: prism.GDNVGrouped,
		}
		canonicalize := func(raw []string) ([]string, error) {
			out := make([]string, len(raw))
			for i, name := range raw {
				var ok bool
				out[i], ok = CanonicalTensorNameArch(name, cfg.ModelType)
				if !ok {
					return nil, fmt.Errorf("gguf: prism.hadamard names unmapped tensor %q", name)
				}
				out[i], ok = model.QuantSourceTensorName(cfg, out[i])
				if !ok {
					return nil, fmt.Errorf("gguf: prism.hadamard names skipped tensor %q", name)
				}
			}
			return out, nil
		}
		var err error
		if spec.WeightNames, err = canonicalize(prism.WeightNames); err != nil {
			return err
		}
		if spec.InverseNames, err = canonicalize(prism.InverseNames); err != nil {
			return err
		}
		if err := m.SetPrismHadamard(spec); err != nil {
			return err
		}
	}
	if expertTier != nil {
		m.SetExpertCheckpoint(expertTier)
		if p != nil && p.Progress != nil {
			st := expertTier.Stats()
			fmt.Fprintf(p.Progress, "experts: %d routed projections streamed from the checkpoint (host budget %d B)\n",
				st.Tensors, st.BudgetBytes)
		}
	}
	if w3Requested {
		if err := m.ValidateResidentW3MLP(); err != nil {
			return err
		}
	}
	if err := attachV41EngramServing(m, s); err != nil {
		return err
	}
	if lbl := m.ApplyDecodeNUMAInterleave(); p != nil && p.Progress != nil && lbl != "" {
		fmt.Fprintf(p.Progress, "numa: %s\n", lbl)
	}
	if lbl := m.ApplyNUMAWeightReplicas(""); p != nil && p.Progress != nil && lbl != "" {
		fmt.Fprintf(p.Progress, "numa_replicas: %s\n", lbl)
	}
	return nil
}

// applyQ4KTensorWork is the collector-side apply step of QuantModelQ4KProfileOptions,
// extracted verbatim: it ticks the profiler and applies one tensorWork's pending builder
// mutations (KV-b half buffering + merge, resident raw-quant adds, f32 adds) in order. It
// owns all shared mutable state (builder, KV-b merge buffer, profiler) and must only run
// on the single collector goroutine in original tensor order.
