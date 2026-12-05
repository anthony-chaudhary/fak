package gateway

import (
	"fmt"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type StartupPhase struct {
	// Name is the phase label exposed as the {phase="..."} metric dimension.
	Name string
	// Dur is the wall-clock the phase took.
	Dur time.Duration
	// Provenance disambiguates fak-timed phases from externally observed boundaries.
	Provenance string
	// PostReady distinguishes gateway boot from child/session startup tail.
	PostReady bool
}

type startupProfile struct {
	mu           sync.Mutex
	start        time.Time
	ready        time.Time
	phases       []StartupPhase
	childSpawn   time.Time
	childUsable  bool
	childPending atomic.Bool
	report       string
	messages     []StartupMessage
}

func newStartupProfile(start time.Time) *startupProfile {
	if start.IsZero() {
		start = time.Now()
	}
	return &startupProfile{start: start}
}

func (p *startupProfile) phase(name string, dur time.Duration) {
	p.phaseWithProvenance(name, dur, "measured")
}

func (p *startupProfile) phaseWithProvenance(name string, dur time.Duration, provenance string) {
	if p == nil || name == "" {
		return
	}
	if provenance == "" {
		provenance = "measured"
	}
	p.mu.Lock()
	p.phases = append(p.phases, StartupPhase{Name: name, Dur: dur, Provenance: provenance, PostReady: !p.ready.IsZero()})
	p.mu.Unlock()
}

func (p *startupProfile) beginChildStartup(at time.Time) {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.childSpawn, p.childUsable = at, false
	p.childPending.Store(true)
	p.mu.Unlock()
}

func (p *startupProfile) childStartupPending() bool {
	return p != nil && p.childPending.Load()
}

func (p *startupProfile) markChildUsable(at time.Time) {
	if p == nil || !p.childPending.CompareAndSwap(true, false) {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.childUsable || p.childSpawn.IsZero() || at.Before(p.childSpawn) {
		return
	}
	p.childUsable = true
	p.phases = append(p.phases, StartupPhase{Name: "child-spawn-to-first-usable", Dur: at.Sub(p.childSpawn), Provenance: "observed", PostReady: !p.ready.IsZero()})
}

func (p *startupProfile) markReady(now time.Time) {
	if p == nil {
		return
	}
	p.mu.Lock()
	if p.ready.IsZero() {
		p.ready = now
	}
	p.mu.Unlock()
}

type startupSnapshot struct {
	start    time.Time
	ready    time.Time
	phases   []StartupPhase
	messages []StartupMessage
}

func (p *startupProfile) snapshot() startupSnapshot {
	if p == nil {
		return startupSnapshot{}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return startupSnapshot{
		start:    p.start,
		ready:    p.ready,
		phases:   append([]StartupPhase(nil), p.phases...),
		messages: append([]StartupMessage(nil), p.messages...),
	}
}

// timeToReady is the total boot wall-clock (start -> ready), or 0 until ready.
func (s startupSnapshot) timeToReady() float64 {
	if s.ready.IsZero() || s.start.IsZero() || s.ready.Before(s.start) {
		return 0
	}
	if s.ready.Equal(s.start) {
		return time.Nanosecond.Seconds()
	}
	return s.ready.Sub(s.start).Seconds()
}

func (s startupSnapshot) unaccountedSeconds() float64 {
	var phaseTotal float64
	for _, ph := range s.phases {
		if !ph.PostReady {
			phaseTotal += ph.Dur.Seconds()
		}
	}
	unaccounted := s.timeToReady() - phaseTotal
	if unaccounted < 0 {
		return 0
	}
	return unaccounted
}

type StartupMessage struct {
	Source string `json:"source"`
	Kind   string `json:"kind"`
	Level  string `json:"level"`
	Text   string `json:"text"`
}

func (s *Server) AddStartupMessages(messages ...StartupMessage) {
	if s == nil || s.startup == nil {
		return
	}
	s.startup.mu.Lock()
	defer s.startup.mu.Unlock()
	for _, message := range messages {
		if strings.TrimSpace(message.Text) == "" {
			continue
		}
		s.startup.messages = append(s.startup.messages, message)
	}
}

type ModelLoadPhase struct {
	Phase   string
	Seconds float64
	Bytes   int64
	Tensors int
}

type ModelLoadPath struct {
	QuantType       string
	Expert          bool
	ResidentTensors int
	ResidentBytes   int64
	DequantTensors  int
	DequantBytes    int64
}

type ModelLoadMemoryDemand struct {
	Class  string
	Scope  string
	Bytes  int64
	Detail string
	DType  string
}

type ModelLoadMemoryCapacity struct {
	Scope      string
	TotalBytes int64
	FreeBytes  int64
	Known      bool
	FreeKnown  bool
}

type ModelLoadFitClassRow struct {
	Class          string `json:"class"`
	PlannedBytes   int64  `json:"planned_bytes"`
	AllocatedBytes int64  `json:"allocated_bytes"`
}

type ModelLoadFitScopeRow struct {
	Scope            string                 `json:"scope"`
	TotalBytes       int64                  `json:"total_bytes"`
	FreeAfterLoad    int64                  `json:"free_after_load_bytes"`
	FreeKnown        bool                   `json:"free_known"`
	Classes          []ModelLoadFitClassRow `json:"classes"`
	UnaccountedBytes int64                  `json:"unaccounted_bytes"`
}

type ModelLoadFitConfirm struct {
	Schema  string                 `json:"schema"`
	Model   string                 `json:"model,omitempty"`
	Backend string                 `json:"backend,omitempty"`
	Scopes  []ModelLoadFitScopeRow `json:"scopes"`
}

type ModelLoadProfile struct {
	// LoadID identifies this profile installation, not a model path or cache state.
	LoadID string
	// RecordedUnixMS is the profile installation time, not measured load completion.
	RecordedUnixMS      int64
	requestOrdinal      uint64
	Source              string
	Mode                string
	TotalSeconds        float64
	Bytes               int64
	Tensors             int
	Bottleneck          string
	Phases              []ModelLoadPhase
	LoadPaths           []ModelLoadPath
	MemoryPlan          []ModelLoadMemoryDemand
	MemoryCapacities    []ModelLoadMemoryCapacity
	MemoryHeadroomRatio float64
	FitConfirm          *ModelLoadFitConfirm
	PlanLedgerDiff      *compute.MemoryPlanLedgerDiff
	StartupResidency    *ModelLoadResidency
	Messages            []StartupMessage
}

type ModelLoadResidency struct {
	StartupCase   string
	ResidentBytes int64
	FileBytes     int64
	Files         int
}

func (p *ModelLoadProfile) clone() *ModelLoadProfile {
	if p == nil {
		return nil
	}
	out := *p
	out.Phases = append([]ModelLoadPhase(nil), p.Phases...)
	out.LoadPaths = append([]ModelLoadPath(nil), p.LoadPaths...)
	out.MemoryPlan = append([]ModelLoadMemoryDemand(nil), p.MemoryPlan...)
	out.MemoryCapacities = append([]ModelLoadMemoryCapacity(nil), p.MemoryCapacities...)
	if p.FitConfirm != nil {
		fc := *p.FitConfirm
		fc.Scopes = append([]ModelLoadFitScopeRow(nil), p.FitConfirm.Scopes...)
		for i := range fc.Scopes {
			fc.Scopes[i].Classes = append([]ModelLoadFitClassRow(nil), p.FitConfirm.Scopes[i].Classes...)
		}
		out.FitConfirm = &fc
	}
	out.PlanLedgerDiff = p.PlanLedgerDiff.Clone()
	out.Messages = append([]StartupMessage(nil), p.Messages...)
	if p.StartupResidency != nil {
		pc := *p.StartupResidency
		out.StartupResidency = &pc
	}
	return &out
}

func (p *ModelLoadProfile) sorted() []ModelLoadPhase {
	if p == nil {
		return nil
	}
	out := append([]ModelLoadPhase(nil), p.Phases...)
	sort.SliceStable(out, func(i, j int) bool { return out[i].Seconds > out[j].Seconds })
	return out
}

func (p *ModelLoadProfile) memoryPlanByClassScope() []ModelLoadMemoryDemand {
	if p == nil {
		return nil
	}
	type key struct {
		class string
		scope string
	}
	by := map[key]int64{}
	for _, row := range p.MemoryPlan {
		if row.Bytes <= 0 {
			continue
		}
		k := key{class: modelLoadClass(row.Class), scope: modelLoadScope(row.Scope)}
		by[k] += row.Bytes
	}
	out := make([]ModelLoadMemoryDemand, 0, len(by))
	for k, bytes := range by {
		out = append(out, ModelLoadMemoryDemand{Class: k.class, Scope: k.scope, Bytes: bytes})
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Scope != out[j].Scope {
			return out[i].Scope < out[j].Scope
		}
		return out[i].Class < out[j].Class
	})
	return out
}

func (p *ModelLoadProfile) memoryPlanByClassScopeDType() []ModelLoadMemoryDemand {
	if p == nil {
		return nil
	}
	type key struct {
		class string
		scope string
		dtype string
	}
	by := map[key]int64{}
	for _, row := range p.MemoryPlan {
		if row.Bytes <= 0 {
			continue
		}
		k := key{class: modelLoadClass(row.Class), scope: modelLoadScope(row.Scope), dtype: modelLoadDType(row.DType)}
		by[k] += row.Bytes
	}
	out := make([]ModelLoadMemoryDemand, 0, len(by))
	for k, bytes := range by {
		out = append(out, ModelLoadMemoryDemand{Class: k.class, Scope: k.scope, DType: k.dtype, Bytes: bytes})
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Scope != out[j].Scope {
			return out[i].Scope < out[j].Scope
		}
		if out[i].Class != out[j].Class {
			return out[i].Class < out[j].Class
		}
		return out[i].DType < out[j].DType
	})
	return out
}

func writeCapacityKnownGauge(b *strings.Builder, caps []ModelLoadMemoryCapacity, name, help string,
	known func(ModelLoadMemoryCapacity) bool) {
	writeHelpType(b, name, help, "gauge")
	for _, cap := range caps {
		v := 0
		if known(cap) {
			v = 1
		}
		fmt.Fprintf(b, "%s{scope=\"%s\"} %d\n", name, promQuote(cap.Scope), v)
	}
}

func (p *ModelLoadProfile) sortedMemoryCapacities() []ModelLoadMemoryCapacity {
	if p == nil {
		return nil
	}
	out := append([]ModelLoadMemoryCapacity(nil), p.MemoryCapacities...)
	for i := range out {
		out[i].Scope = modelLoadScope(out[i].Scope)
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Scope < out[j].Scope })
	return out
}

func modelLoadClass(class string) string {
	class = strings.TrimSpace(class)
	if class == "" {
		return "unknown"
	}
	return class
}

func modelLoadScope(scope string) string {
	scope = strings.TrimSpace(scope)
	if scope == "" {
		return "device"
	}
	return scope
}

func modelLoadDType(dtype string) string {
	dtype = strings.ToLower(strings.TrimSpace(dtype))
	if dtype == "" {
		return "unknown"
	}
	return dtype
}

func modelLoadPathClass(expert bool) string {
	if expert {
		return "expert"
	}
	return "dense"
}

func (s *Server) writeStartupMetrics(b *strings.Builder) {
	snap := s.startup.snapshot()

	writeHelpType(b, "fak_gateway_time_to_ready_seconds", "Total wall-clock from process start to the gateway becoming ready to serve (0 until ready).", "gauge")
	fmt.Fprintf(b, "fak_gateway_time_to_ready_seconds %s\n", promFloat(snap.timeToReady()))

	writeHelpType(b, "fak_gateway_ready_time_seconds", "Unix instant the gateway became ready to serve (0 until ready).", "gauge")
	ready := int64(0)
	if !snap.ready.IsZero() {
		ready = snap.ready.Unix()
	}
	fmt.Fprintf(b, "fak_gateway_ready_time_seconds %d\n", ready)

	writeHelpType(b, "fak_gateway_startup_phase_duration_seconds", "Wall-clock cost of each fak gateway boot phase (flag-parse, policy-load, planner-init, vdso-config, kernel-init, listener-bind, and model-load with --gguf).", "gauge")
	sums := map[string]float64{}
	provenance := map[string]string{}
	stage := map[string]string{}
	order := make([]string, 0, len(snap.phases))
	for _, ph := range snap.phases {
		if _, seen := sums[ph.Name]; !seen {
			order = append(order, ph.Name)
		}
		sums[ph.Name] += ph.Dur.Seconds()
		if ph.PostReady {
			stage[ph.Name] = "post-ready"
		} else {
			stage[ph.Name] = "gateway-boot"
		}
		if ph.Provenance == "" {
			provenance[ph.Name] = "measured"
		} else {
			provenance[ph.Name] = ph.Provenance
		}
	}
	for _, name := range order {
		v := sums[name]
		fmt.Fprintf(b, "fak_gateway_startup_phase_duration_seconds{phase=\"%s\"} %s\n", promQuote(name), promFloat(v))
	}
	writeHelpType(b, "fak_gateway_startup_phase_info", "Startup phase provenance: measured is directly timed by fak; observed is an external boundary visible to fak.", "gauge")
	for _, name := range order {
		fmt.Fprintf(b, "fak_gateway_startup_phase_info{phase=\"%s\",provenance=\"%s\",stage=\"%s\"} 1\n", promQuote(name), promQuote(provenance[name]), promQuote(stage[name]))
	}

	writeHelpType(b, "fak_gateway_startup_unaccounted_seconds", "Boot wall-clock not explained by any named startup phase (time_to_ready minus the sum of phase durations). Near-zero means startup is fully instrumented.", "gauge")
	fmt.Fprintf(b, "fak_gateway_startup_unaccounted_seconds %s\n", promFloat(snap.unaccountedSeconds()))
}

func (s *Server) writeModelLoadMetrics(b *strings.Builder) {
	p := s.modelLoadProfile()
	if p == nil {
		return
	}

	writeHelpType(b, "fak_model_load_info", "Static labels for the model loaded at boot: source path, loader mode, and the slowest (bottleneck) load phase.", "gauge")
	fmt.Fprintf(b, "fak_model_load_info{source=\"%s\",mode=\"%s\",bottleneck=\"%s\"} 1\n",
		promQuote(p.Source), promQuote(p.Mode), promQuote(p.Bottleneck))

	writeHelpType(b, "fak_model_load_duration_seconds", "Total wall-clock to load model weights at boot.", "gauge")
	fmt.Fprintf(b, "fak_model_load_duration_seconds %s\n", promFloat(p.TotalSeconds))
	writeHelpType(b, "fak_model_load_bytes", "Total bytes read/materialized while loading model weights at boot.", "gauge")
	fmt.Fprintf(b, "fak_model_load_bytes %d\n", p.Bytes)
	writeHelpType(b, "fak_model_load_tensors", "Number of tensors materialized while loading model weights at boot.", "gauge")
	fmt.Fprintf(b, "fak_model_load_tensors %d\n", p.Tensors)

	phases := p.sorted()
	writeHelpType(b, "fak_model_load_phase_duration_seconds", "Wall-clock cost of each model-weight load phase at boot.", "gauge")
	for _, ph := range phases {
		fmt.Fprintf(b, "fak_model_load_phase_duration_seconds{phase=\"%s\"} %s\n", promQuote(ph.Phase), promFloat(ph.Seconds))
	}
	writeHelpType(b, "fak_model_load_phase_bytes", "Bytes processed by each model-weight load phase at boot.", "gauge")
	for _, ph := range phases {
		fmt.Fprintf(b, "fak_model_load_phase_bytes{phase=\"%s\"} %d\n", promQuote(ph.Phase), ph.Bytes)
	}
	writeHelpType(b, "fak_model_load_phase_tensors", "Tensors processed by each model-weight load phase at boot.", "gauge")
	for _, ph := range phases {
		fmt.Fprintf(b, "fak_model_load_phase_tensors{phase=\"%s\"} %d\n", promQuote(ph.Phase), ph.Tensors)
	}

	if len(p.LoadPaths) > 0 {
		writeHelpType(b, "fak_model_load_path_tensors", "Tensors materialized at boot by GGUF quant type and expert/dense class, split by load path: resident (raw quant bytes, no dequant) vs dequant (f32 round-trip). A nonzero dequant row for a large expert quant type is the slow-load signal.", "gauge")
		for _, r := range p.LoadPaths {
			class := modelLoadPathClass(r.Expert)
			fmt.Fprintf(b, "fak_model_load_path_tensors{quant_type=\"%s\",class=\"%s\",path=\"resident\"} %d\n", promQuote(r.QuantType), class, r.ResidentTensors)
			fmt.Fprintf(b, "fak_model_load_path_tensors{quant_type=\"%s\",class=\"%s\",path=\"dequant\"} %d\n", promQuote(r.QuantType), class, r.DequantTensors)
		}
		writeHelpType(b, "fak_model_load_path_bytes", "On-disk bytes materialized at boot by GGUF quant type and expert/dense class, split by load path (resident raw bytes vs f32 dequant round-trip).", "gauge")
		for _, r := range p.LoadPaths {
			class := modelLoadPathClass(r.Expert)
			fmt.Fprintf(b, "fak_model_load_path_bytes{quant_type=\"%s\",class=\"%s\",path=\"resident\"} %d\n", promQuote(r.QuantType), class, r.ResidentBytes)
			fmt.Fprintf(b, "fak_model_load_path_bytes{quant_type=\"%s\",class=\"%s\",path=\"dequant\"} %d\n", promQuote(r.QuantType), class, r.DequantBytes)
		}
	}

	if rows := p.memoryPlanByClassScope(); len(rows) > 0 {
		writeHelpType(b, "fak_model_load_memory_plan_bytes", "Classed memory demand used to admit the boot-time model load, aggregated by memory class and scope.", "gauge")
		for _, row := range rows {
			fmt.Fprintf(b, "fak_model_load_memory_plan_bytes{class=\"%s\",scope=\"%s\"} %d\n",
				promQuote(row.Class), promQuote(row.Scope), row.Bytes)
		}
	}
	if rows := p.memoryPlanByClassScopeDType(); len(rows) > 0 {
		writeHelpType(b, "fak_model_load_memory_plan_dtype_bytes", "Classed memory demand used to admit the boot-time model load, aggregated by memory class, scope, and bounded dtype/storage label.", "gauge")
		for _, row := range rows {
			fmt.Fprintf(b, "fak_model_load_memory_plan_dtype_bytes{class=\"%s\",scope=\"%s\",dtype=\"%s\"} %d\n",
				promQuote(row.Class), promQuote(row.Scope), promQuote(row.DType), row.Bytes)
		}
	}
	if p.MemoryHeadroomRatio > 0 {
		writeHelpType(b, "fak_model_load_memory_headroom_ratio", "Fraction of reported capacity reserved by the boot-time model-load fit check for runtime headroom.", "gauge")
		fmt.Fprintf(b, "fak_model_load_memory_headroom_ratio %s\n", promFloat(p.MemoryHeadroomRatio))
	}
	if caps := p.sortedMemoryCapacities(); len(caps) > 0 {
		writeCapacityKnownGauge(b, caps,
			"fak_model_load_memory_capacity_known",
			"Whether the backend reported capacity for a memory scope used by the boot-time model-load fit check.",
			func(c ModelLoadMemoryCapacity) bool { return c.Known })
		writeCapacityKnownGauge(b, caps,
			"fak_model_load_memory_capacity_free_known",
			"Whether the backend reported current free bytes for a memory scope used by the boot-time model-load fit check.",
			func(c ModelLoadMemoryCapacity) bool { return c.Known && c.FreeKnown })
		writeHelpType(b, "fak_model_load_memory_capacity_bytes", "Reported backend capacity bytes for the boot-time model load. The free row is omitted when current free bytes are unknown.", "gauge")
		for _, cap := range caps {
			if !cap.Known {
				continue
			}
			fmt.Fprintf(b, "fak_model_load_memory_capacity_bytes{scope=\"%s\",kind=\"total\"} %d\n",
				promQuote(cap.Scope), cap.TotalBytes)
			if cap.FreeKnown {
				fmt.Fprintf(b, "fak_model_load_memory_capacity_bytes{scope=\"%s\",kind=\"free\"} %d\n",
					promQuote(cap.Scope), cap.FreeBytes)
			}
		}
	}
	if rows := modelLoadMemoryFitRows(p.MemoryPlan, p.MemoryCapacities, p.MemoryHeadroomRatio); len(rows) > 0 {
		writeHelpType(b, "fak_model_load_memory_fit_bytes", "Headroom-adjusted fit summary for the boot-time model load by scope. kind=want is planned bytes; kind=budget and kind=margin are omitted when capacity is unknown.", "gauge")
		for _, row := range rows {
			fmt.Fprintf(b, "fak_model_load_memory_fit_bytes{scope=\"%s\",kind=\"want\"} %d\n",
				promQuote(row.Scope), row.WantBytes)
			if !row.CapacityKnown {
				continue
			}
			fmt.Fprintf(b, "fak_model_load_memory_fit_bytes{scope=\"%s\",kind=\"budget\"} %d\n",
				promQuote(row.Scope), row.BudgetBytes)
			fmt.Fprintf(b, "fak_model_load_memory_fit_bytes{scope=\"%s\",kind=\"margin\"} %d\n",
				promQuote(row.Scope), row.MarginBytes)
		}
	}
}

type modelLoadLifecycle struct {
	LoadID         string
	RecordedUnixMS int64
	LoadSeconds    float64
	RequestOrdinal uint64
}

func (s *Server) captureModelLoadLifecycle() modelLoadLifecycle {
	if s == nil {
		return modelLoadLifecycle{}
	}
	s.modelLoadMu.Lock()
	defer s.modelLoadMu.Unlock()
	if s.modelLoad == nil {
		return modelLoadLifecycle{}
	}
	p := s.modelLoad
	p.requestOrdinal++
	return modelLoadLifecycle{
		LoadID:         p.LoadID,
		RecordedUnixMS: p.RecordedUnixMS,
		LoadSeconds:    p.TotalSeconds,
		RequestOrdinal: p.requestOrdinal,
	}
}
