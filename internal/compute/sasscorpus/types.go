package sasscorpus

const (
	ManifestSchema    = "fak.sass-corpus-manifest/1"
	KernelSchema      = "fak.sass-corpus/1"
	ClimbPairSchema   = "fak.sass-climb-pairs/1"
	LoweringSchema    = "fak.ptx-sass-lowering/1"
	MicroarchSchema   = "fak.gpu-microarch-abi/1"
	CrossVendorSchema = "fak.cross-vendor-isa/1"
)

type ManifestFileEntry struct {
	File        string `json:"file"`
	Schema      string `json:"schema"`
	Axis        string `json:"axis"`
	RecordCount int    `json:"record_count"`
	SHA256      string `json:"sha256"`
	Bytes       int    `json:"bytes"`
}

type CorpusManifest struct {
	Schema                  string              `json:"schema"`
	Version                 int                 `json:"version"`
	GeneratedAt             string              `json:"generated_at"`
	BaselineCommit          string              `json:"baseline_commit"`
	BaselineStructuredCount int                 `json:"baseline_structured_count"`
	TotalRecords            int                 `json:"total_records"`
	ExpansionFactor         float64             `json:"expansion_factor"`
	ProvenanceVocab         []string            `json:"provenance_vocab"`
	DisasmStatusVocab       []string            `json:"disasm_status_vocab"`
	PendingCaptureQueues    []string            `json:"pending_capture_queues"`
	Files                   []ManifestFileEntry `json:"files"`
}

type KernelRecord struct {
	Schema           string         `json:"schema"`
	ID               string         `json:"id"`
	Backend          string         `json:"backend"`
	KernelName       string         `json:"kernel_name"`
	SymbolMangled    string         `json:"symbol_mangled,omitempty"`
	SourceFile       string         `json:"source_file"`
	SourceLine       int            `json:"source_line"`
	OpFamily         string         `json:"op_family"`
	ArchFloor        string         `json:"arch_floor"`
	Launch           map[string]any `json:"launch"`
	SASSOrISAMix     []string       `json:"sass_or_isa_mix"`
	MemoryPattern    string         `json:"memory_pattern"`
	Hazards          []string       `json:"hazards,omitempty"`
	Notes            string         `json:"notes,omitempty"`
	ProvenanceTag    string         `json:"provenance_tag"`
	SASSDisasmStatus string         `json:"sass_disasm_status"`
	CaptureTicket    string         `json:"capture_ticket,omitempty"`
	SourceRef        string         `json:"source_ref"`
}

type ClimbPairRecord struct {
	Schema         string   `json:"schema"`
	ID             string   `json:"id"`
	OpFamily       string   `json:"op_family"`
	KernelBefore   string   `json:"kernel_before"`
	KernelAfter    string   `json:"kernel_after"`
	Backend        string   `json:"backend"`
	TargetArch     string   `json:"target_arch"`
	RootCausePipe  string   `json:"root_cause_pipe"`
	BeforeSASSOrIR []string `json:"before_sass_or_ir"`
	AfterSASSOrIR  []string `json:"after_sass_or_ir"`
	BeforeMetric   string   `json:"before_metric"`
	AfterMetric    string   `json:"after_metric"`
	SpeedupNote    string   `json:"speedup_note"`
	FixSummary     string   `json:"fix_summary"`
	BitExactSafe   bool     `json:"bit_exact_safe"`
	ProvenanceTag  string   `json:"provenance_tag"`
	LessonOrCommit string   `json:"lesson_or_commit"`
	SourceRef      string   `json:"source_ref"`
}

type LoweringRuleRecord struct {
	Schema           string   `json:"schema"`
	ID               string   `json:"id"`
	Category         string   `json:"category"`
	ConstructName    string   `json:"construct_name"`
	CUDAOrPTXPattern string   `json:"cuda_or_ptx_pattern"`
	PreferredSASS    []string `json:"preferred_sass"`
	AntiPatternSASS  []string `json:"antipattern_sass,omitempty"`
	TargetPipe       string   `json:"target_pipe"`
	SMArches         []string `json:"sm_arches"`
	RateImpact       string   `json:"rate_impact"`
	DiagnosisSignal  string   `json:"diagnosis_signal"`
	FixPattern       string   `json:"fix_pattern"`
	BitExactSafe     bool     `json:"bit_exact_safe"`
	FakExampleRef    string   `json:"fak_example_ref"`
	ProvenanceTag    string   `json:"provenance_tag"`
	SourceRef        string   `json:"source_ref"`
}

type MicroarchRecord struct {
	Schema        string             `json:"schema"`
	ID            string             `json:"id"`
	RecordType    string             `json:"record_type"`
	Name          string             `json:"name"`
	ArchOrScope   string             `json:"arch_or_scope"`
	NumericFields map[string]float64 `json:"numeric_fields,omitempty"`
	StringFields  map[string]string  `json:"string_fields,omitempty"`
	Summary       string             `json:"summary"`
	ProvenanceTag string             `json:"provenance_tag"`
	CaptureTicket string             `json:"capture_ticket,omitempty"`
	SourceRef     string             `json:"source_ref"`
}

type CrossVendorRecord struct {
	Schema        string             `json:"schema"`
	ID            string             `json:"id"`
	RecordType    string             `json:"record_type"`
	Concept       string             `json:"concept"`
	BackendScope  string             `json:"backend_scope"`
	Mappings      map[string]string  `json:"mappings,omitempty"`
	NumericFields map[string]float64 `json:"numeric_fields,omitempty"`
	Caveats       string             `json:"caveats,omitempty"`
	Summary       string             `json:"summary"`
	ProvenanceTag string             `json:"provenance_tag"`
	CaptureTicket string             `json:"capture_ticket,omitempty"`
	SourceRef     string             `json:"source_ref"`
}

type Corpus struct {
	Manifest    CorpusManifest
	Kernels     []KernelRecord
	Climbs      []ClimbPairRecord
	Lowering    []LoweringRuleRecord
	Microarch   []MicroarchRecord
	CrossVendor []CrossVendorRecord
	RawFiles    map[string][]byte
}

type Summary struct {
	Schema            string         `json:"schema"`
	TotalRecords      int            `json:"total_records"`
	BaselineRecords   int            `json:"baseline_records"`
	ExpansionFactor   float64        `json:"expansion_factor"`
	AxisCounts        map[string]int `json:"axis_counts"`
	BackendCounts     map[string]int `json:"backend_counts"`
	ProvenanceCounts  map[string]int `json:"provenance_counts"`
	HWPendingCaptures int            `json:"hw_pending_captures"`
	CaptureTickets    []string       `json:"capture_tickets"`
}

type QueryOptions struct {
	Term       string
	Axis       string
	Backend    string
	Provenance string
	Limit      int
}

type QueryMatch struct {
	Axis           string `json:"axis"`
	Schema         string `json:"schema"`
	ID             string `json:"id"`
	Title          string `json:"title"`
	BackendOrScope string `json:"backend_or_scope"`
	ProvenanceTag  string `json:"provenance_tag"`
	SourceRef      string `json:"source_ref"`
	Detail         string `json:"detail"`
}

type QueryResult struct {
	Query     QueryOptions `json:"query"`
	TotalHits int          `json:"total_hits"`
	Returned  int          `json:"returned"`
	Matches   []QueryMatch `json:"matches"`
}

type ValidationIssue struct {
	Rule   string `json:"rule"`
	Detail string `json:"detail"`
}
