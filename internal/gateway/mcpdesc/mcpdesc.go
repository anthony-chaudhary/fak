package mcpdesc

import "encoding/json"

const RemoteMaintenanceTool = "fak_remote_maintenance"

type MCPToolAnnotations struct {
	ReadOnly             *bool `json:"readOnly,omitempty"`
	Idempotent           *bool `json:"idempotent,omitempty"`
	Consequential        *bool `json:"consequential,omitempty"`
	Destructive          *bool `json:"destructive,omitempty"`
	ReadOnlyHint         bool  `json:"readOnlyHint,omitempty"`
	ReadOnlyHintSnake    bool  `json:"read_only_hint,omitempty"`
	IdempotentHint       bool  `json:"idempotentHint,omitempty"`
	IdempotentHintSnake  bool  `json:"idempotent_hint,omitempty"`
	DestructiveHint      bool  `json:"destructiveHint,omitempty"`
	DestructiveHintSnake bool  `json:"destructive_hint,omitempty"`
}

func (a *MCPToolAnnotations) ToMap() map[string]any {
	if a == nil {
		return nil
	}
	m := make(map[string]any)
	if a.ReadOnly != nil {
		m["readOnly"] = *a.ReadOnly
	}
	if a.Idempotent != nil {
		m["idempotent"] = *a.Idempotent
	}
	if a.Consequential != nil {
		m["consequential"] = *a.Consequential
	}
	if a.ReadOnlyHint {
		m["readOnlyHint"] = true
	}
	if a.ReadOnlyHintSnake {
		m["read_only_hint"] = true
	}
	if a.IdempotentHint {
		m["idempotentHint"] = true
	}
	if a.IdempotentHintSnake {
		m["idempotent_hint"] = true
	}
	if a.Destructive != nil {
		m["destructive"] = *a.Destructive
	}
	if a.DestructiveHint {
		m["destructiveHint"] = true
	}
	if a.DestructiveHintSnake {
		m["destructive_hint"] = true
	}
	return m
}

func boolPtr(b bool) *bool {
	return &b
}

func ReadOnlyToolAnnotations() *MCPToolAnnotations {
	return &MCPToolAnnotations{
		ReadOnly:            boolPtr(true),
		Idempotent:          boolPtr(true),
		Consequential:       boolPtr(false),
		ReadOnlyHint:        true,
		ReadOnlyHintSnake:   true,
		IdempotentHint:      true,
		IdempotentHintSnake: true,
	}
}

func MutatingToolAnnotations() *MCPToolAnnotations {
	return &MCPToolAnnotations{
		ReadOnly:      boolPtr(false),
		Consequential: boolPtr(true),
	}
}

func DestructiveToolAnnotations() *MCPToolAnnotations {
	return &MCPToolAnnotations{
		ReadOnly:             boolPtr(false),
		Consequential:        boolPtr(true),
		Destructive:          boolPtr(true),
		DestructiveHint:      true,
		DestructiveHintSnake: true,
	}
}

type MCPToolDescriptor struct {
	Name        string              `json:"name"`
	Description string              `json:"description,omitempty"`
	InputSchema json.RawMessage     `json:"inputSchema"`
	Annotations *MCPToolAnnotations `json:"annotations,omitempty"`
	Strict      bool                `json:"strict,omitempty"`
}

func (td MCPToolDescriptor) ToMap() map[string]any {
	m := map[string]any{
		"name":        td.Name,
		"description": td.Description,
		"inputSchema": td.InputSchema,
	}
	if td.Annotations != nil {
		m["annotations"] = td.Annotations.ToMap()
	}
	if td.Strict {
		m["strict"] = true
	}
	return m
}

var MemoryInputSchema = json.RawMessage(`{
  "type": "object",
  "properties": {
    "driver": {"type": "string", "description": "a built-in strategy name (see fak_memory_drivers); omit if you supply an inline query"},
    "query": {"type": "object", "description": "an inline authored memq Query: {intent, near_dup_threshold?, ops:[{kind, pred?, by?, desc?, k?, bytes?, reason?}]}. Ops: scan|filter|rank|limit|budget|dedup|render|tombstone|consolidate|reclassify|prune"},
    "intent": {"type": "string", "description": "the task intent (drives relevance ranking and default match terms)"},
    "k": {"type": "integer", "description": "limit (driver-specific; 0 = driver default)"},
    "budget": {"type": "integer", "description": "byte budget for the rendered/selected set (0 = unbounded)"},
    "image_dir": {"type": "string", "description": "run (not explain): path to a recall core image; omit for the in-memory demo corpus"},
    "apply": {"type": "boolean", "description": "run only: mutation request; true is refused until an act-bound lease can protect the effect. Default false = propose only"},
    "backend": {"type": "string", "description": "run only: recall source. \"\" (default) = recall image at image_dir else demo; \"codex\" = read the external Codex memories home as a READ-ONLY generated recall layer (every cell external/untrusted, gated — not an AGENTS.md replacement)"},
    "codex_home": {"type": "string", "description": "run only, backend=codex: the Codex memories home to read (default: $CODEX_HOME; never silently ~/.codex over MCP)"},
    "include_chronicle": {"type": "boolean", "description": "run only, backend=codex: also include the higher-risk screen-generated chronicle memories. Default false"}
  },
  "additionalProperties": false
}`)

var featureQueryInputSchema = json.RawMessage(`{
  "type": "object",
  "properties": {
    "root": {"type": "string", "description": "optional repo root; omitted means search upward for dos.toml from the server working directory"},
    "query": {"type": "string", "description": "non-empty intent to match against feature cards"},
    "plane": {"type": "string", "enum": ["dev", "live", "all"], "description": "which catalog plane to query; default all"},
    "limit": {"type": "integer", "description": "maximum result count; 0 or omitted uses the bounded feature-query default"},
    "all": {"type": "boolean", "description": "return every match; explicit opt-out from the default feature-query result cap"},
    "detail": {"type": "string", "description": "optional card name/detail_ref to fault schema, doc snippet, or memory explain plan for"}
  },
  "required": ["query"]
}`)

var capabilitiesInputSchema = json.RawMessage(`{
  "type": "object",
  "properties": {
    "root": {"type": "string", "description": "optional repo root; omitted means search upward for dos.toml from the server working directory"},
    "query": {"type": "string", "description": "optional intent to rank the toolbelt by; omitted lists every card in stable order"},
    "limit": {"type": "integer", "description": "maximum result count; 0 or omitted means no cap"}
  }
}`)

func StaticToolDescriptors() []map[string]any {
	schema := json.RawMessage(`{"type":"object","properties":{"tool":{"type":"string","description":"the logical tool name to route through the kernel"},"arguments":{"anyOf":[{"type":"object","additionalProperties":false},{"type":"string"}],"description":"the tool arguments: a JSON object, or a JSON-encoded string"},"read_only":{"type":"boolean","description":"hint that the tool is read-only/idempotent (enables vDSO dedup)"},"trace_id":{"type":"string","description":"optional session trace id; omitted means the gateway mints one and returns it"},"witness":{"type":"string","description":"optional external world-state token the call is reading at"}},"required":["tool"],"additionalProperties":false}`)
	tools := []map[string]any{
		MCPToolDescriptor{
			Name:        "fak_adjudicate",
			Description: "Adjudicate a proposed tool call through the fak kernel WITHOUT executing it. Returns verdict and a fak-adjudicate-receipt/1 receipt with outcome, duration, execution=not_executed, and kernel_decide provenance. Repaired arguments appear only for TRANSFORM. Use when client executes tools out-of-band.",
			InputSchema: schema,
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_syscall",
			Description: "Adjudicate AND execute a tool call through the fak kernel (dispatch to the registered engine + context-MMU result admission). Returns the verdict and the admitted result. Use when fak should run the tool.",
			InputSchema: schema,
			Annotations: MutatingToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        RemoteMaintenanceTool,
			Description: "Execute one operator-approved remote maintenance profile through the native kernel. The caller selects only profile_id and operation_digest; target, scope, command, leases, and expiry come from trusted operator context.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"profile_id":{"type":"string","minLength":1},"operation_digest":{"type":"string","pattern":"^[0-9a-f]{64}$"}},"required":["profile_id","operation_digest"],"additionalProperties":false}`),
			Annotations: MutatingToolAnnotations(),
			Strict:      true,
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_read",
			Description: "Read files; outcomes: executed_cold_read or verified_fresh_reuse. Keeps file_path/content/error and receipt {schema,outcome,bytes,duration_ns,witness,error?}; typed errors expose code/source. Prefer file_paths for batches.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"file_path":{"type":"string","description":"Path relative to working tree or absolute in a read root: working tree or discovered companion public fak checkout; otherwise path_escape."},"file_paths":{"type":"array","minItems":1,"items":{"type":"string","minLength":1},"description":"independent file paths to read in one call; preferred when reading more than one file"},"offset":{"type":"integer","description":"optional 1-based line number to start reading from"},"limit":{"type":"integer","description":"optional maximum number of lines to read"},"line_numbers":{"type":"boolean","description":"optional flag to prefix lines with 1-based line numbers (<line>: <content>)"},"trace_id":{"type":"string","description":"optional session trace id; omitted means the gateway mints one and returns it"},"witness":{"type":"string","description":"optional external world-state token (a git commit / blob hash) the read is taken at"}},"additionalProperties":false}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_admit",
			Description: "Admit out-of-band client tool RESULTS via the fak kernel's context-MMU quarantine + IFC source-stamp/per-trace taint ledger BEFORE context admission. Wire-proxied sessions are gated automatically. Poisoned/secret-shaped results return QUARANTINE with bytes paged out; the raised session taint high-water mark gates later egress. Prefer {items:[{tool,result},...]} for independent results; single {tool,result,trace_id} is unchanged. Each item crosses the safety floor independently, returning in request order; refusals never drop peers. Complements fak_adjudicate, arming the exfil floor when YOU run tools.",
			InputSchema: json.RawMessage(`{
  "type": "object",
  "properties": {
    "tool": {"type": "string", "description": "the tool name that produced this result (its source class keys the provenance taint)"},
    "result": {
      "anyOf": [{"type": "object", "additionalProperties": false}, {"type": "string"}],
      "description": "the tool result content: a JSON object, or a JSON-encoded string"
    },
	"items": {"type": "array", "minItems": 1, "description": "independent tool results to admit in one call", "items": {"type": "object", "properties": {"tool": {"type": "string"}, "result": {"anyOf": [{"type": "object", "additionalProperties": false}, {"type": "string"}], "description": "the tool result content: a JSON object, or a JSON-encoded string"}, "trace_id": {"type": "string"}, "witness": {"type": "string"}}, "required": ["tool"], "additionalProperties": false}},
    "trace_id": {"type": "string", "description": "the session trace this result belongs to (keys the IFC taint ledger)"},
    "witness": {"type": "string", "description": "optional external world-state token the result was read at"}
  },
  "additionalProperties": false
}`),
			Annotations: MutatingToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_changes",
			Description: "Drain the cross-agent 'what changed' feed of typed write Mutations and Revocations since {since:<cursor>} (0 = all retained), to re-plan or evict your cache after peers change or refute shared data. Returns events and next cursor.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"since":{"type":"integer","description":"the Seq cursor of the last event you saw (0 = from the start of the retained window)"}},"additionalProperties":false}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_revoke",
			Description: "Refute an external world-state witness (a git commit / blob hash / lease epoch) found poisoned or stale: every pooled tier-2 entry admitted under it is causally evicted fleet-wide, future re-admission under it is refused, and the eviction is broadcast on the change feed. Pass {witness: <token>}; returns the local eviction count and the new trust epoch.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"witness":{"type":"string","description":"the external world-state witness to refute"}},"required":["witness"],"additionalProperties":false}`),
			Annotations: MutatingToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_session_reset",
			Description: "Cooperatively reset a budget-drained served session from an MCP client. Pass {trace_id?, context_tokens?, messages?}; context_tokens is first debited against the session budget, then fak reuses the same --reset-on-budget carryover builder to mint a fresh continuation trace and seed_messages for a new model window. Returns reset=false when the session is not budget-drained or the host did not wire --reset-on-budget.",
			InputSchema: json.RawMessage(`{
  "type": "object",
  "properties": {
    "trace_id": {"type": "string", "description": "session trace id; omitted uses the gateway default trace when configured"},
    "context_tokens": {"type": "integer", "description": "optional provider/model context-token count to debit before checking the reset boundary"},
    "messages": {"type": "array", "items": {"type": "object", "additionalProperties": false}, "description": "optional transcript messages to distill into the fresh-window carryover seed"}
  },
  "additionalProperties": false
}`),
			Annotations: MutatingToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_context_change",
			Description: "Request a negative-only context mutation against a persisted recall core image. This route currently refuses writes until an act-bound lease can protect the effect. The intended tombstone preserves the original page row and CAS bytes for audit. Pass {image_dir, step, reason, requested_by?, digest?, witness?, action?}; action may be omitted, 'tombstone', or 'tombstone_page'.",
			InputSchema: json.RawMessage(`{
  "type": "object",
  "properties": {
    "image_dir": {"type": "string", "description": "path to the persisted recall core image directory"},
    "action": {"type": "string", "description": "optional; omit or use tombstone/tombstone_page"},
    "step": {"type": "integer", "description": "page step to suppress from future model-visible recall"},
    "digest": {"type": "string", "description": "optional CAS digest guard; mismatch refuses the request"},
    "reason": {"type": "string", "description": "why the page should be absent from future context"},
    "requested_by": {"type": "string", "description": "agent/operator identity requesting the tombstone"},
    "witness": {"type": "string", "description": "optional external witness supporting the request"}
  },
  "required": ["image_dir", "step", "reason"],
  "additionalProperties": false
}`),
			Annotations: MutatingToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_memory_drivers",
			Description: "List built-in memory STRATEGIES (recall/render/clean/compact/dream): composable memq query plans, not hardcoded functions (scan|filter|rank|limit|budget|render|tombstone|consolidate|reclassify|prune). Returns driver names, docs, compiled plans to inspect or author pipelines.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{},"additionalProperties":false}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_memory_explain",
			Description: "EXPLAIN a memory query plan WITHOUT execution: each step, effects, and durable mutations (proposal-only). Pass {driver} for a built-in or {query} for an inline authored memq Query ({intent, ops:[{kind,...}]}).",
			InputSchema: MemoryInputSchema,
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_memory_run",
			Description: "RUN a memory query against a backend: pick a built-in {driver} or supply an inline {query}; parameterize with {intent,k,budget}; point at a recall core image with {image_dir} (default: an in-memory demo corpus). Effects remain PROPOSED. {apply:true} is refused until an act-bound lease can protect the mutation. Sealed spans are never rendered (the trust gate); consolidate/reclassify never persist this rung. Returns the per-step trace, the rendered set, proposed effects, refusals, and stats.",
			InputSchema: MemoryInputSchema,
			Annotations: MutatingToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_tools_search",
			Description: "Search and retrieve tool schemas with progressive disclosure. Filter tools by query, or look up an exact tool schema by tool/name; detail_level selects 'name', 'description', 'compact', or 'full' schemas.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"query":{"type":"string","description":"optional filter string; matches tools whose name or description contains this substring (case-insensitive)"},"tool":{"type":"string","description":"optional exact tool name for single-tool schema lookup"},"name":{"type":"string","description":"optional alias for tool name"},"detail_level":{"type":"string","enum":["name","description","compact","full"],"description":"level of detail to return: 'name' = just tool names, 'description' = names + descriptions, 'compact' = concise description + condensed inputSchema, 'full' = complete schemas including inputSchema"},"limit":{"type":"integer","description":"maximum number of tool descriptors to return (0 or omitted means no limit)"}},"additionalProperties":false}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_feature_query",
			Description: "Query fak's unified self-feature catalog: dev facts, live MCP tools, memory drivers, and capability cards. Returns lightweight FeatureCards with guarded request shapes; pass detail to fault only one selected schema, doc snippet, or memory explain plan.",
			InputSchema: featureQueryInputSchema,
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_capabilities",
			Description: "The task-scoped toolbelt: memory drivers (memq recall/render/clean/compact/dream), the fak index * self-index verbs, and the kernel shared-path verbs (fak_changes, dos_arbitrate), ranked by an optional intent, each with the exact call to make (a memory-driver card carries a ready fak_memory_run call). Narrower and memory-forward compared to fak_feature_query.",
			InputSchema: capabilitiesInputSchema,
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "view_image",
			Description: "Inspect an image file or visual artifact when the active model supports multimodal vision inputs. Omitted from tool declarations when model vision is unsupported.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"path":{"type":"string","description":"path to the image file to inspect"}},"required":["path"],"additionalProperties":false}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_arch_check",
			Description: "Preflight architectural validity: check whether Go package imports violate layered DAG tiers or primitive leaf constraints in <50ms.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"package":{"type":"string","description":"repo-relative package path, e.g. internal/agentquery"},"mine":{"type":"boolean","description":"check only packages touched by uncommitted or staged changes"}},"additionalProperties":false}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_hil_probe",
			Description: "Probe and report physical hardware accelerator capabilities (Metal, CUDA, ROCm, Vulkan, CPU SIMD, unified memory, total memory) on the current host.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{},"additionalProperties":false}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_hil_microdose",
			Description: "Execute sub-second (<100ms) physical silicon micro-dose probes (liveness, compute_gemm, compute_gemv, bandwidth, numeric_parity) to verify real hardware acceleration and performance receipts.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"kinds":{"type":"array","items":{"type":"string"},"description":"optional micro-dose probe kinds to execute (liveness, compute_gemm, compute_gemv, bandwidth, numeric_parity)"}},"additionalProperties":false}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_hil_audit_comparison",
			Description: "Audit a head-to-head performance comparison against fak's hardware discipline. Enforces that both candidate and baseline are measured on physical silicon; gates software simulations as EARLY_INDICATOR_ONLY.",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"headline":{"type":"string","description":"optional headline or comparison title"},"candidate":{"type":"object","description":"candidate performance arm"},"baseline":{"type":"object","description":"baseline performance arm"},"lower_is_better":{"type":"boolean","description":"optional flag indicating lower values represent better performance"}},"required":["candidate","baseline"],"additionalProperties":false}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
	}
	return append(tools, ContextIntrospectionToolDescriptors()...)
}

func ContextIntrospectionToolDescriptors() []map[string]any {
	return []map[string]any{
		MCPToolDescriptor{
			Name:        "fak_context_value",
			Description: "Inspect managed-context pressure for a session. Returns observed token headroom and growth, a turn/compaction forecast, lifecycle volumes, and step_advice (any | bounded | checkpoint | rebuild | unknown). Read-only; optional trace_id defaults to the current guarded session.",
			InputSchema: json.RawMessage(`{
  "type": "object",
  "properties": {
    "trace_id": {"type": "string", "description": "session trace id; omitted uses the gateway default trace when configured (your own session under fak guard)"}
  },
  "additionalProperties": false
}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_context_restore",
			Description: "Restore dropped context by content-addressed sha256 id. Returns verbatim stashed bytes plus orientation; optional trace_id defaults to the current guarded session, and image_dir may page a recall-image digest. Read-only and trust-gated: sealed or tombstoned spans are refused, while unknown or evicted ids return a miss.",
			InputSchema: json.RawMessage(`{
  "type": "object",
  "required": ["id"],
  "properties": {
    "id": {"type": "string", "description": "the content-address handle (sha256 hex) a compaction tombstone embedded as id=<hex>, or a recall page digest"},
    "trace_id": {"type": "string", "description": "session trace id; omitted uses the gateway default trace (your own session under fak guard)"},
    "image_dir": {"type": "string", "description": "optional persisted recall core image dir; when the compaction stash misses the id, a recall page at that digest is paged back in under the image's trust gate"},
    "offset": {"type": "integer", "description": "optional byte offset to start retrieval from"},
    "limit": {"type": "integer", "description": "optional maximum number of bytes to retrieve"},
    "range": {"type": "string", "description": "optional byte range to retrieve (e.g. '0-100' or 'bytes=0-100')"}
  },
  "additionalProperties": false
}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_context_spans",
			Description: "List dropped context spans available to fak_context_restore. Returns safe metadata (id, excerpt, bytes, evidence edges, suppression, restorable) without content or paging; sealed or tombstoned spans remain listed but not restorable. Optional trace_id defaults to the current guarded session; unknown traces return Count 0.",
			InputSchema: json.RawMessage(`{
  "type": "object",
  "properties": {
    "trace_id": {"type": "string", "description": "session trace id; omitted uses the gateway default trace (your own session under fak guard)"}
  },
  "additionalProperties": false
}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
		MCPToolDescriptor{
			Name:        "fak_resume_history",
			Description: "Inspect the current session's durable resume and heal history. Returns attempts, closed resume_state, retry block and reason, earned budget, operator settlement, and next hint; no history is explicit and unresolved ledgers fail closed. Read-only and advice-only. Optional session, ledger, and max_attempts default from the guarded fleet environment.",
			InputSchema: json.RawMessage(`{
  "type": "object",
  "properties": {
    "session": {"type": "string", "description": "session id to observe; omitted resolves $CLAUDE_SESSION_ID, then the gateway default trace (your own session under fak guard)"},
    "ledger": {"type": "string", "description": "explicit resume ledger path; omitted resolves the fleet default from the environment ($FLEET_REG_DIR, then the Fleet registry conventions)"},
    "max_attempts": {"type": "integer", "description": "give-up cap; omitted or <= 0 uses the progress-earned budget"}
  },
  "additionalProperties": false
}`),
			Annotations: ReadOnlyToolAnnotations(),
		}.ToMap(),
	}
}
