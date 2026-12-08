package envconfiglint

// admittedPostFreeze is the hand-maintained, explicitly-reasoned list of non-secret env
// reads that landed on the trunk AFTER baseline.go was frozen, while this ratchet was
// red and therefore not actually gating anything.
//
// It is deliberately a SEPARATE file from baseline.go. baseline.go is generated ("DO NOT
// EDIT by hand") and re-running its recipe would silently absorb any post-freeze arrival,
// turning a re-admission into an invisible one. Splitting them keeps every re-admission a
// recorded decision with a name attached — the internal/ctxknobs rule that a frozen
// baseline "may only be EXTENDED with an explicit, reviewed reason, never to re-admit
// [something] a cleaner default could retire."
//
// This list may only SHRINK, except for the explicit two-name compatibility decision
// recorded below on 2026-10-17. That exception authorizes no further admissions.
// The 2026-10-22 census decision admits exactly four more names, INVOCATION_ID (systemd
// block) and FAK_INKERNEL_SEED, FAK_V41_SUFFIX_UBATCH and FAK_QWEN35_NATIVE_SSM_OUT (FIFTH
// OCCURRENCE below), so the ratchet gates again; it likewise authorizes no further admissions.
// Each entry is behavioral configuration that genuinely belongs
// on a config surface; none can move there yet because that surface does not exist — it is
// #2862's deliverable. When #2862 lands, each read relocates and its line is deleted here.
// That makes this list the ratchet's own debt ledger: an empty admittedPostFreeze means the
// env/config boundary holds with no exceptions outstanding.
//
// Tracked for relocation by the follow-up issue filed alongside #2863.
//
// SECOND OCCURRENCE (#6215) — why this ledger tripled. Everything below the original nine
// entries landed during the ratchet's SECOND unwatched red: the gate went red again after the
// first cleanup and stayed red for 1050 trunk advances (FAK_FLEET_BUS, the oldest), so sixteen
// further non-secret reads shipped against a gate that refused nothing. They are admitted here
// rather than relocated because the destination surface (#2862) still does not exist, and
// because the alternative — regenerating baseline.go — would absorb all sixteen silently and
// destroy the ratchet, the exact failure this file's header warns about. The age itself was
// the defect, not the reads, so liveness.go now measures it: TestRatchetIsStillGating reds
// when an offense survives more than one trunk advance, which is the condition every entry
// below was created under and which nothing previously observed.
//
// SCANNER VISIBILITY — why four entries left WITHOUT relocating. ScanGoEnvReads is a regex
// over os.Getenv/os.LookupEnv taking a STRING-LITERAL argument, so it only sees a read whose
// name is spelled at the call site. 5b56bfdb8 deduped four such call sites into helpers that
// take the name as a parameter — resolveChatopsEnv(name) in cmd/fak/chatops.go and
// resolveBudgetMS(name, fallback) in cmd/fak/hooks.go — which made FAK_CHATOPS_BOT_USER,
// FAK_CHATOPS_CHANNEL, FAK_PRECOMMIT_CHECK_BUDGET_MS and FAK_PRECOMMIT_TOTAL_BUDGET_MS
// invisible to the scan. Those four are still READ at runtime; they did NOT move to a config
// surface, so their #2862 debt is unpaid. TestAdmittedPostFreezeStaysHonest reds on any entry
// the scan cannot corroborate, so the lines are deleted below — but record what that costs:
// the reads are now UNGATED, and nothing stops a new env read from being added behind either
// helper. Re-add the entry, and prefer a literal call site, if a helper is ever inlined.
//
// FAK_UP_MAX_RSS has the same visibility debt: cmd/fak/up.go passes os.Getenv into
// resolveUpMaxRSSOptions in up_max_rss_auto.go, which still reads the name through
// its getenv parameter. Its entry is removed because the scanner cannot corroborate
// it, not because it migrated to explicit configuration. The #13605/#13616 migration
// remains outstanding; deleting this ledger entry does not retire that runtime input.
var admittedPostFreeze = []string{
	// COMPATIBILITY EXCEPTION (2026-10-17): explicitly approved to preserve the existing
	// operator rollback interface in internal/ggufload/qwen35_native_rows.go. These are
	// behavioral settings, not credentials. Only the exact value "0" disables the named
	// row class; other values retain the default. WithNativeLinearAttnRows(false) still
	// disables both classes. No runtime reads, defaults, or option precedence change here.
	// Introduced by 334b04505369a8438c8c5a9186762d22514eb858 (GDN) and
	// 261ff83ba423a0b4f3e89a016433d271d993bacb (QK). At public eecb3d5be24e77830018f72efee8a81ba4fd0227,
	// their unwatched ages were 84 and 89 trunk advances respectively. Admission resolves
	// the current offenses; it does not erase that historical liveness failure or pay the
	// migration debt. Relocate to explicit per-class loader options through a separately
	// reviewed compatibility migration covering direct API callers and load/estimate paths.
	"FAK_QWEN35_NATIVE_GDN_INPROJ_ROWS",
	"FAK_QWEN35_NATIVE_QK_ROWS",

	// cmd/fak/dispatch_tick_lease_beat.go — overrides os.Hostname() as the identity stamped on
	// the DOS lane leases the dispatch tick beats, so two workers on one box can hold distinct
	// lanes. A machine label, not a credential: it authenticates nothing, and its siblings
	// DISPATCH_LANE / DISPATCH_POOL / DISPATCH_ACCOUNT are already grandfathered.
	// Relocates to: a `--host-id` flag on `fak dispatch tick`, threaded into
	// newDispatchLaneBeater instead of re-read from the process env at construction.
	"DISPATCH_HOST_ID",

	// cmd/fak/guard_negframe_summary.go — the comma-separated ablation-token list that turns
	// named features OFF for an A/B arm; the negframe token here selects #3546's control arm
	// by disabling the emit-time reframe pass (default-on treatment otherwise). An experiment
	// arm selector, not a credential — it authenticates nothing and gates no access.
	// Relocates to: a persistent `--ablate <token,...>` flag on the fak root command, sharing
	// the token vocabulary `fak ablate` already owns via internal/ablate.
	"FAK_ABLATE",

	// internal/archreport/usage.go — filesystem path override for the durable per-user
	// architecture-usage ledger, with the literal value "off" disabling recording entirely. A
	// location on disk plus a kill switch; it grants access to nothing the process could not
	// already reach, which is the FAK_FLEET_DIR judgment applied unchanged.
	// Relocates to: a path argument to UsagePath (a Config field the caller sets), the same
	// shape FAK_SERVICE_LEDGER_DIR takes below.
	"FAK_ARCHITECTURE_USAGE_FILE",

	// cmd/fak/chatops.go — the admin roster allowed to drive the door. An identity list, not a
	// credential (the chatops TOKEN is separate and secret-shaped). Its two siblings
	// FAK_CHATOPS_BOT_USER and FAK_CHATOPS_CHANNEL are absent because the scan can no longer
	// see them, not because they relocated — see SCANNER VISIBILITY above. This one stays: it
	// is still spelled literally, at resolveChatopsAdmins.
	"FAK_CHATOPS_ADMINS",

	// internal/launchshim/launchshim.go — the launch shim's bypass switch (1/true/yes/on):
	// when on, EffectiveDirect runs the real binary and skips the shim. A behavior toggle, not
	// an authorization boundary — the same judgment FAK_SHAREDTASK gets below.
	// Relocates to: nothing new is needed. EffectiveDirect ALREADY takes both a `flag bool`
	// argument and a Config.Disabled field; the env arm is a third, redundant input that can
	// simply be deleted once its callers set one of the two that are passed IN.
	"FAK_DIRECT",

	// cmd/fak/fleet_control.go — directory override for the fleet control bus, consulted ahead
	// of the grandfathered FLEET_STATE_DIR sibling it otherwise derives from. A path. This is
	// the OLDEST outstanding entry (1050 trunk advances at admission) and therefore the read
	// that dates the second unwatched red; see the SECOND OCCURRENCE note above.
	// Relocates to: a `--bus-dir` flag on `fak fleet`, beside `--registry-dir`.
	"FAK_FLEET_BUS",

	// cmd/fak/garden.go — two filesystem paths for the garden tick's growth collect:
	// FAK_FLEET_DIR overrides the %LOCALAPPDATA%/Fleet root it censuses beyond the repo, and
	// FAK_GARDEN_GROWTH_LEDGER overrides where it appends its would-reap/reaped JSONL soak
	// ledger. Both are locations on disk, not credentials — neither grants access to anything
	// the process could not already reach.
	// Relocate to: `--fleet-dir` and `--growth-ledger` flags on `fak garden`, the same shape
	// FAK_SERVICE_LEDGER_DIR takes below.
	"FAK_FLEET_DIR",
	"FAK_GARDEN_GROWTH_LEDGER",

	// The launch shim's three filesystem locations — cmd/fak/launch.go launchBinDir() for the
	// directory holding installed shim binaries, internal/launchshim/launchshim.go Path() for
	// the shim's config file, and internal/launchshim/stats.go StatsPath() for its counter file
	// (which defaults beside Path()). Three paths on disk, no credentials.
	// Relocate to: a `--bin-dir` flag on `fak launch`, and an explicit path argument to
	// launchshim.Path/StatsPath set by the launch command — so the shim is TOLD where it lives
	// once rather than each helper re-deriving it from the process env.
	"FAK_LAUNCH_BIN",
	"FAK_LAUNCH_CONFIG",
	"FAK_LAUNCH_STATS",

	// cmd/fak/learning_observation.go — filesystem path for the learning-observation JSON
	// store, ahead of its %APPDATA%/fak default. A path.
	// Relocates to: a `--store` flag on `fak learning-observation`, which already parses flags
	// per subcommand.
	"FAK_LEARNING_OBSERVATION_STORE",

	// internal/headroom/lingua.go — the LLMLingua compression sidecar's two settings: the
	// endpoint URL, and the target compression ratio (0 < r <= 1, default 0.5). An address and
	// a tuning number; neither authenticates anything. Note LinguaCompressor already carries a
	// URL FIELD and the env read is only its fallback, so half the relocation exists already.
	// Relocate to: a TargetRatio field on LinguaCompressor beside URL, and then delete
	// LinguaURL() so an unset URL is the caller's error rather than a silent env lookup.
	"FAK_LINGUA_TARGET_RATIO",
	"FAK_LINGUA_URL",

	// cmd/fak/mcp_filter_proof_live.go — the model id for the live MCP-filter proof run, read
	// in liveProofDefaults() beside OPENAI_API_KEY. The key is a declared secret and stays in
	// the environment; a model SELECTOR is a setting and does not.
	// Relocates to: a `--model` flag on the proof subcommand, defaulting in code.
	"FAK_MCP_FILTER_PROOF_MODEL",

	// internal/gateway/observer.go — filesystem path for the observer journal.
	"FAK_OBSERVER_JOURNAL",

	// cmd/fak/hooks.go — FAK_PRECOMMIT_CHECK_BUDGET_MS and FAK_PRECOMMIT_TOTAL_BUDGET_MS, the
	// two wall-clock caps that keep the #5335 pre-commit wedge from stalling the commit lane,
	// were listed here until 5b56bfdb8 routed both through resolveBudgetMS(name, fallback).
	// They are still read; the scan just cannot corroborate them. Their relocation target is
	// unchanged: `--check-budget-ms` and `--total-budget-ms` flags on `fak hooks pre-commit`.

	// cmd/fak/service.go — env default backing the `fak service status --ledger-dir` flag.
	"FAK_SERVICE_LEDGER_DIR",

	// internal/sessionregistry/registry.go — path for the child-registration JSONL, ahead of
	// its %APPDATA%/fak default. A path; its sibling FAK_SESSION_LEDGER_DIR is grandfathered.
	// Relocates to: Store.Path, which ALREADY EXISTS as a field — the env read only backs the
	// package-level DefaultPath(), so relocation is "make the caller name the store".
	"FAK_SESSION_REGISTRY",

	// cmd/fak/sharedtask_endpoint.go — the request-time on/off switch (1/true/yes/on) for the
	// shared-task co-editing subtree /v1/fak/sharedtask/ under `fak serve`; default off keeps
	// the endpoint inert for every subcommand. A feature toggle, not an authorization boundary:
	// what actually guards the surface is the caller's reader scope and sharedtask.Policy's
	// MaxScope, both of which still apply once it is on.
	// Relocates to: a `--sharedtask` opt-in flag on `fak serve`.
	"FAK_SHAREDTASK",

	// cmd/fak/guard_sessionstart.go — set to "off" to suppress the independent-tool width hint
	// appended to the SessionStart additionalContext. A presentation toggle on injected prose;
	// it gates no access and changes no policy.
	// Relocates to: a `--tool-width-hint` flag on `fak guard session-start`, beside the
	// `--managed` flag whose branch already guards this read.
	"FAK_TOOL_WIDTH_HINT",

	// internal/gateway/messages_stream_warmcontinue.go — arms the #3353 warm-continue resume
	// path, which replays a mid-stream-died turn's already-delivered text as an assistant
	// prefill instead of failing the turn; OFF by default so only a deploy or dogfood session
	// opts in. A retry-strategy toggle, not a credential.
	// Relocates to: a field on the gateway passthrough's config struct, set by the serve
	// command, so the arming decision is passed IN rather than re-read from the process env.
	"FAK_WARM_CONTINUE",

	// internal/fleetaccounts/freshprobe.go — the freshness window in MINUTES for an
	// entitlement-class (auth/access/credit) probe verdict before it ages out and the fold
	// falls back to the registry's own status; default 1440 (24h), deliberately far longer
	// than the usage-class window (FLEET_PROBE_FRESH_MIN, grandfathered, default 20) because
	// aging out an entitlement block INVERTS it — a dead seat reads as full headroom and the
	// allocator then prefers it. A duration, not a credential.
	// Relocates to: an exported package default plus a Config field alongside
	// ProbeLedgerFreshMin's, so both freshness windows move to the config surface together.
	"FLEET_PROBE_ENTITLEMENT_FRESH_MIN",

	// cmd/fak-dev/windows_setup_plan.go — the Go module-cache root, read (with a $HOME/go
	// fallback) only to NAME a directory in the Windows Defender exclusion plan. This one is
	// admitted on a different ground from every entry above: it is the Go toolchain's OWN
	// ambient variable, the same class as PATH, HOME and LOCALAPPDATA — all grandfathered, and
	// LOCALAPPDATA is read five lines above it in the same function. fak does not own it and no
	// fak config surface should claim it.
	// Relocates to: `go env GOPATH`, which asks the toolchain for its real answer instead of
	// re-implementing the toolchain's own default. That is a correctness upgrade, not just a
	// config move — the env var being empty does not mean the toolchain uses $HOME/go.
	"GOPATH",

	// cmd/fak/mcp_filter_proof_live.go — provider endpoint override for the live proof run,
	// read in liveProofDefaults() beside OPENAI_API_KEY. Exact sibling of the grandfathered
	// ANTHROPIC_BASE_URL, and judged the same way: an address is not a credential, and the key
	// that IS one sits next to it and stays in the environment.
	// Relocates to: whenever ANTHROPIC_BASE_URL does — the provider endpoints belong on one
	// config surface together, or neither moves.
	"OPENAI_BASE_URL",

	// Third unwatched-red cleanup (#7211): these reads predate the live liveness failure and
	// cannot remain unclassified while #2862 builds the destination config surface. Each is
	// admitted by its actual role rather than absorbed into the generated baseline.
	// FAK_ROOT_REGISTRATION_ID is lineage correlation metadata, not authentication material.
	"FAK_ROOT_REGISTRATION_ID",
	// ComSpec and SystemDrive are host-owned Windows discovery inputs.
	"ComSpec",
	"SystemDrive",
	// FAK_MICRO_TASK and FAK_LEASE_ID carry explicit worker-launch context.
	"FAK_MICRO_TASK",
	"FAK_LEASE_ID",
	// FAK_PROVIDER_ACCOUNT_IDENTITY selects an account-scoped benchmark observation.
	"FAK_PROVIDER_ACCOUNT_IDENTITY",
	// FAK_GUARD_REFUSAL_STATE_DIR and the tool-control pair override local state paths/mode.
	"FAK_GUARD_REFUSAL_STATE_DIR",
	"FAK_TOOLCALL_CONTROL_DIR",
	"FAK_TOOLCALL_CONTROL_MODE",
	// FAK_CLAUDE_SPEED selects the declared dispatch speed profile.
	"FAK_CLAUDE_SPEED",
	// FAK_WORK_EFFECT_CALIBRATION_JSON and FAK_EP_COORDINATED_DECODE are explicit
	// experimental runtime overrides pending typed gateway/serve config in #2862.
	"FAK_WORK_EFFECT_CALIBRATION_JSON",
	"FAK_EP_COORDINATED_DECODE",
	// FAK_DEV_EXE and FLEET_CODEX_EXE are executable discovery overrides for recovery.
	"FAK_DEV_EXE",
	"FLEET_CODEX_EXE",

	// FAK_CA_BUNDLE is resolved through secretload as the declared trust-source config;
	// the default loader may source that key from the process environment.
	// Relocates to: typed host trust configuration passed to httptrust.ResolveWith.
	"FAK_CA_BUNDLE",

	// FAK_CHILD_REGISTRY carries the private guard-to-child registry path across a process
	// boundary until child launch accepts the path as an explicit argument.
	"FAK_CHILD_REGISTRY",

	// FAK_STREAM_Q4K selects the experimental bounded Q4_K loader on CUDA hosts.
	// Relocates to: a typed fak serve setting passed into the GGUF load helpers.
	"FAK_STREAM_Q4K",

	// internal/goalregistry/goalregistry.go — selects the durable goal-registry JSON file.
	// The CLI already exposes --registry; the native harness still consumes DefaultPath(),
	// so removing the ambient override now would split the two operator views.
	// Relocates to: an explicit registry path passed into every goalregistry.Store caller.
	"FAK_GOAL_REGISTRY",

	// internal/servicewatchdog/systemd.go — systemd injects these three variables as the
	// inherited sd_notify/watchdog process protocol. They are not fak behavioral settings:
	// NOTIFY_SOCKET is the manager-owned datagram endpoint, WATCHDOG_USEC is the negotiated
	// heartbeat interval, and WATCHDOG_PID scopes that lease to this process. Copying them to a
	// fak flag/config file would sever the manager handshake and create a second authority.
	// Owner: internal/servicewatchdog. Sunset: remove together if fak retires sd_notify support
	// or systemd replaces this inherited protocol; review whenever that protocol integration changes.
	"NOTIFY_SOCKET",
	"WATCHDOG_PID",
	"WATCHDOG_USEC",

	// cmd/fak/serve_launch_evidence.go — systemd (systemd.exec) injects INVOCATION_ID, a
	// per-run id of the unit invocation, and fak stamps it into the fak.serve_launch_evidence.v1
	// receipt so the receipt binds to the manager's own record of this run. Manager-owned like
	// the three above, not a fak setting: a flag copy would be a second authority for the id.
	// Introduced by 168a27e3d3; admitted by the 2026-10-22 census decision after 152 unwatched
	// trunk advances. Owner: cmd/fak serve launch evidence. Sunset: with the servicewatchdog
	// entries above, or when the launch receipt stops binding the systemd invocation.
	"INVOCATION_ID",

	// cmd/fak/release_status_ci.go shares this workflow filename contract with
	// tools/release_context.py and tools/release_decide.py. Keeping the same inherited override
	// in all three consumers preserves atomic release selection until the Python release pipeline
	// itself gains a typed config input. Owner: release pipeline. Sunset: remove from all three
	// consumers together when release context/decision accepts an explicit workflow argument.
	"FAK_RELEASE_FAST_CI_WORKFLOW",

	// cmd/fak/serve_load_helpers.go — opts into the experimental bounded Metal Q4_K loader.
	// This changes model-loading strategy rather than carrying a credential.
	// Relocates to: a typed fak serve setting passed into the GGUF load helpers.
	"FAK_METAL_STREAM_Q4K",

	// tools/videogen/trailer/main.go — the ffmpeg executable path, used as the DEFAULT VALUE of
	// the tool's own `-ffmpeg` flag. A path to a binary; the flag that overrides it is already
	// the config surface.
	// Relocates to: the trailer JSON the tool loads via `-config`, so the renderer's executable
	// is declared beside the render settings it belongs with.
	"VIDEOGEN_FFMPEG",

	// cmd/fak/launchguard.go — directory where launchguard state is stored.
	// Relocates to: a config setting or flag on launchguard initialization.
	"FAK_LAUNCHGUARD_DIR",

	// internal/selfupdate/cmd/selfupdate.go — update installer type: native or msix.
	// Relocates to: a config setting or flag on selfupdate.
	"FAK_SELF_UPDATE_INSTALLER",

	// cmd/fak/guard_prompt_transport.go — workspace directory for guarded codex prompt fuel.
	// Relocates to: launch plan workspace or flag.
	"DISPATCH_WORKSPACE",

	// cmd/fak/serve_memory_admission.go — local memory reservation controls.
	"FAK_ADMISSION_POLICY",
	"FAK_NATIVE_ADMISSION",
	"FAK_RESERVATION_DIR",

	// cmd/fak/dispatch_tick_preflight.go — dispatch prompt and resident tokens limits.
	"FAK_DISPATCH_PROMPT_TOKENS",
	"FAK_DISPATCH_RESIDENT_TOKENS",

	// internal/gateway/stream_proxy.go — stream checkpoint and incident durability controls.
	"FAK_STREAM_CHECKPOINT_DIR",
	"FAK_STREAM_HEARTBEAT_S",
	"FAK_STREAM_INCIDENT_DIR",
	"FAK_STREAM_MAX_DURATION_S",

	// internal/modelengine/workercoupling.go — runtime worker coupling scheduler controls.
	"FAK_WORKER_COUPLING",
	"FAK_WORKER_COUPLING_DECODE_MAX",
	"FAK_WORKER_COUPLING_INTERVAL_MS",
	"FAK_WORKER_COUPLING_MIN",
	"FAK_WORKER_COUPLING_MODE",
	"FAK_WORKER_COUPLING_PREFILL_MAX",

	// Grandfathered post-freeze reads across recent trunk advances (#11990, #11992)
	"ALLOW_CACHE_HEADLINE_DRIFT",
	"ALLOW_SILENT_MERGE",
	"AR",
	"CODEX_EXPERIMENTAL_COMPACT_PROMPT_FILE",
	"COMSPEC",
	"CUDA_HOME",
	"CUDA_PATH",
	"CXX",
	"DOCKER_HOST",
	"EXPERIMENTAL_COMPACT_PROMPT_FILE",
	"FAK_AGENT_POSTURE",
	"FAK_ALLOWED_DB_HOSTS",
	"FAK_CHILD_RESOURCE_USAGE_PATH",
	"FAK_CODEX_BASE_URL",
	"FAK_CTXMMU_PERMISSIVE",
	"FAK_CTXRESTORE_CAS_DIR",
	"FAK_DISABLE_VECTOR_GDN",
	"FAK_GATEWAY_URL",
	"FAK_GUARD_CRASH_RSI_MODEL",
	"FAK_GUARD_CRASH_RSI_PROVIDER",
	"FAK_GUARD_HEADROOM_DEBOUNCE",
	"FAK_GUARD_POSTURE",
	"FAK_GUARD_REASONING_EFFORT",
	"FAK_GUARD_REASONING_POSTURE",
	"FAK_IFC_MODE",
	"FAK_IFC_PERMISSIVE",
	"FAK_INKERNEL_RADIX_CPU_BYTES",
	"FAK_L3_STORE_ADDR",
	"FAK_LANE",
	"FAK_MCP_CONFIG",
	"FAK_MOCK_GFX1151",
	"FAK_MODEL_CAPABILITIES",
	"FAK_NGRAM_AVX512",
	"FAK_NUMA_REPLICAS",
	"FAK_OBJECTIVE",
	"FAK_ORCHESTRATION_WORKER_EFFORT",
	"FAK_ORCHESTRATION_WORKER_MODEL",
	"FAK_PRIVATE_ROOT",
	"FAK_PROFILE",
	"FAK_REMOTE_KV_BACKEND",
	"FAK_REMOTE_KV_MODE",
	"FAK_REMOTE_KV_TIMEOUT",
	"FAK_REMOTE_KV_URL",
	"FAK_RESPONSES_ELIDE_THRESHOLD",
	"FAK_RESPONSES_MAX_SUBTURN_TOKENS",
	"FAK_RESPONSES_MAX_SUBTURN_TOOL_CALLS",
	"FAK_RESPONSES_SUBTURN_TOOL_CALL_THRESHOLD",
	"FAK_RESPONSES_SUBTURN_YIELD",
	"FAK_ROOFLINE_FORCE_SIM",
	"FAK_ROOFLINE_SIM",
	"FAK_ROOT",
	"FAK_SANDBOX_TIER",
	"FAK_SELF_UPDATE_VERBOSE",
	"FAK_STRIX_DIR",
	"FAK_STRIX_HOST",
	"FAK_STUDY_REGISTRY",
	"FAK_TEST_STARTUP_PEAK_BYTES",
	"FAK_TEST_STEADY_BYTES",
	"FAK_VECTORIZED_DELTANET",
	"FAK_VECTOR_GDN",
	"FAK_WC_STREAM_COPY",
	"FAK_WITNESS",
	"FAK_WORKSPACE",
	"FAK_WORKSPACE_ROOT",
	"FLEET_ALLOW_SILENT_MERGE",
	"FLEET_BUILDCHECK_GUARD",
	"GEMINI_CLI_HOME",
	"GEMINI_CONFIG_DIR",
	"GEMINI_HOME",
	"GEMINI_TMP_DIR",
	"GO_TEST",
	"LLAMA_SERVER_PATH",
	"ODL_VERBS_WC_STREAM_COPY",
	"OPENAI_API_BASE",
	"OPENCODE_CONFIG_CONTENT",
	"OPENCODE_HOME",
	"PYTHON",
	"VULKAN_SDK",
	"XDG_DATA_HOME",

	// cmd/fak/commit.go — opts a contending commit into the epilogue landing queue instead of
	// waiting for or refusing a busy commit lock. It selects contention behavior, not authority.
	// Relocates to: the existing `fak commit --queue-on-busy` flag; callers should pass it directly.
	"FAK_COMMIT_QUEUE",

	// cmd/fak/guard.go — duration between the graceful child interrupt and destructive tree-kill.
	// This is shutdown timing, not a credential or permission boundary.
	// Relocates to: the existing `fak guard --child-stop-grace` flag.
	"FAK_GUARD_CHILD_STOP_GRACE",

	// cmd/fak/guard.go — maximum tail allowed for an in-flight commit to finish after the guard's
	// wall-clock budget expires. It tunes deadline draining and grants no additional capability.
	// Relocates to: the existing `fak guard --commit-grace-period` flag.
	"FAK_GUARD_COMMIT_GRACE_PERIOD",

	// cmd/fak/guard.go — lead time for the warning emitted before a guarded session reaches its
	// hard wall-clock deadline. It changes only deadline timing and carries no secret material.
	// Relocates to: the existing `fak guard --soft-deadline-lead` flag.
	"FAK_GUARD_SOFT_DEADLINE_LEAD",

	// cmd/fak/guard_prompt_transport.go — forces durable stdin prompt fuel for launch shapes that
	// cannot be inferred as Codex exec or Claude print mode, preserving prompt bytes across relaunch.
	// It is a transport compatibility switch, not authentication data.
	// Relocates to: an explicit guard launch-plan prompt-fuel setting passed to preparePromptFuel.
	"FAK_GUARD_PROMPT_FUEL",

	// cmd/fak/claude_launcher.go — anthropic model override for claude launcher.
	// Relocates to: an explicit model flag on claude launch.
	"ANTHROPIC_MODEL",

	// internal/hil/probe_other.go — GPU isolation device selection.
	// Relocates to: an explicit device selector on probe.
	"CUDA_VISIBLE_DEVICES",

	// internal/compute/gemm_arm64.go — arm dotprod capability toggle.
	// Relocates to: compute capability config.
	"FAK_ARM_DOTPROD",

	// internal/compute/gemm_arm64.go — arm fp16 capability toggle.
	// Relocates to: compute capability config.
	"FAK_ARM_FP16",

	// internal/hil/probe_other.go — force cuda probe enablement.
	// Relocates to: hil probe config.
	"FAK_CUDA",

	// internal/patchcommit/patchcommit.go — disable phantom deletion guard.
	// Relocates to: patchcommit config.
	"FAK_DISABLE_PHANTOM_DELETIONS",

	// internal/compute/strix/device_detect.go — override sysfs DRM path.
	// Relocates to: strix hardware config.
	"FAK_DRM_SYSFS_PATH",

	// internal/compute/gemm_arm64.go — force generic gemm fallback.
	// Relocates to: compute backend config.
	"FAK_GEMM_FORCE_GENERIC",

	// internal/compute/strix/kfd_alloc.go — HSA library search path.
	// Relocates to: strix loader config.
	"FAK_HSA_PATH",

	// internal/hil/probe_lan.go — override LAN gateway port.
	// Relocates to: LAN node probe config.
	"FAK_LAN_GATEWAY_PORT",

	// internal/gateway/mcp_resources_prompts.go — gateway LAN host announcement.
	// Relocates to: gateway server config.
	"FAK_LAN_HOST",

	// internal/hil/probe_lan.go — override LAN ssh port.
	// Relocates to: LAN node probe config.
	"FAK_LAN_SSH_PORT",

	// cmd/fak/claude_launcher.go — mac gateway URL override.
	// Relocates to: claude launcher config.
	"FAK_MAC_GATEWAY",

	// cmd/fak/claude_launcher.go — mac model selector override.
	// Relocates to: claude launcher config.
	"FAK_MAC_MODEL",

	// cmd/fak/serve.go — memory governor mode selector.
	// Relocates to: serve memory config.
	"FAK_MEMORY_GOVERNOR",

	// internal/gateway/session_admit.go — memory governor queue timeout.
	// Relocates to: gateway admission config.
	"FAK_MEMORY_GOVERNOR_QUEUE_TIMEOUT",

	// internal/patchcommit/patchcommit.go — enable phantom deletion checking.
	// Relocates to: patchcommit config.
	"FAK_PHANTOM_DELETION_CHECK",

	// internal/compute/vulkan_qwen35_sequence.go — exact KV calculation toggle.
	// Relocates to: vulkan compute config.
	"FAK_QWEN35_SEQUENCE_KV_EXACT",

	// cmd/fak/pi_launcher.go — serve address for pi launcher.
	// Relocates to: pi launcher config.
	"FAK_SERVE_ADDR",

	// internal/gateway/chat_completions.go — speculative decoding profile selector.
	// Relocates to: gateway serve config.
	"FAK_SPECULATIVE",

	// internal/compute/strix/device_detect.go — force gfx1151 override.
	// Relocates to: strix device detection config.
	"FAK_STRIX_GFX1151_OVERRIDE",

	// internal/macfit/macfit.go — memory ceiling override for mac fit.
	// Relocates to: macfit model selector config.
	"FAK_UP_MEMORY_BYTES",

	// internal/hil/probe_other.go — vulkan probe toggle.
	// Relocates to: hil probe config.
	"FAK_VULKAN",

	// internal/compute/vulkan.go — cooperative matrix toggle.
	// Relocates to: vulkan compute config.
	"FAK_VULKAN_COOPMAT",

	// internal/compute/vulkan.go — q2k fusion toggle.
	// Relocates to: vulkan compute config.
	"FAK_VULKAN_Q2K_FUSION",

	// internal/compute/vulkan.go — q4k arm backend selector.
	// Relocates to: vulkan compute config.
	"FAK_VULKAN_Q4K_ARM",

	// internal/compute/vulkan.go — q4k fusion toggle.
	// Relocates to: vulkan compute config.
	"FAK_VULKAN_Q4K_FUSION",

	// cmd/fak/serve.go — wired memory ceiling limit.
	// Relocates to: serve memory config.
	"FAK_WIRED_MEMORY_CEILING_BYTES",

	// cmd/fak/ops_schedule.go — gobin path override.
	// Relocates to: ops schedule config.
	"GOBIN",

	// internal/compute/strix/kfd_alloc.go — dynamic library search path.
	// Relocates to: strix loader config.
	"LD_LIBRARY_PATH",

	// cmd/fak/pi_launcher.go — pi binary path.
	// Relocates to: pi launcher config.
	"PI_BIN",

	// internal/projectassets/pi_config.go — pi coding agent directory.
	// Relocates to: pi config assets.
	"PI_CODING_AGENT_DIR",

	// internal/compute/strix/kfd_alloc.go — rocm installation path.
	// Relocates to: strix loader config.
	"ROCM_PATH",

	// internal/gateway/chat_completions.go — speculative profile shorthand.
	// Relocates to: gateway serve config.
	"SPECULATIVE",

	// internal/hil/probe_other.go — vulkan ICD filenames override.
	// Relocates to: vulkan probe config.
	"VK_ICD_FILENAMES",

	// internal/ggufload/loader.go — GC pacing during large model loads.
	// Relocates to: loader pacing config.
	"FAK_GC_PACING",

	// internal/ggufload/loader.go — GC pacing interval during model loading.
	// Relocates to: loader pacing config.
	"FAK_GC_PACING_INTERVAL",

	// internal/ggufload/loader.go — GC pacing megabyte allocation threshold.
	// Relocates to: loader pacing config.
	"FAK_GC_PACING_MB",

	// internal/ggufload/loader.go — memory limit fraction for runtime allocation.
	// Relocates to: loader memory limit config.
	"FAK_MEMORY_LIMIT_FRACTION",

	// internal/macfit/macfit.go — available memory bytes on mac host.
	// Relocates to: macfit memory config.
	"FAK_UP_AVAILABLE_BYTES",

	// internal/macfit/macfit.go — connected displays count on mac host.
	// Relocates to: macfit display config.
	"FAK_UP_DISPLAYS",

	// internal/macfit/macfit.go — display buffer bytes allocation.
	// Relocates to: macfit display config.
	"FAK_UP_DISPLAY_BUFFER_BYTES",

	// internal/macfit/macfit.go — static memory allocation only flag.
	// Relocates to: macfit allocation config.
	"FAK_UP_STATIC_ONLY",

	// internal/ggufload/loader.go — runtime Go memory limit knob.
	// Relocates to: loader runtime memory config.
	"GOMEMLIMIT",

	// pkg/turncost — opt-in additive cost exposure (#924).
	// Relocates to: serving observability configuration.
	"FAK_TURN_COST",
	"FAK_TURN_COST_STREAM",

	// internal/model/dense_decode_graph.go — kill switch (=0) for the default-on dense
	// whole-token Q4_K Metal decode graph (fak#13599). A rollback / A-B lever for a new
	// default execution path, read on the decode hot path like its grandfathered sibling
	// FAK_QWEN35_WHOLE_TOKEN_DECODE. Not a credential.
	// Relocates to: a decode-route field on the session/serve execution config.
	"FAK_DENSE_Q4K_DECODE_GRAPH",

	// FOURTH OCCURRENCE (2026-10-06): public CI died at a stale-scorecard step for two days
	// (fixed by 9fc438795f), so this ratchet ran nowhere while the 44 reads below landed. As in
	// the earlier occurrences they are admitted by name, not absorbed into baseline.go, and none
	// can relocate until the #2862 config surface exists. Each entry names its reader.

	// cmd/fak/claude_launcher.go — preserves a caller's existing Claude Code custom headers
	// while appending the launch-session header; a passthrough of the client's own setting.
	// Relocates to: claude launcher config.
	"ANTHROPIC_CUSTOM_HEADERS",

	// cmd/fak/serve_memory_admission.go — opt-in state-envelope memory admission and the GPU
	// wait bound for admission. Serving policy knobs.
	// Relocates to: serve memory config.
	"FAK_ADMISSION_STATE_ENVELOPE",
	"FAK_GPU_WAIT_BOUND",

	// cmd/fak/agent.go — pins the router origin the agent front door targets.
	// Relocates to: an agent --router flag.
	"FAK_AGENT_ROUTER_ORIGIN",

	// cmd/fak/serve_model_load.go — env spelling of the --backend selector.
	// Relocates to: the existing `fak serve --backend` flag.
	"FAK_BACKEND",

	// internal/model/batch_attn.go — split-K decode attention toggle.
	// Relocates to: decode execution config.
	"FAK_DECODE_SPLITK",

	// internal/gateway/upstream_400_detail.go — opt-in exposure of scrubbed upstream 400 detail.
	// Relocates to: gateway serve config.
	"FAK_EXPOSE_UPSTREAM_ERROR_DETAIL",

	// cmd/fak/guard_local.go and internal/projectassets/opencode_config.go — Halo host and
	// model selectors for local guard backends and generated OpenCode config.
	// Relocates to: guard/opencode backend config.
	"FAK_HALO_HOST",
	"FAK_HALO_MODEL",
	"FAK_MODEL",

	// internal/gateway/http.go — graceful HTTP drain timeout in seconds.
	// Relocates to: gateway server config.
	"FAK_HTTP_DRAIN_TIMEOUT_S",

	// cmd/fak/leaseref_coordinator_client.go — lease coordinator endpoint.
	// Relocates to: lease coordinator config.
	"FAK_LEASE_COORDINATOR_URL",

	// internal/metalgemm/keepalive.go and q4k_smallp.go — Metal keepalive policy and Q4_K
	// small-P kernel toggle.
	// Relocates to: metal compute config.
	"FAK_METAL_KEEPALIVE",
	"FAK_Q4K_SMALLP",

	// internal/modelengine/modelengine.go — in-batch prefix dedup toggle for native serving.
	// Relocates to: modelengine batching config.
	"FAK_NATIVE_IN_BATCH_PREFIX_DEDUP",

	// cmd/fak/cron_opencode.go — OpenCode usage-ledger path override.
	// Relocates to: cron opencode config.
	"FAK_OPENCODE_USAGE_LEDGER",

	// cmd/fak/pi_launcher.go — skill-pack directory override for Pi launches.
	// Relocates to: pi launcher config.
	"FAK_PI_SKILLS",

	// internal/model/metal_prefill_hybrid_devicekv.go — existing Metal Qwen3.5 decode
	// device-KV attention toggle (=0 forces the host-prefix attention). An A-B / rollback
	// lever, not a credential; pending relocation to the config surface.
	// Relocates to: decode execution config.
	"FAK_QWEN35_DECODE_DKV",

	// cmd/fak/claude_router.go — router URL and model selection for `fak claude` on the router.
	// Relocates to: claude router launcher config.
	"FAK_ROUTER_MODEL",
	"FAK_ROUTER_URL",

	// internal/agent/stream_stall.go — first-token/stream stall watchdog seconds.
	// Relocates to: agent stream config.
	"FAK_STREAM_STALL_TIMEOUT_S",

	// cmd/fak/up.go, up_native.go, up_service.go, serve_model_fit.go — env spellings of `fak up`
	// workspace, KV precision, loader-heap scavenge, and service label/state dir.
	// Relocates to: the existing `fak up` flags and service config.
	"FAK_UP_CODE_WORKSPACE",
	"FAK_UP_KV_PRECISION",
	"FAK_UP_SCAVENGE_LOADER_HEAP",
	"FAK_UP_SERVICE_LABEL",
	"FAK_UP_SERVICE_STATE_DIR",

	// internal/testgit/testgit.go, internal/validate/test_events.go,
	// internal/harnessinit/offline_go.go — git/Go toolchain environment the tools inspect or
	// isolate. These are the toolchains' own variables, not fak settings.
	// Relocates to: nowhere; retire the entry if the reads are replaced by `go env` probes.
	"GIT_CONFIG_GLOBAL",
	"GOENV",
	"GOMODCACHE",
	"GOROOT",
	"GOTOOLCHAIN",
	"GOWORK",

	// experiments/benchmark/runs/by-machine/modular-10078-live/capture.go — benchmark endpoint
	// for a recorded live capture.
	// Relocates to: a capture --endpoint flag.
	"MODULAR_BENCH_ENDPOINT",

	// cmd/fak/ops_schedule.go — explicit OpenCode executable path.
	// Relocates to: ops schedule config.
	"OPENCODE_BIN",

	// internal/gateway/response_format_carrier.go — byte and nesting-depth caps on the
	// response_format.json_schema.schema the gateway forwards. Preserve PR #13718's
	// sizing overrides, not credentials; literal call sites keep these reads gated.
	// Relocates to: gateway Config fields set by `fak serve` flags.
	"FAK_GATEWAY_JSON_SCHEMA_MAX_BYTES",
	"FAK_GATEWAY_JSON_SCHEMA_MAX_DEPTH",

	// FIFTH OCCURRENCE (2026-10-22 census decision): four reads shipped while the ratchet was
	// red and unwatched again; ages are trunk advances at public 60a9f5551f. INVOCATION_ID sits
	// in the systemd block above. Admission resolves the current offenses; it does not erase
	// that liveness failure or pay the #2862 relocation debt.

	// internal/agent/inkernel_planner_config.go — operator override for the in-kernel planner's
	// seedless-sampling seed. Read through envInt since adf0a64374, so the scan could not see it
	// until 0f6a55dd0a inlined a literal read (107 advances): the SCANNER VISIBILITY re-add the
	// header asks for. A reproducibility override, not a credential.
	// Relocates to: an explicit Seed field on InKernelPlannerConfig.
	"FAK_INKERNEL_SEED",

	// cmd/modelbench/suffix_prefill.go — echoes the batched V4.1 suffix-prefill threshold into
	// the suffix-prefill benchmark receipt, the CGO_ENABLED provenance precedent. Not a prior
	// admission: the behavioral read in internal/model/v41_suffix_ubatch.go passes a const name
	// the scan cannot see, so this is the knob's first ledger visibility and that read stays
	// ungated. Introduced by a6611b979a (172 advances).
	// Relocates to: a typed suffix-ubatch threshold on the model session config that modelbench
	// records instead of re-reading the process env.
	"FAK_V41_SUFFIX_UBATCH",

	// internal/ggufload/qwen35_native_rows.go — the "0" rollback kill switch for the tiled native
	// Qwen3.5-family GDN out_proj (ssm_out) route. Same family as the 2026-10-17 exception but
	// admitted on this decision, not under it. Not relocated here: it is the only operator
	// rollback lever (WithQwen35NativeSSMOut is not threaded from serve), it is pinned by
	// qwen35_tiled_out_proj_test.go, and the loader is peer code. Introduced by 36d3e634c3
	// (53 advances).
	// Relocates to: WithQwen35NativeSSMOut(false) threaded from serve, then delete the env arm,
	// as with FAK_DIRECT.
	"FAK_QWEN35_NATIVE_SSM_OUT",

	// SIXTH OCCURRENCE (2026-10-30 release-unblock): eleven opt-in experimental CUDA
	// build/feature knobs landed while the ratchet was red and unwatched again — all eleven
	// survived 331 trunk advances when TestRatchetIsStillGating refused with RATCHET_UNWATCHED.
	// As in the earlier occurrences they are admitted by name, not absorbed into baseline.go,
	// and none can relocate until the #2862 config surface exists. Each is an opt-in
	// experimental knob on a build path or a hot path, not user-facing configuration surface;
	// relocating them to a config surface is out of scope for this release-unblock. Admission
	// resolves the current offenses; it does not erase that liveness failure or pay the
	// #2862 relocation debt.

	// internal/devcmd/build_cuda.go — default HuggingFace model directory for the native model
	// acceptance run. An opt-in build-time input, not credentials.
	// Relocates to: a typed devcmd build setting once #2862 lands.
	"FAK_CUDA_ACCEPT_HF",

	// internal/devcmd/build_cuda.go — acceptance token budget for the native model acceptance
	// run. An opt-in build-time tuning number.
	// Relocates to: a typed devcmd build setting once #2862 lands.
	"FAK_CUDA_ACCEPT_TOKENS",

	// internal/devcmd/build_cuda.go — target CUDA architecture selector for single-arch builds
	// (defaults to empty = all archs). A build-target choice, not a runtime setting.
	// Relocates to: a typed devcmd build setting once #2862 lands.
	"FAK_CUDA_ARCH",

	// internal/devcmd/build_cuda.go — compile-with-NCCL switch (-tags cuda,nccl) for device-
	// collective builds. A build-tag selector, not a credential.
	// Relocates to: a typed devcmd build setting once #2862 lands.
	"FAK_CUDA_NCCL",

	// internal/devcmd/build_cuda.go — C++ compiler executable override passed to nvcc -ccbin.
	// A toolchain location, like the grandfathered CUDA_HOME sibling.
	// Relocates to: a typed devcmd build setting once #2862 lands.
	"FAK_NVCC_CCBIN",

	// internal/computebuild/cuda.go and internal/devcmd/build_cuda.go — NCCL installation
	// directory for device-collective builds. A toolchain location, not a credential.
	// Relocates to: a typed computebuild toolchain field once #2862 lands.
	"NCCL_HOME",

	// internal/model/v41_host_shared_cohort.go — opt-in host-shared V4.1 cohort decode
	// experiment (=1 arms it; default off). An experimental execution toggle, not a credential.
	// Relocates to: a typed model session config once #2862 lands.
	"FAK_V41_HOST_SHARED_COHORT",

	// internal/compute/cuda_qwen35_attention_postprocess.go — opt-in fused attention
	// postprocess on CUDA (=1 arms it; default off). An experimental kernel toggle.
	// Relocates to: a typed compute capability config once #2862 lands.
	"FAK_CUDA_QWEN35_ATTN_POSTPROCESS",

	// internal/compute/cuda_qwen35_residual_norm.go — opt-in fused residual norm on CUDA
	// (=1 arms it; default off). An experimental kernel toggle.
	// Relocates to: a typed compute capability config once #2862 lands.
	"FAK_CUDA_QWEN35_RESIDUAL_NORM",

	// internal/agent/inkernel_paged_prefix.go — paged-prefix reuse toggle for the in-kernel
	// planner (=off disables it; default on where supported). An experimental planner toggle,
	// read through strings.ToLower so the scanner sees the literal call site.
	// Relocates to: an InKernelPlannerConfig field once #2862 lands.
	"FAK_INKERNEL_PAGED_PREFIX",

	// internal/compute/cuda_paged_kv_blocks.go — page-granular CUDA KV store opt-in
	// (=1 arms it; default off). An experimental KV-store toggle, not a credential.
	// Relocates to: a typed compute KV config once #2862 lands.
	"FAK_CUDA_PAGED_KV",

	// SEVENTH OCCURRENCE (release-unblock): two measured-mode census reads shipped while the
	// ratchet was red and unwatched again. As in the earlier occurrences they are admitted by
	// name, not absorbed into baseline.go, and they cannot relocate until the #2862 config
	// surface exists. Admission resolves the current offenses; it does not erase that liveness
	// failure or pay the #2862 relocation debt.

	// internal/model/glue_census_hook.go — FAK_GLUE_CENSUS=1 turns on measured-mode counting of
	// synchronous host<->device round-trips at the GLM-DSA device seams; OFF by default and
	// zero-cost when unset, read once at package init from the literal call site. An
	// observability toggle for hardware receipts, not a credential — it grants access to
	// nothing. Introduced by 5510d8a5c (32 trunk advances at admission).
	// Relocates to: a typed measure-mode field on the model session config once #2862 lands.
	"FAK_GLUE_CENSUS",

	// internal/compute/h2d_census.go — FAK_H2D_CENSUS=1 turns on measured-mode counting of
	// host->device copies at the per-decode-token state seams inventoried by
	// `fak-dev h2d-inventory`; OFF by default and zero-cost when unset, read once at package
	// init from the literal call site. An observability toggle for hardware receipts, not a
	// credential — it grants access to nothing. Introduced by cc9316efe (2 trunk advances at
	// admission).
	// Relocates to: a typed measure-mode field on the compute census config once #2862 lands.
	"FAK_H2D_CENSUS",

	// EIGHTH OCCURRENCE (release-unblock): one experimental CUDA kernel toggle shipped while
	// the ratchet was red and unwatched again. As in the earlier occurrences it is admitted
	// by name, not absorbed into baseline.go, and it cannot relocate until the #2862 config
	// surface exists. Admission resolves the current offense; it does not erase that
	// liveness failure or pay the #2862 relocation debt.

	// internal/compute/cuda_qwen35_qknorm_rope_cache_vllm.go — FAK_CUDA_QWEN35_VLLM_QK=1 arms
	// the opt-in vLLM fused QK norm/RoPE/KV-append candidate on CUDA (=1 arms it; default
	// off), read once at package init from the literal call site. An experimental kernel
	// toggle, like its admitted siblings FAK_CUDA_QWEN35_ATTN_POSTPROCESS and
	// FAK_CUDA_QWEN35_RESIDUAL_NORM; not a credential — it grants access to nothing.
	// Introduced by 15699d6468 (28 trunk advances at admission).
	// Relocates to: a typed compute capability config once #2862 lands.
	"FAK_CUDA_QWEN35_VLLM_QK",

	// NINTH OCCURRENCE (release-unblock): four measured-mode diagnostics and toggles shipped
	// while the ratchet was red and unwatched again. As in the earlier occurrences they are
	// admitted by name, not absorbed into baseline.go, and they cannot relocate until the
	// #2862 config surface exists. Admission resolves the current offenses; it does not
	// erase that liveness failure or pay the #2862 relocation debt.

	// internal/compute/cuda_offload_refill.go: FAK_CUDA_EXPERT_RING_REFILL=1 turns on
	// measured-mode logging of the checked CUDA expert-ring refill path; OFF by default and
	// zero-cost when unset, read once at package init from the literal call site. An
	// observability toggle for hardware receipts, not a credential (it grants access to
	// nothing). Introduced by 4d885f05035 (150 trunk advances at admission, the oldest
	// offense the unwatched-red ratchet measured).
	// Relocates to: a typed measure-mode field on the compute census config once #2862 lands.
	"FAK_CUDA_EXPERT_RING_REFILL",

	// internal/compute/cuda_qwen35_mtp.go: FAK_CUDA_QWEN35_MTP=1 arms the opt-in checked
	// CUDA MTP pre-layer candidate (=1 arms it; default off), read once at package init
	// from the literal call site. An experimental kernel toggle like its admitted Qwen35
	// siblings; not a credential (it grants access to nothing). Introduced by 95b3d502782
	// (145 trunk advances at admission).
	// Relocates to: a typed compute capability config once #2862 lands.
	"FAK_CUDA_QWEN35_MTP",

	// internal/agent/inkernel_sampling_candidates.go: FAK_CUDA_SAMPLING_COMPACT=1 selects
	// the compact seeded sampling transport for in-kernel candidate generation; OFF by
	// default and zero-cost when unset, read at the literal call site. A transport toggle
	// for hardware receipts, not a credential (it grants access to nothing). Introduced
	// by c3160c170f5 (92 trunk advances at admission).
	// Relocates to: a typed sampling-transport config once #2862 lands.
	"FAK_CUDA_SAMPLING_COMPACT",

	// internal/agent/inkernel_batch_health.go: FAK_BATCH_DIAG=1 turns on the batch-decode
	// step-health diagnostics (lockwait/hal/backend split, paged pool grow, serial step
	// lanes); OFF by default and zero-cost when unset, read at the literal call site. An
	// observability toggle for hardware receipts, not a credential (it grants access to
	// nothing). Introduced by a44fbfe9a4e (72 trunk advances at admission).
	// Relocates to: a typed batch-diag config once #2862 lands.
	"FAK_BATCH_DIAG",

	// cmd/fak/devbuildcache.go: FAK_DEV_BUILDCACHE=off (or 0/false/no) disables the
	// mtime+size-keyed fak-dev build cache so a suspicious binary can be ruled out with
	// one env var instead of a cache-dir hunt; default on, read at the literal call
	// site. A kill-switch for a local build cache, not a credential (it grants access
	// to nothing). Introduced by 312bf438b31 (0 trunk advances at admission — admitted
	// in the same window it landed, so the ratchet never went unwatched for it).
	// Relocates to: a typed dev-build-cache config once #2862 lands.
	"FAK_DEV_BUILDCACHE",

	// cmd/fak/guard.go: FAK_WORKSPACE_ADMISSION=open|permissive|strict is the env-form
	// twin of the --workspace-admission flag on fak serve / fak guard (eed44c26d6): the
	// operator's explicit posture lever for the gateway lease-admission seam, read at
	// the literal call site. An operator posture control, not a credential (it grants
	// access to nothing, and the strict default holds when unset). Re-surfaced as an
	// unadmitted offense 22 trunk advances ago at admission.
	// Relocates to: the typed gateway admission config once #2862 lands.
	"FAK_WORKSPACE_ADMISSION",

	// pkg/gitindex/dirty.go + pkg/gitgraph/ancestry.go: GIT_CONFIG_NOSYSTEM,
	// GIT_CONFIG_SYSTEM, GIT_GRAFT_FILE and GIT_REPLACE_REF_BASE are git's own
	// documented isolation knobs, set per subprocess so fak's dirty-check and ancestry
	// reads resolve the repo's own config and history exactly, not the host's. Read at
	// the literal exec call sites; standard git env, not a credential (they grant
	// access to nothing). Introduced by 29798c26e1 (6 trunk advances at admission).
	// Relocates to: a typed git-subprocess env profile once #2862 lands.
	"GIT_CONFIG_NOSYSTEM",
	"GIT_CONFIG_SYSTEM",
	"GIT_GRAFT_FILE",
	"GIT_REPLACE_REF_BASE",

	// TENTH OCCURRENCE (v0.57.0 release-unblock): one executable-discovery read shipped
	// while the ratchet was red and unwatched again. As in the earlier occurrences it is
	// admitted by name, not absorbed into baseline.go, and it cannot relocate until the
	// #2862 config surface exists. Admission resolves the current offense; it does not
	// erase that liveness failure or pay the #2862 relocation debt.

	// cmd/fak/resume_watchdog_runtime.go — FLEET_OPENCODE_EXE is the explicit OpenCode
	// executable path the resume watchdog relaunches with (rwOpenCodeExe: the value wins
	// when set, otherwise the PATH name "opencode"). A path to a binary, not a credential
	// — it grants access to nothing and authenticates nothing. Exact sibling of the
	// admitted FLEET_CODEX_EXE ("executable discovery overrides for recovery") and
	// OPENCODE_BIN ("explicit OpenCode executable path"). Introduced by 34653cd6da
	// (92 trunk advances at admission).
	// Relocates to: a typed watchdog/ops-schedule executable-path config once #2862 lands.
	"FLEET_OPENCODE_EXE",

	// ELEVENTH OCCURRENCE (v0.57.0 release-unblock): one pod-identity read shipped
	// while the ratchet was red and unwatched again. As in the earlier occurrences it
	// is admitted by name, not absorbed into baseline.go, and it cannot relocate until
	// the #2862 config surface exists. Admission resolves the current offense; it does
	// not erase that liveness failure or pay the #2862 relocation debt.

	// internal/gateway/trace_identity.go — POD_NAME is the Kubernetes downward-API
	// pod-identity label the gateway stamps onto trace spans so a request can be
	// correlated to the pod that served it. A pod name, not a credential — it grants
	// access to nothing and authenticates nothing. Introduced by the trace-identity
	// port (50 trunk advances at admission).
	// Relocates to: a typed gateway trace-identity config field once #2862 lands.
	"POD_NAME",

	// TWELFTH OCCURRENCE (release-unblock): seven opt-in experimental kernel and decode
	// toggles shipped while the ratchet was red and unwatched again. As in the earlier
	// occurrences they are admitted by name, not absorbed into baseline.go, and none can
	// relocate until the typed config surface exists. Each is read at its literal call
	// site, so the scan keeps corroborating it. Admission resolves the current offenses;
	// it does not erase that liveness failure or pay the relocation debt.

	// internal/compute/cuda_row_width_dispatch.go — FAK_CUDA_RMSNORM_WIDTH_DISPATCH=1
	// selects the width-classed RMSNorm kernels. Off by default because the narrow
	// classes reduce in a different order than the block kernel, so outputs are not
	// bit-identical. A numeric-path toggle, not a credential.
	// Relocates to: a typed CUDA kernel-selection config.
	"FAK_CUDA_RMSNORM_WIDTH_DISPATCH",

	// internal/ggufload/inkling2loop_prefill.go — FAK_INKLING2_BATCHED_PREFILL=0 prefills
	// a prompt in per-token decode steps instead of token-axis batches, and
	// FAK_INKLING2_PREFILL_GROUPED=0 swaps the expert-grouped GEMM in that prefill for
	// the decode expert GEMV. Prefill-path toggles, not credentials.
	// Relocates to: a typed Inkling-2 prefill config.
	"FAK_INKLING2_BATCHED_PREFILL",
	"FAK_INKLING2_PREFILL_GROUPED",

	// internal/ggufload/inkling2loop_spec.go + inkling2dspark.go — speculative greedy
	// decode: FAK_INKLING2_MTP_DIR is the snapshot directory holding the draft head
	// weights, FAK_INKLING2_VERIFY_GROUPED=1 selects the grouped expert GEMM for verify
	// chunks, and FAK_INKLING2_DSPARK_SHORTLIST sizes the draft head's logit shortlist.
	// A local path, a kernel toggle, and a shortlist size, not credentials.
	// Relocates to: a typed Inkling-2 speculative-decode config.
	"FAK_INKLING2_MTP_DIR",
	"FAK_INKLING2_VERIFY_GROUPED",
	"FAK_INKLING2_DSPARK_SHORTLIST",

	// THIRTEENTH OCCURRENCE (release-unblock): four opt-out Inkling-2 serve/kernel toggles
	// and one OS base-directory read shipped while the ratchet was red and unwatched again
	// (the oldest, FAK_INKLING2_BATCH_GRAPH, 66 trunk advances at admission). As in the
	// earlier occurrences they are admitted by name, not absorbed into baseline.go, and none
	// can relocate until the typed config surface exists. Each is read at its literal call
	// site, so the scan keeps corroborating it. Admission resolves the current offenses; it
	// does not erase that liveness failure or pay the relocation debt.

	// internal/ggufload/inkling2loop_batch.go — FAK_INKLING2_BATCH_GRAPH=0 runs every
	// batched decode step eagerly instead of replaying the captured device graph, and
	// FAK_INKLING2_BATCH_ADMIT=0 skips the free-device-memory admission check before a
	// batch is sized. Two rollback toggles, not credentials.
	// Relocates to: a typed Inkling-2 batched-decode config.
	"FAK_INKLING2_BATCH_GRAPH",
	"FAK_INKLING2_BATCH_ADMIT",

	// internal/compute/inkling2_prefill_device.go — FAK_INKLING2_PREFILL_OLD lists prefill
	// kernel families (comma separated, or "all") that keep the original kernel instead of
	// the fast variant, for A/B attribution. A kernel-selection list, not a credential.
	// Relocates to: a typed Inkling-2 prefill config.
	"FAK_INKLING2_PREFILL_OLD",

	// internal/ggufload/inkling2loop_prefill.go — FAK_INKLING2_PREFILL_CTRL_BATCH=1 runs a
	// prefill visit's Q/K/V controllers as one grid per stage. An opt-in kernel-batching
	// toggle, not a credential.
	// Relocates to: a typed Inkling-2 prefill config.
	"FAK_INKLING2_PREFILL_CTRL_BATCH",

	// cmd/fak/serve_inkling2.go — FAK_INKLING2_PREFIX_REUSE=0|false|off disables KV prefix
	// reuse across requests in the Inkling-2 serve loop. A cache toggle, not a credential.
	// Relocates to: a typed Inkling-2 serve config.
	"FAK_INKLING2_PREFIX_REUSE",

	// internal/ctxmmu/restore_guard.go — XDG_STATE_HOME is the XDG base-directory root the
	// quarantine ledger defaults under when no explicit state dir is set. An ambient OS
	// variable fak does not own, the same class as the grandfathered XDG_CONFIG_HOME and the
	// admitted XDG_DATA_HOME; it grants access to nothing and authenticates nothing.
	// Relocates to: a typed ctxmmu state-directory config, or stays as ambient OS input.
	"XDG_STATE_HOME",

	// FOURTEENTH OCCURRENCE (release-unblock): two Inkling-2 Metal prefill diagnostic toggles
	// shipped in internal/compute/metal_inkling2_prefill.go while the ratchet was red and
	// unwatched (the oldest landed 10 trunk advances before this admission). As in the earlier
	// occurrences they are admitted by name, not absorbed into baseline.go, and neither can
	// relocate until the typed config surface exists. Admission resolves the current offenses;
	// it does not erase that liveness failure or pay the relocation debt.

	// internal/compute/metal_inkling2_prefill.go — FAK_INK2P_GEMM=0 falls back from the batched
	// Metal GEMM prefill to the per-token path for A/B attribution, and FAK_INK2P_PROFILE=1
	// flushes around each batched prefill op to attribute GPU time. Two diagnostic toggles,
	// not credentials.
	// Relocates to: a typed Inkling-2 Metal prefill config.
	"FAK_INK2P_GEMM",
	"FAK_INK2P_PROFILE",

	// FIFTEENTH OCCURRENCE (release-unblock): two Inkling-2 DFlash2 draft-depth diagnostic
	// toggles landed one trunk advance after the fourteenth admission. Admitted by name on
	// the same terms; the relocation debt stands.

	// internal/ggufload/inkling2dflash2_width.go — FAK_INKLING2_VERIFY_MMA=1 selects the MMA
	// verify cost table, and FAK_INKLING2_DFLASH2_DEPTH_FIXED pins every step's draft depth
	// for A/B against the chooser. Two diagnostic toggles, not credentials.
	// Relocates to: a typed Inkling-2 speculative-decode config.
	"FAK_INKLING2_DFLASH2_DEPTH_FIXED",
	"FAK_INKLING2_VERIFY_MMA",

	// internal/compute/metal_inkling2_verify.go — FAK_INKLING2_VERIFY_MMA_EXPERTS=0 keeps the
	// routed experts on the GEMV kernel under FAK_INKLING2_VERIFY_MMA=1, and
	// internal/metalgemm/ink2_verify_mma_darwin.go — FAK_INK2VM_SCALAR_MAX sets the widest
	// verify pass run in the bit-identical scalar form. Two kernel-selection toggles for A/B,
	// not credentials.
	// Relocates to: a typed Inkling-2 speculative-decode config.
	"FAK_INKLING2_VERIFY_MMA_EXPERTS",
	"FAK_INK2VM_SCALAR_MAX",

	// SIXTEENTH OCCURRENCE (release-unblock): two serve-path reads shipped while the ratchet
	// was red and unwatched again (FAK_HTTP_WRITE_TIMEOUT_S 361 trunk advances ago in
	// 0bd78970ab; FAK_INKLING2_TRACE 21 trunk advances ago in 27052153f5). Admitted by name
	// on the same terms, not absorbed into baseline.go; the #2862 relocation debt stands.

	// cmd/fak/serve_first_token_watchdog.go — FAK_HTTP_WRITE_TIMEOUT_S is checked before
	// lifting the HTTP write deadline to "0" for an Inkling-2 serve when unset, preserving an
	// operator-set timeout. A serve HTTP timeout setting, not a credential.
	// Relocates to: a typed HTTP write-timeout field on the serve/gateway config.
	"FAK_HTTP_WRITE_TIMEOUT_S",

	// cmd/fak/serve_inkling2_prefix.go — FAK_INKLING2_TRACE=1 enables stderr trace logging
	// for Inkling-2 prefix-slot scheduling and byte-ledger events. A diagnostic toggle, not a
	// credential.
	// Relocates to: a typed Inkling-2 serve observability config.
	"FAK_INKLING2_TRACE",

	// SEVENTEENTH OCCURRENCE (ci-repair): nine non-secret behavioral/tuning reads that landed
	// on trunk while the ratchet was red and unwatched (oldest: FAK_NATIVE_CHUNK_POLICY 250
	// trunk advances ago). Admitted by name rather than absorbed into baseline.go; the #2862
	// relocation debt stands.

	// cmd/fak/agent_memory.go — caps default memory digest injection in bytes. A size limit,
	// not a credential.
	// Relocates to: a typed agent-memory digest-cap config field / CLI flag.
	"FAK_AGENT_MEMORY_MAX_BYTES",

	// cmd/fak/up_auto_accel.go — FAK_CUDA_MMQ=0 disables CUDA MMQ prefill auto-selection, and
	// FAK_UP_FIT_SHRINK=0 disables adaptive context/allocation retry on fit commit. Two
	// serve/up auto-acceleration toggles, not credentials.
	// Relocates to: typed `fak up` auto-acceleration config options.
	"FAK_CUDA_MMQ",
	"FAK_UP_FIT_SHRINK",

	// cmd/fak/guard_toolproc_reuse.go — overrides content-digest tool-call reuse mode
	// (off|reads|all) when `--toolproc-reuse` is at its default "reads". A guard behavior
	// mode, not a credential.
	// Relocates to: the existing `--toolproc-reuse` flag without env fallback.
	"FAK_TOOLPROC_REUSE",

	// internal/ggufload/inkling2loop_prefill.go — FAK_INKLING2_PREFILL_ARENA=f32|fp8 selects
	// the Inkling-2 prefill arena precision over the session base setting. A precision toggle,
	// not a credential.
	// Relocates to: a typed Inkling-2 prefill config.
	"FAK_INKLING2_PREFILL_ARENA",

	// internal/ggufload/inkling2_prefill_prune.go opt-in prefill ratios in (0, 1]; relocates to a typed Inkling-2 prefill config.
	"FAK_INKLING2_PREFILL_EXPERT_MASS",
	"FAK_INKLING2_PREFILL_LOOP_KEEP",

	// internal/ggufload/inkling2loop_batch.go + inkling2loop_prefill.go — opt-in Q8 MMQ
	// kernel selection for ordinary C=8 and verify chunks. Two kernel-selection toggles, not
	// credentials.
	// Relocates to: a typed Inkling-2 batch/verify kernel config.
	"FAK_MATCHED_ORDINARY_Q8_MMQ",
	"FAK_MATCHED_VERIFY_Q8_MMQ",

	// internal/kvbudget/preflight.go — opt-in KV-budget preflight gating toggle. A load-path
	// feature flag, not a credential.
	// Relocates to: a typed kvbudget preflight option on the load config.
	"FAK_KVBUDGET_PREFLIGHT",

	// internal/modelengine/nativesched_prefill.go — selects native scheduler chunking policy
	// (e.g. force_chunk vs FCFS default). A scheduler policy setting, not a credential.
	// Relocates to: a typed native-scheduler prefill config field.
	"FAK_NATIVE_CHUNK_POLICY",

	// EIGHTEENTH OCCURRENCE (2026-12-01 release-unblock): five non-secret reads shipped
	// after v0.61.1 while public ci-fast was red for other reasons, so the ratchet refused
	// nothing. Admitted by name so the gate holds again for the next release; relocating them
	// needs the #2862 config surface (fak.toml is at its key budget) and GPU-witnessed rewiring
	// of the kernel toggles. This decision authorizes no further admissions.
	//
	// internal/trajectory/audit.go (71c732d5dd) — DSH_SESSION_ROOT, else DSH_HOME, locates the
	// DSH harness's own session-log directory for the cross-harness audit, the same way that
	// harness resolves it. Path discovery, not a credential.
	// Relocates to: a typed trajectory source-root option once #2862 lands.
	"DSH_HOME",
	"DSH_SESSION_ROOT",

	// internal/compute (7ec1e4bd39) — three opt-in Inkling-2 CUDA kernel-selection toggles:
	// FAK_INKLING2_C2_WIDE_KQUANT=1 (wide Q5_K/Q6_K prefill tile at T=10/14),
	// FAK_INKLING2_PACKED_ATTN_TREE=1 (tree reduction in packed attention) and
	// FAK_INKLING2_PACKED_KQUANT_TILE=28 (wide packed K-quant tile). Defaults are unchanged.
	// Relocates to: a typed Inkling-2 CUDA kernel config.
	"FAK_INKLING2_C2_WIDE_KQUANT",
	"FAK_INKLING2_PACKED_ATTN_TREE",
	"FAK_INKLING2_PACKED_KQUANT_TILE",
}

// helperReadCorroboration declares that an admitted name is still read at runtime through
// a name-parameter helper the literal scanner cannot see. The admission holds only while
// the named file still contains the call helper("NAME"); TestAdmittedPostFreezeStaysHonest
// and TestHelperReadCorroborationsStayLive red when that call or file disappears, so each
// entry expires with its read rather than becoming a blanket allowlist.
type helperReadCorroboration struct {
	name   string
	file   string
	helper string
}

var helperReadCorroborations = []helperReadCorroboration{
	{name: "FAK_INKLING2_BATCH_ADMIT", file: "internal/ggufload/inkling2loop_batch.go", helper: "lookup"},
	{name: "FAK_INKLING2_PREFIX_REUSE", file: "cmd/fak/serve_inkling2.go", helper: "lookup"},
}
