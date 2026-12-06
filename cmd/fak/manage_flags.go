package main

import (
	"flag"
	"os"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/guard"
)

// manageFlagSet holds the cmdManageCommand flag pointers; see defineManageFlags.
type manageFlagSet struct {
	hostRecovery                 *bool
	rotateMode                   *string
	sandboxMode                  *string
	addr                         *string
	provider                     *string
	outputProfile                *string
	workProfile                  *string
	baseURL                      *string
	remoteServe                  *string
	useRouter                    *bool
	routerAllowCleartext         *bool
	routerModelMap               *string
	model                        *string
	apiKeyEnv                    *string
	anthropicOAuth               *bool
	oauthTokenEnv                *string
	workspaceAdmission           *string
	workspaceAdmissionPermissive *bool
	liveIntegrity                *string
	policyPath                   *string
	postureFlag                  *string
	selfModifyFlag               *string
	profileFlag                  *string
	allowTools                   launchToolFlag
	envName                      *string
	requireKeyEnv                *string
	logPath                      *string
	auditPath                    *string
	dumpPolicy                   *bool
	dumpStrictPolicy             *bool
	probeMode                    *bool
	quiet                        *bool
	bannerFlag                   *string
	resourceStats                *bool
	childMaxMemoryMB             *uint64
	childResourcePoll            *time.Duration
	childResourceJournal         *string
	childHeadroomDebounce        *time.Duration
	debugStats                   *bool
	preCompactHook               *string
	arbitrateConfig              guardArbitrateConfig
	laneFlag                     *string
	denyAllSettings              denyAllRetrySettings
	toolprocHooks                *string
	toolcallControl              *string
	taskHandoffMode              *string
	taskHandoffFile              *string
	taskHandoffRepo              *string
	taskHandoffLive              *bool
	operatorDirected             *string
	splitMode                    *string
	splitWhere                   *string
	splitInterval                *time.Duration
	splitDryRun                  *bool
	ctxViewBudget                *int
	compactHistoryBudget         *int
	compactAnchorHead            *bool
	compactSolvencyFloor         *int
	assumeSessionTurns           *int
	elideResultBytes             *int
	elideStaleReads              *bool
	vcacheAnchor                 *bool
	toolprocReuse                *string
	deferColdTools               *bool
	exposeProfile                *string
	sessionID                    *string
	sessionAudit                 *string
	contextBudgetTokens          *int
	maxDuration                  *time.Duration
	softDeadlineLead             *time.Duration
	commitGracePeriod            *time.Duration
	childStopGrace               *time.Duration
	budgetEnvelopeSpec           *string
	resourceBudgetSpec           *string
	resetOnBudget                *bool
	restartOnBudget              *bool
	restartLimit                 *int
	restartSeedDir               *string
	restartSeedHandback          *bool
	landlockHooks                *bool
	dojoMode                     *bool
	ggufPath                     *string
	speculativeMode              *string
	alongside                    *bool
	localAuto                    *bool
	gpuBackend                   *string
	metalFlag                    *bool
	guardNativeFlags             nativeControlFlags
	tokPath                      *string
	nativeAdmissionTokenBudget   *int
	replayTrace                  *string
	replayWire                   *string
	codexConfig                  *bool
	codexHome                    *string
	codexLoopGate                *string
	codexLoopGateSinceHours      *float64
	codexLoopGateLimit           *int
	approveForMe                 *bool
	mcpRegister                  *bool
	piExtension                  *bool
	managedCache                 *string
	compress                     *bool
	fleetBus                     guardFleetBusFlag
}

// defineManageFlags registers every cmdManageCommand flag on fs in the original
// order and returns the parsed-value holders; pure motion from cmdManageCommand.
func defineManageFlags(fs *flag.FlagSet) *manageFlagSet {
	gf := &manageFlagSet{}
	gf.hostRecovery = fs.Bool("host-recovery", false, "opt this interactive session into automatic terminal-host recovery")
	gf.rotateMode = fs.String("rotate", "", "account rotation: auto|off|<seat> (default auto headless, off interactive)")
	gf.sandboxMode = fs.String("sandbox", "auto", "execution sandbox tier for tool dispatches: auto|runsc|l1|wasi|off (default: auto; sets FAK_SANDBOX_TIER)")
	verbFlagUsage(fs, "guard")
	gf.addr = fs.String("addr", "", "gateway listen address (default: a private 127.0.0.1 port the OS picks)")
	gf.provider = fs.String("provider", "", "upstream wire the gateway proxies to: anthropic|openai|gemini|xai (default: auto-detected from the agent name — claude->anthropic, codex/opencode->openai — else anthropic)")
	gf.outputProfile = fs.String("output-profile", agentDefaultOutputStyle, "response profile for the witnessed Claude instruction seam; defaults to caveman:medium, full disables")
	gf.workProfile = fs.String("work-profile", agentDefaultWorkProfile, "work policy for the witnessed Claude instruction seam; defaults to ponytail:medium, standard disables")
	gf.baseURL = fs.String("base-url", "", "upstream provider base URL (default: the provider's public API, e.g. anthropic -> https://api.anthropic.com)")
	gf.remoteServe = fs.String("remote-serve", "", "point the guarded turn's INFERENCE at a remote `fak serve` running on a lab box you chose (HOST or HOST:PORT, default port 8080), or at a public-safe local alias like @lab/glm-5.2 resolved from the user's lab target config. Forces the OpenAI-compatible wire and upstream base http://HOST:PORT/v1 (the /v1 fak serve serves its chat route under), so the dev turn runs on the lab GPU while the kernel still adjudicates locally. Mutually exclusive with --base-url; preflights GET /healthz AND /v1/models and fails loud if the box is not serving the /v1 surface.")
	gf.useRouter = fs.Bool("router", false, "OPT-IN: use the fak router (the local `fak serve` routing gateway; default http://127.0.0.1:8080, or FAK_AGENT_ROUTER_ORIGIN, or --base-url) as the model provider on Anthropic (claude) or OpenAI (codex, opencode) wires; the router key comes from --api-key-env, FAK_GATEWAY_KEY, or a paired node and is sent as Authorization: Bearer; client subscription/provider tokens are never sent. Preflights GET /healthz. Off by default — without it the upstream is unchanged.")
	gf.routerAllowCleartext = fs.Bool("router-allow-cleartext", false, "with --router: opt in to a non-loopback http:// router origin (default refuses cleartext remote HTTP; prefer https://; env FAK_ROUTER_ALLOW_CLEARTEXT=1)")
	gf.routerModelMap = fs.String("router-model-map", "", "with --router: comma-separated Claude tier=model mapping (e.g. main=qwen38:72b,small=qwen38:8b; tiers: main|small|fast|haiku|sonnet|opus; env FAK_ROUTER_MODEL_MAP)")
	gf.model = fs.String("model", "", "upstream model id override (default: forward the client's own model id)")
	gf.apiKeyEnv = fs.String("api-key-env", "", "env var holding the UPSTREAM API key. For --provider anthropic this is the explicit opt-IN to API billing (e.g. --api-key-env ANTHROPIC_API_KEY); the default is your Claude Pro/Max subscription via OAuth, even when ANTHROPIC_API_KEY is exported. For other providers the default forwards the client's own key (passthrough).")
	gf.anthropicOAuth = fs.Bool("anthropic-oauth", false, "force the Claude Pro/Max SUBSCRIPTION OAuth token upstream (sourced, in precedence order, from CLAUDE_CODE_OAUTH_TOKEN, then <claude-config>/.credentials.json, then <claude-config>/.oauth-token) sent as Authorization: Bearer + the oauth beta. This is ALREADY the default for --provider anthropic (even when ANTHROPIC_API_KEY is set); the flag forces it and fails loud if no token is found.")
	gf.oauthTokenEnv = fs.String("oauth-token-env", "CLAUDE_CODE_OAUTH_TOKEN", "env var to read the subscription OAuth token from first")
	gf.workspaceAdmission = fs.String("workspace-admission", os.Getenv("FAK_WORKSPACE_ADMISSION"), "gateway lease-admission posture: open|permissive|strict (default: open — the gateway's own floor admits refused writes with would_deny forensic records after a kernel allow; permissive is the legacy lever (DEFAULT_DENY-class only, LEASE_HELD enforced); strict is the legacy shipped default where every lease-admission refusal stands. Kernel policy denials are never affected. env: FAK_WORKSPACE_ADMISSION)")
	gf.workspaceAdmissionPermissive = fs.Bool("workspace-admission-permissive", rwEnvBool("FAK_WORKSPACE_ADMISSION_PERMISSIVE"), "legacy compat lever superseded by --workspace-admission (default open); true resolves the mode to permissive when no explicit mode is set (env: FAK_WORKSPACE_ADMISSION_PERMISSIVE)")
	gf.liveIntegrity = fs.String("live-integrity", string(gateway.LiveIntegrityAdvisory), "execution-integrity observation posture on the gateway serving path: off|advisory|enforce (default: advisory)")
	gf.policyPath = fs.String("policy", "", "capability-floor manifest to enforce (default: the built-in guard floor; see --dump-policy)")
	gf.postureFlag = fs.String("posture", "", "adjudication posture: default_open|fail_closed|admit_and_log (default: default_open; overrides policy manifest posture; env: FAK_GUARD_POSTURE)")
	gf.selfModifyFlag = fs.String("self-modify", "", "self-modification mode: permissive|strict (default: permissive; overrides policy manifest self_modify_mode; env: FAK_GUARD_SELF_MODIFY)")
	gf.profileFlag = fs.String("profile", "", "permission profile: dev|prod|audit (env: FAK_PROFILE)")
	fs.Var(&gf.allowTools, "allow-tool", "grant one exact tool name for THIS guard process only (repeatable). The grant re-admits DEFAULT_DENY tools but cannot bypass explicit denies, dangerous-argument rules, self-modification, or later tightening.")
	gf.envName = fs.String("env", "", "env var to inject the gateway URL into the child (default: chosen by --provider)")
	gf.requireKeyEnv = fs.String("require-key-env", "", "require this env var's bearer token on the gateway (loopback rarely needs it)")
	gf.logPath = fs.String("log", "", "write the gateway's per-request + per-verdict structured logs to this file (or '-' for stderr); default off to keep the agent's terminal clean")
	gf.auditPath = fs.String("audit", "", "write the durable, hash-chained DECISION JOURNAL to this file (default: .dispatch-runs/guard-audit/interactive-<pid>-<hash>.jsonl; pass 'off' to disable). Every kernel verdict this session is appended as a tamper-evident JSONL row you can later replay with `fak audit verify`.")
	// --no-audit was a pure alias for `--audit off` (both landed on the same branch in
	// guardAuditPlan), so it cost the front door a flag and bought nothing a caller could
	// not already spell. Folded into --audit, which documents 'off' in its own help text.
	// The internal noAudit seam stays — guardAuditPlan/runGuardReplay are still exercised
	// with it directly — but nothing on the CLI sets it any more.
	gf.dumpPolicy = fs.Bool("dump-policy", false, "print the built-in guard capability floor (an editable manifest) and exit")
	gf.dumpStrictPolicy = fs.Bool("dump-strict-policy", false, "print the strict fail-closed policy manifest to stdout and exit")
	gf.probeMode = fs.Bool("probe", false, "local one-shot smoke mode: keep the normal guarded gateway but default the task-handoff Stop gate OFF, so `fak guard --probe -- claude -p \"say pong\"` proves the wire without demanding a fleet handoff. Explicit --task-handoff still wins.")
	gf.quiet = fs.Bool("quiet", false, "suppress the startup banner and the exit audit summary")
	gf.bannerFlag = fs.String("banner", guardBannerAuto, "startup surface before handing the terminal to the agent: auto|full|compact|animate|off. AUTO (default) emits only delayed loading progress for healthy interactive and noninteractive launches: no guard report, profiles, identity/configuration, animation, or persistent settle lines. Explicit full, compact, and animate retain those displays; off suppresses the startup surface. The full report is always recorded on the in-process gateway regardless — read it any time during the session with `fak info --startup` (it is the startup_report field of /debug/vars), and it is spilled to the terminal in full when the launch itself fails. --quiet still silences everything.")
	gf.resourceStats = fs.Bool("resource-stats", true, "ON by default — track the HARNESS's own hardware-resource use this session (CPU, memory/RSS, disk-I/O) for BOTH halves: the kernel (this guard process + the in-process gateway, sampled continuously) and the agent (the wrapped child, folded from its exit state). Reported as one line in the exit summary and appended to .fak/nightrun/harness-resources.jsonl. Pass --resource-stats=false to disable (epic #2044).")
	gf.childMaxMemoryMB = fs.Uint64("child-max-memory-mb", 0, "maximum wrapped-child process-tree memory in MiB (0 uses the host-sized default, which on macOS is derived from physical memory: clamp(physical/4, 1GiB, 64GiB))")
	gf.childResourcePoll = fs.Duration("child-resource-poll", guardResourcePollDefault, "poll interval for child process-tree resource accounting")
	gf.childResourceJournal = fs.String("child-resource-journal", "", "optional JSONL path for child process-tree resource-containment receipts")
	gf.childHeadroomDebounce = fs.Duration("child-headroom-debounce", 0, "debounce window before terminating on system commit headroom exhaustion (default 15s; env FAK_GUARD_HEADROOM_DEBOUNCE)")
	gf.debugStats = fs.Bool("debug-stats", true, "ON by default — the observable debug layer: print ONE compact, payload-free line per served turn to stderr with the turn's cache + token-value economy (request_tokens/cache_read/cache_creation, cache_hit, cache_rebate_tokens, and session-to-date current/previous/average/median/high/low cache savings), the SAFETY half (blocked:/repaired:/quarantined: with the dominant reason whenever the kernel refused, rewrote, or paged out a call THIS turn — so a refused rm -rf or a quarantined secret is visible the moment it happens, not only in the exit summary), the compaction action, and the resetScore SHADOW health (healthy_cache|cache_decay|stale_prefix|cooldown|unknown_provider). These counts are the provider's own usage numbers, so it works natively over your Claude subscription OAuth. Independent of --log; pass --debug-stats=false or --quiet to silence it (#793).")
	gf.preCompactHook = fs.String("precompact-hook", guardPreCompactModeShadow, "Claude Code PreCompact hook actuator for auto-compaction: off|shadow|enforce. shadow logs would-block/would-allow while exiting 0; enforce returns the compactcohere posture exit code.")
	gf.arbitrateConfig = guardArbitrateConfig{Mode: guardArbitrateModeShadow}
	fs.Var(guardArbitrateFlagValue{cfg: &gf.arbitrateConfig}, "lease", "guard launch lease admission as comma-separated mode=off|shadow|enforce,lane=<lane>,tree=<glob>,force=true (tree repeatable within one value; defaults to **/*)")
	gf.laneFlag = fs.String("lane", "", "launch-time lane designation stamped as trusted Meta[\"lane\"] on every served tool call (default: FAK_LANE, then DISPATCH_LANE, else unset). Lane-aware floors (test immunity) resolve the acting lane from it: a designated test-author session launched with --lane test (or FAK_LANE=test) gets truthful test-lane adjudication on the serving path instead of the historical no-attribution default. The agent cannot set or spoof it — it is the coordinator's spawn-time choice, logged at startup. Empty keeps the historical behavior.")
	gf.denyAllSettings = newDenyAllRetrySettings()
	fs.Var(&gf.denyAllSettings, "deny-all-continue", "Claude Code Stop hook that auto-RESUMES the agent after a deny-all turn: off|shadow|enforce, optionally followed by warn=N,final=N,max=N,same-stop=N. ENFORCE by default; the limits form one bounded retry policy. Example: --deny-all-continue=enforce,warn=2,final=4,max=6,same-stop=6. Claude children only.")
	gf.toolprocHooks = fs.String("toolproc-hooks", guardToolprocModeObserve, "Claude Code tool-process observation hooks (off|observe, observe by default): PreToolUse/PostToolUse/SessionEnd append spawn/exit/session_end rows to the workspace toolproc journal (fail-open; `fak toolproc ps --events .fak/toolproc/journal.jsonl` reads the live table). Claude children only.")
	gf.toolcallControl = fs.String("toolcall-control", "shadow", "avoidable tool-call control: off|shadow|enforce (default shadow)")
	gf.taskHandoffMode = fs.String("task-handoff", guardPreCompactModeEnforce, "Claude Code Stop hook completion handoff gate: off|shadow|enforce. ENFORCE by default: on a clean stop, require a valid fak.task-handoff.v1 JSON with witnessed done + current state + 1-2 next steps or no-next-step reason. The path is exposed as FAK_TASK_HANDOFF_FILE.")
	gf.taskHandoffFile = fs.String("task-handoff-file", "", "path the wrapped agent must write with fak.task-handoff.v1 before a clean stop (default: a private temp file for this guard session)")
	gf.taskHandoffRepo = fs.String("task-handoff-repo", "", "owner/repo for optional live handoff issue sync (passed to fak task handoff --live)")
	gf.taskHandoffLive = fs.Bool("task-handoff-live", false, "after a valid handoff with next_steps, the Stop hook runs fak task handoff --live before allowing the clean stop")
	gf.operatorDirected = fs.String("operator-directed", guardOperatorDirectedModeWarn, "Claude Code Stop hook that catches a HEADLESS turn ending by asking a human (\"do you want me to push?\", \"waiting for your approval\") — a question no one is there to answer, so the work stalls: off|shadow|warn|enforce. WARN by default (soak: prints the choicetriage remediation, allows the stop); enforce BLOCKS a resolvable ask and feeds the remediation back so the agent acts, while routing a HUMAN_RESIDUAL wall as a typed escalation. Auto-OFF for an attended interactive child the operator did not gate explicitly (a human can always ask); never blocks an interactive session.")
	gf.splitMode = fs.String("split", "auto", "the default-launch UI: open a 20% `fak info` pane BESIDE the 80% interactive agent pane so the live cache/token economy + the kernel floor's safety counters stay on screen (a bare `fak guard -- claude` hands the whole terminal to Claude, hiding fak). auto|on|off. AUTO (default): enable ONLY for an attended interactive launch inside a splittable terminal context (tmux; Windows Terminal via $WT_SESSION; on macOS, iTerm2 gets an inline split and Apple Terminal — which has no split panes — a companion fak-info window, both via osascript); no-op for headless/piped/CI/plain-terminal launches (zero behavior change there). on forces it (prints a recipe if no host is found); off disables. The pane polls THIS guard's own loopback gateway (auth-exempt on loopback); the bearer is never placed on a pane command line.")
	gf.splitWhere = fs.String("split-where", "bottom", "with --split: place the 20% fak-info pane as a \"bottom\" strip or a \"right\" column")
	gf.splitInterval = fs.Duration("split-interval", 2*time.Second, "with --split: refresh interval for the fak-info pane")
	gf.splitDryRun = fs.Bool("split-dry-run", false, "preview the --split 80/20 plan (resolved multiplexer, geometry, and the exact `fak info` pane command) and EXIT, without bringing up the gateway, spawning a pane, or launching the agent. Use it to see what --split will do before handing the terminal to the agent.")
	gf.ctxViewBudget = fs.Int("ctx-view-budget", agent.DefaultCtxViewBudget, "wire the ctxplan context PLANNER into the live guard loop: each buffered turn, re-materialize the forwarded history as an O(1) planned VIEW under this resident-token budget (a planned view in place of appending the whole transcript, #555). DEFAULT-ON at a conservative 8000 resident tokens; pass 0 to disable (leaves the existing path byte-for-byte unchanged). The planner only ever SHORTENS and falls open to the full history on any doubt; on the Anthropic passthrough it keeps the cached prefix byte-identical (witness: docs/notes/CTXVIEW-DEFAULT-ON-WITNESS-2026-06-28.md).")
	gf.compactHistoryBudget = fs.Int("compact-history-budget", gateway.DefaultCompactHistoryBudget, "compact OLD conversation turns in the OUTBOUND Anthropic request body down to this resident-token budget while keeping the cache_control prefix BYTE-IDENTICAL, so the upstream prompt-cache hit survives. This reaches the flagship `fak guard -- claude` passthrough (where the body is forwarded verbatim, #555). DEFAULT-ON, but NOTE the resolved default for `fak guard` is NOT the value printed here: unless you pass this flag explicitly, every guard launch resolves gateway.HeadlessCompactHistoryBudget (96000) instead, because a guard always fronts Claude Code and its fixed system+tools floor (resolveGuardCompactBudget, #4888). The number compared against it is the COMPACTIBLE messages[] span — the system/tools head is a separate top-level block and is NOT counted — so read the live figure off /debug/vars metrics.compaction (budget, last_suffix_tokens, peak_suffix_tokens) rather than inferring it from this line. Once that span sprawls past the resolved budget the cut fires and sheds the un-cacheable middle the provider re-bills every turn; a typical short session stays untouched. Pass 0 to disable (body forwarded byte-for-byte). Anthropic passthrough only.")
	gf.compactAnchorHead = fs.Bool("compact-anchor-head", true, "re-anchor --compact-history-budget's protected prefix on the stable system/tools head instead of the first-breakpoint anchor, fixing the anchor-starved trap (#1407) where real Claude Code traffic's recent cache_control breakpoint protects almost the whole conversation so the budget can never shed anything (see the 'anchor-starved' diagnostic). DEFAULT-ON, and every fire stays gated on the burst economics (CacheBurstPaysBack, #1408): a WARM session with no bounded turns budget never bursts — it fires only when a wired session-turn horizon repays the one-time burst, or when the trace OBSERVABLY idled past the message-breakpoint cache TTL since its last served turn (the suffix re-bills cold that turn anyway, so the cut is penalty-free — the long-session firing path a plain `fak guard -- claude` actually hits). Pass =false to pin the old warm-only first-breakpoint anchor.")
	gf.compactSolvencyFloor = fs.Int("compact-solvency-floor", 0, "resident-token occupancy at or above which CONTEXT SOLVENCY overrides the head-anchored burst gate's cache economics: once this trace's OBSERVED peak resident window reaches it, --compact-history-budget fires even when the burst does not repay (CacheBurstPaysBack says no). It fixes the measured inversion where the pure-economics gate refuses HARDEST exactly where refusing is most expensive — over 3191 real served turns the fire rate ran 33% at 96-125k, 14% at 140-155k, 3% at 155-170k and 0% above 170k, and 100% of traces that ever fired never fired again, drifting a median +33.8k further into the window before the run ended. Above the floor the question stops being 'does this burst pay?' and becomes 'can we afford not to?': the burst penalty is one-time and bounded, hitting the context wall costs the whole session. Set it to a fraction (~0.85) of (model context window − output reserve); the gateway cannot derive it because it never sees a window size. 0 (the default) keeps the gate on pure economics, byte-for-byte. Forced fires are counted apart as 'solvency-forced' in the exit summary so they are never booked as cache wins. Consulted only when --compact-anchor-head is on and the head re-anchor engages; it can only ever turn a burst_unprofitable BAIL into a fire, never the reverse.")
	gf.assumeSessionTurns = fs.Int("assume-session-turns", gateway.DefaultAssumedSessionTurns, "the session length the head-anchored burst gate (--compact-anchor-head) ASSUMES when no bounded turn horizon is wired — the common `fak guard -- claude` case, where the wrapped harness owns the turn loop and hands the gateway no Budget.TurnsLeft. It lets a WARM continuously-active long session shed early instead of waiting to OBSERVABLY idle past the message-span cache TTL: the gate maps the trace's real served-turn depth to CurrentTurn and this value to TotalTurns, fires early (many repaying turns left) and refuses near the presumed end — the same one-time-burst break-even economics (CacheBurstPaysBack, #1408), just given a history-based length instead of refusing outright. DEFAULT-ON at gateway.DefaultAssumedSessionTurns; a genuine wired Budget.TurnsLeft horizon always WINS over this prior, and a large invalidated suffix still refuses regardless. Pass 0 to disable (byte-for-byte the conservative no-horizon behavior). Consulted only when --compact-anchor-head is on and the head re-anchor engages; inert on every other path.")
	gf.elideResultBytes = fs.Int("elide-result-bytes", gateway.DefaultElideResultBytes, "ON by default at gateway.DefaultElideResultBytes (the reviewed gateway.DocumentedElideResultBytes threshold): shrink oversized tool_result bodies outside the active working set to a bounded head+tail form once they exceed this byte threshold. 0 disables.")
	gf.elideStaleReads = fs.Bool("elide-stale-reads", gateway.DefaultElideStaleReads, "ON by default (gateway.DefaultElideStaleReads): replace a Read tool_result whose file was Edited/Written in a LATER in-session turn (a stale, superseded snapshot no longer reflecting disk) with a compact fak_context_restore marker, in the SAME cache-safe working-set band as --elide-result-bytes and stashing the pre-edit body behind a restore handle. The safer, restorable sibling of --elide-result-bytes: strictly more conservative predicate (superseded, not merely big), fail-safe identity on any ambiguity, protected cache prefix proven byte-identical. Size-independent; lossy but restorable. Pass =false to opt out. Anthropic passthrough only.")
	gf.vcacheAnchor = fs.Bool("vcache-anchor", gateway.DefaultVCacheAnchor, "M2 star-anchor pre-flight gate (#1493): on the Anthropic passthrough, APPLY cachemeta.RecommendLayout before send — hoist volatile system blocks behind a byte-stable cacheable anchor and splice a cache_control breakpoint onto the stable head a no-breakpoint caller did NOT send, so the first natural request warms provider prefix caching and later siblings read it. DEFAULT-ON, DECOUPLED from --compact-history-budget (that path only placed the anchor while its own budget was >0, so --compact-history-budget=0 silently took anchoring down with it). Fail-safe identity on any ambiguity — a hoist that would change the model-visible prefix is REFUSED, not applied — and idempotent with the compaction/TTL placements (a body already carrying a breakpoint bails already_set). Pass =false to opt out. Anthropic passthrough only.")
	gf.toolprocReuse = fs.String("toolproc-reuse", "reads", "content-digest tool-call reuse on loopback guard (off|reads|all, default reads; env: FAK_TOOLPROC_REUSE)")
	gf.deferColdTools = fs.Bool("defer-cold-tools", gateway.DefaultDeferColdTools, "the 10x floor lever (#3232, epic #3229): on the OUTBOUND Anthropic body, mark every allowed-but-COLD custom tool `defer_loading:true` and inject one 	ool_search_tool`, so the provider loads only the HOT core (the floor's built-ins Read/Edit/Write/Bash/Grep/Glob/Task/TodoWrite + web, plus the search tool) into context and faults a cold schema in on demand. The systemic tool-schema slice is ~35.8k of the ~41k fresh-session floor, and to fak's gateway it is all just req.Tools — this is the one seam that reaches it. Deterministic + cache-safe (byte-stable tools[] turn-over-turn, so the provider prompt-cache prefix survives) and fail-safe identity on any ambiguity (non-JSON, no tools, only hot tools); every deferred def stays byte-complete in tools[], so a first real use still resolves — nothing goes silently missing. DEFAULT ON (gateway.DefaultDeferColdTools, the #3537 flip; the A/B token-delta x held-accuracy x poison gates reported PASS, the #3200 pin/quarantine guards the fault-in). Pass =false to opt out; ablate an A/B arm with FAK_ABLATE_DEFER_TOOLS=1 (FAK_DEFER_COLD_TOOLS=1 still forces it on). Anthropic passthrough only.")
	gf.exposeProfile = fs.String("expose-profile", "", "in-kernel fak_* MCP tool-surface profile (#3607): \"\" (full registry, default) | \"headless\" — a curated allowlist for a single-issue dispatch worker (fak_capabilities, fak_admit, fak_adjudicate, fak_memory_run, fak_tools_search), pruning the ~9.9k-token full-registry schema floor every worker otherwise pays each turn; the rest page in on demand through the still-exposed fak_tools_search. `fak dispatch` launches workers with =headless. The FAK_GUARD_EXPOSE_PROFILE env OVERRIDES this flag (the fleet opt-out: set it to `full`/`off` to restore the whole registry). Any value other than \"headless\" keeps the full registry.")
	gf.sessionID = fs.String("session-id", "", "default trace/session id for wrapped agents that omit X-Trace-Id or MCP trace_id (default: a fresh launch id derived from host, cwd, and wrapped argv; pass this flag for a stable resumable id)")
	gf.sessionAudit = fs.String("session-pressure-gate", "", "before launching the wrapped agent, audit recent sessions for Opus-cost / long-context pressure and refuse when actions at or above this severity exist. Spec: THRESHOLD[,days=N][,max=N][,report=PATH][,justify=TEXT] — THRESHOLD is high|medium|none|off (off by default, so a bare `--session-pressure-gate high` is the common form); days (default 7) and max (default 40) size the audit window over this workspace's transcript namespace; report=PATH writes the fak.session_audit.actions.v1 launch-gate report before allowing or refusing; justify=TEXT, with an explicit Opus --model, is the justification that allows the launch while still recording that report. justify= takes the REST of the spec so prose may contain commas — put it last. e.g. --session-pressure-gate high,days=3,report=pressure.json")
	gf.contextBudgetTokens = fs.Int("context-budget-tokens", 0, "seed the guard session with this prompt/context-token budget; exhaustion returns a reset directive with continuation_id (0 = off)")
	gf.maxDuration = fs.Duration("max-duration", 0, "govern this guard session to at most this much REAL WALL-CLOCK time (issue #1584), tracked independently of --context-budget-tokens and surviving a --restart-on-budget hidden restart (the elapsed total carries forward, it does not reset to zero). 0 = unbounded (still tracked for `fak session status`, just never stops the run). Query/inspect anytime with `fak session status <id>`; the time budget drains the session to Draining/Stopped with reason TIME_BUDGET_EXHAUSTED exactly like a token-budget exhaustion.")
	gf.softDeadlineLead = fs.Duration("soft-deadline-lead", 2*time.Minute, "emit a soft deadline warning when this much wall-clock time remains under --max-duration (0 disables; default 2m)")
	gf.commitGracePeriod = fs.Duration("commit-grace-period", 30*time.Second, "maximum grace period to allow an in-flight commit to conclude cleanly when --max-duration expires (0 disables; default 30s)")
	gf.childStopGrace = fs.Duration("child-stop-grace", 3*time.Second, "grace window between graceful interrupt (SIGINT) and destructive tree-kill when stopping a child (default 3s)")
	gf.budgetEnvelopeSpec = fs.String("budget-envelope", "", "managed-context budget envelope (#1573): turns=20,tokens=200000,context=64000,wall=2h,spend=$25,throughput=40/s,max-tokens=1024,gap=250ms. Seeds this guard session's budget/pace/wall axes; explicit --context-budget-tokens and --max-duration override those envelope axes.")
	gf.resourceBudgetSpec = fs.String("resource-budget", "", "per-agent process-tree resource budget: peak-rss=8GiB,cpu-seconds=3600,processes=8,io-read-bps=1GiB,io-write-bps=512MiB. Disk rates are sampled and terminate an out-of-budget tree; unavailable counters remain observe-only.")
	gf.resetOnBudget = fs.Bool("reset-on-budget", false, "on context-budget exhaustion, re-arm the continuation trace with a carryover seed and continue transparently instead of returning 409 (requires --context-budget-tokens)")
	gf.restartOnBudget = fs.Bool("restart-on-budget", false, "on context-budget exhaustion, stop and relaunch the wrapped child under the continuation trace, writing a carryover seed JSON and exposing it via FAK_RESET_* env vars (requires --context-budget-tokens)")
	gf.restartLimit = fs.Int("restart-limit", 0, "maximum child relaunches for --restart-on-budget; 0 means unlimited")
	gf.restartSeedDir = fs.String("restart-seed-dir", "", "directory for --restart-on-budget carryover seed JSON files (default: OS temp dir, one private directory per reset)")
	gf.restartSeedHandback = fs.Bool("restart-seed-handback", false, "with --restart-on-budget: for a recognized headless/no-continue child (e.g. a deliberately fresh-session `claude -p`), inject the carryover seed_text as the relaunch's initial prompt via --append-system-prompt INSTEAD of reattaching the prior transcript with --continue. The seed is bounded to a documented token budget and any truncation is logged (no silent drop). An unrecognized agent stays a no-op with its seed left on disk (#3056).")
	gf.landlockHooks = fs.Bool("landlock-hooks", false, "LINUX-ONLY defense-in-depth: run the spawned agent under a Landlock profile that makes the git hook surface (.git/hooks + core.hooksPath) READ-ONLY while the rest of the tree stays writable, so a laundered write cannot drop an executable hook. OFF by default; fails OPEN (logs + spawns unrestricted) on a kernel without Landlock or on a non-Linux host. Also settable via "+guard.EnvOptIn+"=1.")
	gf.dojoMode = fs.Bool("dojo", false, "enable live dojo mode: write a start-marker for this guard session, then persist a scored vcache live row at shutdown when provider-cache telemetry exists.")
	gf.ggufPath = fs.String("gguf", "", "run a SMALL MODEL IN-KERNEL as the local upstream — no API key, no network, no second server. fak loads these GGUF weights into its OWN engine and serves them to the wrapped agent, so the whole `local model + your coding harness + kernel floor` stack is ONE command (`fak guard --gguf qwen2.5:7b -- claude`). Accepts a model alias (`fak ls`), an hf://owner/repo/file.gguf URI (downloaded on demand), or a local .gguf path. Every tool call the agent proposes is still adjudicated by the same capability floor and recorded in the same audit journal — only the inference moves onto YOUR box. Alone, the local model IS the upstream (mutually exclusive with --remote-serve); with --alongside or an explicit --base-url it serves ALONGSIDE the API upstream instead (see --alongside).")
	gf.speculativeMode = fs.String("speculative", "mtp", "structural speculative-decode selector for the in-kernel --gguf path (#1891): mtp (default) or ngram; empty disables; FAK_SPECULATIVE/SPECULATIVE env overrides")
	gf.alongside = fs.Bool("alongside", false, "with --gguf: serve the small local model ALONGSIDE the API upstream instead of REPLACING it (the dual planner). The wrapped agent's normal turns proxy to the provider exactly as a plain `fak guard` session (same OAuth/passthrough, same prompt-cache preservation), while any request addressed to the --gguf model's alias — or the literal model id \"local\" — decodes in-kernel on your box with no upstream call and no tokens billed (e.g. point a cheap subagent tier at it). Implied by --gguf + an explicit --base-url.")
	gf.localAuto = fs.Bool("local", false, "auto-detect a local OpenAI-compatible model server you are ALREADY running (Ollama, LM Studio, Qwen3.6 dogfood, or llama.cpp) and wire guard's upstream to it with zero flags — `fak guard --local -- codex` becomes a governed local coding loop with no base-URL hunting. Probes, fail-soft (~300ms each), Ollama (127.0.0.1:11434, honors OLLAMA_HOST), then LM Studio (127.0.0.1:1234), then Qwen3.6 dogfood (127.0.0.1:8131), then llama.cpp (127.0.0.1:8080); the first live one wins and a coding-tuned served model is preferred. If --gguf is ALSO passed it wins (that is the no-server in-kernel path); if nothing is detected and no --gguf, fak fails loud with how to start a server. Mutually exclusive with --base-url / --remote-serve.")
	gf.gpuBackend = fs.String("backend", "", "with --gguf: compute backend for in-kernel decode; --backend overrides FAK_BACKEND. Use 'auto', 'cpu', or a registered name. Omitted/auto selects CUDA on Linux/Windows when this build's cubins/PTX cover the detected device arch, else usable Vulkan, preserves registered Metal auto-selection on Darwin, and otherwise uses CPU. An unavailable named backend fails loud.")
	gf.metalFlag = fs.Bool("metal", false, "with --gguf: require the Apple-Silicon Metal GPU session forward (the same seam fak serve --metal uses, NOT a compute --backend). Mutually exclusive with --backend. Auto-selected on darwin/arm64+cgo when no --backend is given.")
	gf.guardNativeFlags = registerGuardNativeControlFlags(fs)
	gf.tokPath = fs.String("tokenizer", "", "with --gguf: OPTIONAL tokenizer override (a tokenizer.json or its directory); default uses the GGUF's EMBEDDED tokenizer. Pass this only for a checkpoint with no embedded BPE tokenizer or a custom vocab.")
	gf.nativeAdmissionTokenBudget = registerGuardAdmissionFlag(fs)
	gf.replayTrace = fs.String("replay-trace", "", "DON'T wrap a live agent — instead REPLAY a recorded trace fixture through the real guard end to end and watch the floor fire. Stands up the gateway against a built-in fake upstream that emits the fixture's tool_use + token-usage turns, posts each turn through the SAME adjudication path `fak guard -- claude` uses, and prints per-turn what was allowed vs denied (with the deny reason), the turn's token/cache economy, and the journal rows recorded — then the exit summary + the verify command. No API key, no GPU, no child process. Use it to understand exactly what the guard does to a trace that leads to token work, and to demo the floor. See internal/gateway/testdata/guard-trace-e2e.json for the fixture shape.")
	gf.replayWire = fs.String("replay-wire", "anthropic", "with --replay-trace: the provider wire to replay over (anthropic = the `fak guard -- claude` flagship /v1/messages path; openai = the codex/opencode /v1/chat/completions path).")
	gf.codexConfig = fs.Bool("codex-config", true, "when wrapping Codex, inject per-run -c model_provider/model_providers.fak overrides so Codex talks to the in-process gateway over the Responses wire. Codex-only; pass --codex-config=false if you already configured the fak provider yourself.")
	gf.codexHome = fs.String("codex-home", "", "Codex home directory for `codex login` auth.json when wrapping Codex (default: $CODEX_HOME or ~/.codex). Used only for ChatGPT-subscription OAuth; --api-key-env keeps API billing explicit.")
	gf.codexLoopGate = fs.String("codex-loop-gate", dispatchCodexLoopGateDefaultThreshold(), "Codex-only opt-in launch gate: audit recent Codex sessions before wrapping a Codex child and refuse at threshold loop|action, or use off (default: $FLEET_CODEX_LOOP_GATE, else off)")
	gf.codexLoopGateSinceHours = fs.Float64("codex-loop-gate-since-hours", 24, "with --codex-loop-gate, only scan Codex sessions modified within N hours (0 = all)")
	gf.codexLoopGateLimit = fs.Int("codex-loop-gate-limit", 20, "with --codex-loop-gate, maximum newest Codex sessions to scan")
	gf.approveForMe = fs.Bool("approve-for-me", false, "configure Codex automated approval reviewer (approvals_reviewer = \"auto_review\") for headless execution without sandbox bypass")
	gf.mcpRegister = fs.Bool("mcp-register", true, "register fak's own runtime MCP self-query surface (fak_capabilities, fak_feature_query, fak_memory_*, fak_tools_search) into the wrapped Claude Code child by default, via a session-scoped --mcp-config pointing at this gateway's /mcp endpoint. Claude-only; ADDS to any project/user MCP config the child already loads, never replaces it. Every call is still re-adjudicated by the guard floor — this widens discovery, not the danger floor. Pass --mcp-register=false if you already supply your own MCP config.")
	gf.piExtension = fs.Bool("pi-extension", true, "when wrapping Pi (earendil-works), prepend a session-scoped -e extension that repoints Pi's provider at the in-process gateway. Pi-only; Pi reads the endpoint from provider config, not ANTHROPIC_BASE_URL, so an env repoint alone cannot route it. The extension registers one of TWO arms, selected by the child's --provider: --provider anthropic registers pi.registerProvider(\"anthropic\", {baseUrl}) (Anthropic Messages wire, the default); --provider fak (the routed default, requires --model) registers the fak provider on the OpenAI-completions wire. Pass --pi-extension=false if you already registered that provider yourself.")
	gf.managedCache = fs.String("managed-cache", guardManagedCacheAuto, "actively manage the provider prompt-cache on the outbound Anthropic wire: auto|on|off (epic #1844 C6). ACTIVE upgrades the stable-prefix cache_control breakpoint to Anthropic's 1h TTL tier, so a long session that idles past the default 5m cache window (a human stepping away, a slow tool, a rate-limit stall) re-enters on a 0.1x cache READ instead of re-writing the whole prefix; the upgrade is byte-safe (only an existing stable system/tools-head breakpoint is extended, volatile heads refused) and witnessed on /metrics as fak_gateway_cache_ttl_upgrade_total. AUTO (default) activates ONLY when this session provably bills an API key (--api-key-env resolved a key on the Anthropic wire) — there the 2x one-time 1h write premium vs repeated 1.25x prefix re-writes is the operator's own dollars; a subscription-OAuth or passthrough session stays passive. on requests activation; Anthropic requires API-key billing; off disables.")
	gf.compress = fs.Bool("compress", false, "activate the native context-compressor for this session: shrink benign tool results (ANSI/control strip, CR-redraw collapse, duplicate-line fold, JSON minify) before they enter model context, only when the saving clears the worth-it floor and never on poison, with the original preserved (reversible). Equivalent to FAK_COMPRESSOR=native for this process; an explicit FAK_COMPRESSOR wins. See `fak headroom bench` for the savings and `fak headroom status` for the live decision breakdown.")
	gf.fleetBus = newGuardFleetBusFlag()
	fs.Var(&gf.fleetBus, "fleet-bus", "JOIN THE FLEET CONTROL BUS (#5953, epic #5599), on by default. Use off for a total opt-out, or compose its bounded settings as on,dir=DIR,id=NAME,interval=DURATION. A guard can apply pause/resume/cancel/terminate/throttle and seat-refresh; steer remains unsupported because guard owns no session loop.")
	return gf
}

// resolvedHeadroomDebounce folds the --child-headroom-debounce flag with its env override;
// the env name is read in this file only, so the lookup lives beside its flag.
func (gf *manageFlagSet) resolvedHeadroomDebounce() time.Duration {
	return resolveGuardHeadroomDebounce(*gf.childHeadroomDebounce, os.Getenv("FAK_GUARD_HEADROOM_DEBOUNCE"))
}
