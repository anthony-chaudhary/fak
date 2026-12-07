package trajectory

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

var auditNonzeroExit = regexp.MustCompile(`(?i)(?:process exited with code|exit (?:code|status)[:= ]+)\s*[1-9][0-9]*`)

const auditMaxLineBytes = 32 * 1024 * 1024

type auditToolCall struct {
	name   string
	args   string
	target string
}

type auditParseState struct {
	compaction                   auditCompactionState
	row                          AuditTranscriptRow
	models                       map[string]struct{}
	calls                        map[string]auditToolCall
	seenCalls                    map[string]struct{}
	failureCounts                map[string]int
	mutationCounts               map[string]int
	mutationEvents               []QwenMutationEvent
	mutationHypothesis           string
	mutationAccountedFor         int64
	hookDurations                []int64
	repeatedFailuresAccumulated  int
	claudeUsageByID              map[string]AuditTokens
	antigravityPendingCalls      []auditToolCall
	antigravityTurnLimitLine     int
	antigravityFirstInheritLine  int
	antigravityFirstSwarmLine    int
	codexPrimaryMetaSeen         bool
	codexRawTotal                *auditCodexRawTokens
	codexCompleted               AuditTokens
	codexVersion                 string
	codexModelProvider           string
	codexResetArmed              bool
	codexCacheSamples            int
	codexCacheMin                int64
	codexCacheMax                int64
	usageSeen                    int
	usageExact                   int
	usageDuplicates              int
	toolErrorEvents              []QwenToolErrorEvent
	toolErrorAttributions        []qwenToolErrorAttribution
	distribution                 auditDistribution
	buildIdentity                AuditBuildIdentity
	buildIdentities              map[AuditBuildIdentity]struct{}
	schemaShapes                 map[string]auditShapeSet
	lastProgressTS               time.Time
	terminalFailures             int
	terminalFailureClasses       map[string]int
	terminalStallSeconds         int64
	terminalStallDurationBuckets map[string]int
	assistantTurnIndex           int
	assistantTurnByID            map[string]int
	seenCycleKeys                map[string]struct{}
	degenerateCyclesCount        int
	degenerateCycles             []AuditDegenerateCycle
	integrityEnabled             bool
	integrity                    auditIntegrityTracker
}

type auditCodexRawTokens struct {
	Input      int64
	Output     int64
	CacheRead  int64
	CacheWrite int64
}

func parseAuditFile(source, path, rel string, denominator *AuditDenominatorRow) (AuditTranscriptRow, []AuditRefusalRow, []int64, []QwenToolErrorEvent, error) {
	file, err := os.Open(path)
	if err != nil {
		return AuditTranscriptRow{}, nil, nil, nil, fmt.Errorf("trajectory audit: open transcript: %w", err)
	}
	defer file.Close()

	transcriptID := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	if source == AuditSourceAntigravity {
		// Path shape: <uuid>/.system_generated/logs/transcript.jsonl
		convDir := filepath.Base(filepath.Dir(filepath.Dir(filepath.Dir(path))))
		if convDir != "" && convDir != "." && convDir != ".." && convDir != string(filepath.Separator) {
			transcriptID = convDir
		}
	}
	state := auditParseState{
		distribution: newAuditDistribution(),
		row: AuditTranscriptRow{
			Schema: AuditSchema, Kind: "session", Source: source,
			TranscriptID: transcriptID, SourcePath: rel,
		},
		models:           map[string]struct{}{},
		calls:            map[string]auditToolCall{},
		seenCalls:        map[string]struct{}{},
		failureCounts:    map[string]int{},
		mutationCounts:   map[string]int{},
		claudeUsageByID:  map[string]AuditTokens{},
		buildIdentity:    AuditBuildIdentity{Harness: source},
		buildIdentities:  map[AuditBuildIdentity]struct{}{},
		schemaShapes:     map[string]auditShapeSet{},
		integrityEnabled: IsAuditIntegrityEnabled(),
		integrity:        newAuditIntegrityTracker(),
	}
	var refusals []AuditRefusalRow
	fragmentHasher := sha256.New()
	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 64*1024), auditMaxLineBytes)
	lineNumber := 0
	for scanner.Scan() {
		lineNumber++
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		_, _ = fragmentHasher.Write(line)
		_, _ = fragmentHasher.Write([]byte{'\n'})
		denominator.Records++
		state.distribution.observe(source, line)
		var record map[string]any
		decoder := json.NewDecoder(bytes.NewReader(line))
		decoder.UseNumber()
		if err := decoder.Decode(&record); err != nil {
			if source == AuditSourceCodex {
				state.compaction.incomplete = true
			}
			refusals = append(refusals, newAuditRefusal(source, rel, lineNumber, "malformed_json", err.Error()))
			denominator.RefusedRecords++
			continue
		}
		observeAuditBuildIdentity(source, record, &state)
		observeAuditEventShape(record, &state)
		recordType, _ := record["type"].(string)
		if recordType == "" {
			recordType = "<missing>"
		}
		denominator.RecordTypes[auditRecordType(record)]++
		before := len(refusals)
		switch source {
		case AuditSourceClaude:
			parseClaudeAuditRecord(record, lineNumber, rel, &state, &refusals)
		case AuditSourceCodex:
			parseCodexAuditRecord(record, lineNumber, rel, &state, &refusals)
		case AuditSourcePi:
			parsePiAuditRecord(record, lineNumber, rel, &state, &refusals)
		case AuditSourceAntigravity:
			parseAntigravityAuditRecord(record, lineNumber, rel, &state, &refusals)
		}
		if len(refusals) > before {
			denominator.RefusedRecords += len(refusals) - before
		}
	}
	if err := scanner.Err(); err != nil {
		if !errors.Is(err, bufio.ErrTooLong) {
			return AuditTranscriptRow{}, nil, nil, nil, fmt.Errorf("trajectory audit: scan transcript: %w", err)
		}
		lineNumber++
		denominator.Records++
		denominator.RefusedRecords++
		refusals = append(refusals, newAuditRefusal(source, rel, lineNumber, "line_too_large", fmt.Sprintf("line exceeds %d-byte limit", auditMaxLineBytes)))
	}
	denominator.UsageRecordsSeen += state.usageSeen
	denominator.UsageRecordsExact += state.usageExact
	denominator.DuplicateUsageRecords += state.usageDuplicates
	denominator.UsageRecordsApplied += state.row.UsageRecords

	state.row.usageByID = make(map[string]AuditTokens, len(state.claudeUsageByID))
	for id, usage := range state.claudeUsageByID {
		state.row.usageByID[id] = usage
	}

	state.row.Models = make([]string, 0, len(state.models))
	for model := range state.models {
		state.row.Models = append(state.row.Models, model)
	}
	sort.Strings(state.row.Models)
	state.row.RepeatedFailures = state.repeatedFailuresAccumulated + auditRepeatedFailureCount(state.failureCounts)
	state.row.DegenerateCycles = state.degenerateCyclesCount
	state.row.DegenerateCycleExemplars = state.degenerateCycles
	state.row.BuildIdentities = make([]AuditBuildIdentity, 0, len(state.buildIdentities))
	for identity := range state.buildIdentities {
		state.row.BuildIdentities = append(state.row.BuildIdentities, identity)
	}
	state.row.BuildIdentities = appendAuditBuilds(nil, state.row.BuildIdentities...)
	state.row.schemaShapes = state.schemaShapes
	state.row.failureCounts = cloneAuditFailureCounts(state.failureCounts)
	state.row.MutationChurnEvents = DetectQwenMutationChurn(state.mutationEvents)
	for _, churn := range state.row.MutationChurnEvents {
		state.row.MutationChurn += churn.Count - 1
	}
	applyQwenToolErrorAttribution(state.toolErrorEvents, state.toolErrorAttributions, state.mutationCounts)
	state.row.HookP95MS = auditPercentile(state.hookDurations, 95)
	state.row.Distribution = state.distribution.distributionRows()
	state.row.ToolDistribution = toolDistributionRows(state.distribution.tools)
	state.row.ToolResults = state.distribution.toolResultRows()
	state.row.StorageDistribution = state.distribution.storageRows()
	state.row.UnknownExemplars = state.distribution.exemplars.snapshot()
	state.row.fragmentDigest = hex.EncodeToString(fragmentHasher.Sum(nil))
	if source == AuditSourceCodex {
		state.row.CodexCache = &AuditCodexCacheObservation{
			TranscriptProducer:               AuditSourceCodex,
			ModelProvider:                    state.codexModelProvider,
			ModelProviderSource:              "session_meta.model_provider",
			LastTokenUsageCachedInputSamples: state.codexCacheSamples,
			PhysicalProviderCacheResidency:   "not_inferable_from_cached_input_tokens",
			FakOwnedCacheCoverage:            "not_observed_by_codex_token_count",
		}
		if state.codexCacheSamples > 0 {
			minimum, maximum := state.codexCacheMin, state.codexCacheMax
			state.row.CodexCache.LastTokenUsageCachedInputMin = &minimum
			state.row.CodexCache.LastTokenUsageCachedInputMax = &maximum
		}
	}
	if source == AuditSourceCodex && state.codexRawTotal != nil {
		state.row.UsageRecords++
		denominator.UsageRecordsApplied++
	}
	state.row.TerminalFailures = state.terminalFailures
	state.row.TerminalFailureClasses = state.terminalFailureClasses
	state.row.TerminalStallSeconds = state.terminalStallSeconds
	state.row.TerminalStallDurationBuckets = state.terminalStallDurationBuckets
	if source == AuditSourceAntigravity {
		finalizeAntigravityAudit(&state)
	}
	if state.integrityEnabled {
		state.row.integrityFindings = state.integrity.finalize(source, state.row.TranscriptID)
		if len(state.row.AntigravityFindings) > 0 {
			state.row.integrityFindings = append(state.row.integrityFindings, state.row.AntigravityFindings...)
		}
	}
	return state.row, refusals, append([]int64(nil), state.hookDurations...), append([]QwenToolErrorEvent(nil), state.toolErrorEvents...), nil
}

func parseClaudeAuditRecord(record map[string]any, line int, rel string, state *auditParseState, refusals *[]AuditRefusalRow) {
	if id, ok := record["sessionId"].(string); ok && strings.TrimSpace(id) != "" {
		state.row.TranscriptID = id
	}
	recordType, _ := record["type"].(string)
	if isClaudeAuditBookkeepingRecord(recordType) {
		return
	}
	if _, supported := auditClaudeRowSubtypes[recordType]; !supported {
		return
	}
	if recordType == "attachment" {
		parseClaudeAuditHook(record, state)
		return
	}
	message, _ := record["message"].(map[string]any)
	if recordType == "assistant" {
		if model, ok := message["model"].(string); ok && model != "" {
			state.models[model] = struct{}{}
		}
		if usage, present := message["usage"]; present {
			parseClaudeAuditUsage(usage, message, line, rel, state, refusals)
		}
		state.mutationHypothesis = auditMutationHypothesis(message["content"])
		reasoningText, contentText := extractClaudeAssistantChannels(message["content"])
		mid, _ := message["id"].(string)
		observeAuditAssistantTurnWithID(strings.TrimSpace(mid), reasoningText, contentText, state)
		parseClaudeToolCalls(message["content"], line, state)
		return
	}
	if recordType == "user" {
		parseClaudeToolResults(message["content"], line, state)
	}
}

func parseClaudeAuditUsage(value any, message map[string]any, line int, rel string, state *auditParseState, refusals *[]AuditRefusalRow) {
	state.usageSeen++
	usage, ok := value.(map[string]any)
	if !ok {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceClaude, rel, line, "claude_usage_not_object", "message.usage must be an object"))
		return
	}
	input, err := auditRequiredInt(usage, "input_tokens")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceClaude, rel, line, "claude_input_tokens", err.Error()))
		return
	}
	output, err := auditRequiredInt(usage, "output_tokens")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceClaude, rel, line, "claude_output_tokens", err.Error()))
		return
	}
	cacheRead, err := auditOptionalInt(usage, "cache_read_input_tokens")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceClaude, rel, line, "claude_read_bucket", err.Error()))
		return
	}
	cacheCreate, err := auditOptionalInt(usage, "cache_creation_input_tokens")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceClaude, rel, line, "claude_create_bucket", err.Error()))
		return
	}
	tokens := AuditTokens{InputTokens: input, OutputTokens: output, CacheReadTokens: cacheRead, CacheCreateTokens: cacheCreate}
	mid, _ := message["id"].(string)
	if mid == "" {
		mid = "line:" + strconv.Itoa(line)
	}
	if previous, seen := state.claudeUsageByID[mid]; seen {
		state.usageDuplicates++
		if previous != tokens {
			*refusals = append(*refusals, newAuditRefusal(AuditSourceClaude, rel, line, "claude_duplicate_usage_mismatch", "duplicate message id carries different usage"))
			return
		}
		state.usageExact++
		return
	}
	state.claudeUsageByID[mid] = tokens
	state.usageExact++
	state.row.Tokens.add(tokens)
	state.row.UsageRecords++
}

func parseClaudeToolCalls(content any, line int, state *auditParseState) {
	blocks, _ := content.([]any)
	for i, raw := range blocks {
		block, _ := raw.(map[string]any)
		if block["type"] != "tool_use" {
			continue
		}
		id, _ := block["id"].(string)
		if id == "" {
			id = fmt.Sprintf("line:%d:block:%d", line, i)
		}
		if _, seen := state.seenCalls[id]; seen {
			continue
		}
		state.seenCalls[id] = struct{}{}
		name, _ := block["name"].(string)
		args := block["input"]
		call := auditToolCall{name: name, args: auditCanonicalJSON(args), target: auditMutationTarget(name, args)}
		state.calls[id] = call
		state.row.ToolCalls++
		if state.integrityEnabled {
			state.integrity.observeToolCall(call.name, call.args, call.target, line)
		}
		if call.target != "" {
			state.mutationCounts[call.target]++
			auditAppendMutationEvent(state, call.target, QwenMutationWrite)
		}
	}
}

func parseClaudeToolResults(content any, line int, state *auditParseState) {
	blocks, _ := content.([]any)
	for _, raw := range blocks {
		block, _ := raw.(map[string]any)
		if block["type"] != "tool_result" {
			continue
		}
		isError, _ := block["is_error"].(bool)
		id, _ := block["tool_use_id"].(string)
		call := state.calls[id]
		if auditExpectedWaitTimeout(call, block["content"]) {
			state.row.ExpectedWaitTimeouts++
			continue
		}
		if state.integrityEnabled {
			state.integrity.observeToolResult(call, isError, auditText(block["content"]), line)
		}
		if !isError {
			if call.target == "" {
				auditAppendMutationEvent(state, "", QwenMutationWitness)
			}
			continue
		}
		auditRecordToolFailure(state, call, block["content"], line)
	}
}

func parseClaudeAuditHook(record map[string]any, state *auditParseState) {
	attachment, _ := record["attachment"].(map[string]any)
	kind, _ := attachment["type"].(string)
	if !strings.HasPrefix(kind, "hook_") {
		return
	}
	duration, err := auditAnyInt(attachment["durationMs"])
	if err == nil && duration >= 0 {
		state.hookDurations = append(state.hookDurations, duration)
	}
}

func isClaudeAuditBookkeepingRecord(recordType string) bool {
	switch recordType {
	case "agent-name", "api-request", "api-request-blob", "api-request-shape",
		"atis-latch", "cost-state", "custom-title", "failed", "file-history-delta",
		"file-history-snapshot", "last-prompt", "launched", "mode",
		"queue-operation", "result", "session-owner", "started", "system", "tools-used":
		return true
	default:
		return false
	}
}

func parseCodexAuditRecord(record map[string]any, line int, rel string, state *auditParseState, refusals *[]AuditRefusalRow) {
	state.compaction.observe(record, line, &state.row)
	recordType, _ := record["type"].(string)
	if recordType != "world_state" {
		if _, supported := auditCodexRowSubtypes[recordType]; !supported {
			return
		}
	}
	payload, _ := record["payload"].(map[string]any)
	if rawTS, ok := record["timestamp"].(string); ok && rawTS != "" {
		if ts, err := time.Parse(time.RFC3339Nano, rawTS); err == nil {
			if recordType != "event_msg" || payload["type"] != "task_complete" {
				state.lastProgressTS = ts
			}
		} else if ts, err := time.Parse(time.RFC3339, rawTS); err == nil {
			if recordType != "event_msg" || payload["type"] != "task_complete" {
				state.lastProgressTS = ts
			}
		}
	}
	switch recordType {
	case "world_state":
		return
	case "session_meta":
		// Subagent rollouts embed their parent transcript history after the
		// file-local metadata row. Only the first session_meta names this
		// rollout; later rows are copied provenance and must not replace its
		// identity or parser version.
		if state.codexPrimaryMetaSeen {
			return
		}
		state.codexPrimaryMetaSeen = true
		if version, ok := payload["cli_version"].(string); ok {
			state.codexVersion = strings.TrimSpace(version)
		}
		if provider, ok := payload["model_provider"].(string); ok {
			state.codexModelProvider = strings.TrimSpace(provider)
		}
		for _, key := range []string{"id", "session_id"} {
			if id, ok := payload[key].(string); ok && strings.TrimSpace(id) != "" {
				state.row.TranscriptID = id
				break
			}
		}
	case "turn_context":
		if model, ok := payload["model"].(string); ok && model != "" {
			state.models[model] = struct{}{}
		}
	case "event_msg":
		switch payload["type"] {
		case "task_started":
			turnID, _ := payload["turn_id"].(string)
			state.codexResetArmed = state.codexRawTotal != nil && state.codexVersion != "" && strings.TrimSpace(turnID) != ""
		case "token_count":
			parseCodexAuditUsage(payload, line, rel, state, refusals)
		case "task_complete":
			parseCodexTaskComplete(payload, record, line, rel, state)
		case "agent_reasoning":
			if text, ok := payload["text"].(string); ok {
				observeCodexAssistantText(text, "", state)
			}
		case "agent_message":
			if msg, ok := payload["message"].(string); ok {
				observeCodexAssistantText("", msg, state)
			}
		}
	case "response_item":
		parseCodexResponseItem(payload, line, rel, state, refusals)
	}
}

func parseCodexTaskComplete(payload map[string]any, record map[string]any, line int, rel string, state *auditParseState) {
	errVal, ok := payload["error"]
	if !ok || errVal == nil {
		return
	}
	var errStr string
	switch v := errVal.(type) {
	case string:
		errStr = v
	case map[string]any:
		if msg, ok := v["message"].(string); ok {
			errStr = msg
		} else {
			b, _ := json.Marshal(v)
			errStr = string(b)
		}
	default:
		errStr = fmt.Sprintf("%v", v)
	}
	if strings.TrimSpace(errStr) == "" {
		return
	}

	failureClass := normalizeTerminalFailureClass(errStr)
	state.terminalFailures++
	if state.terminalFailureClasses == nil {
		state.terminalFailureClasses = map[string]int{}
	}
	state.terminalFailureClasses[failureClass]++

	var stallSec int64
	if rawTS, ok := record["timestamp"].(string); ok && rawTS != "" {
		completeTS, err := time.Parse(time.RFC3339Nano, rawTS)
		if err != nil {
			completeTS, _ = time.Parse(time.RFC3339, rawTS)
		}
		if !completeTS.IsZero() && !state.lastProgressTS.IsZero() && completeTS.After(state.lastProgressTS) {
			stallSec = int64(completeTS.Sub(state.lastProgressTS).Seconds())
		}
	}
	if stallSec > state.terminalStallSeconds {
		state.terminalStallSeconds = stallSec
	}
	bucket := classifyTerminalStallBucket(stallSec)
	if state.terminalStallDurationBuckets == nil {
		state.terminalStallDurationBuckets = map[string]int{}
	}
	state.terminalStallDurationBuckets[bucket]++
}

func normalizeTerminalFailureClass(raw string) string {
	low := strings.ToLower(raw)
	switch {
	case strings.Contains(low, "missing environment variable") ||
		strings.Contains(low, "api key not set") ||
		strings.Contains(low, "api_key not set") ||
		((strings.Contains(low, "api_key") || strings.Contains(low, "api key")) &&
			(strings.Contains(low, "missing") || strings.Contains(low, "unset") || strings.Contains(low, "not set"))):
		return "missing_auth_env"
	case strings.Contains(low, "502") || strings.Contains(low, "bad gateway"):
		return "http_502_upstream"
	case strings.Contains(low, "504") || strings.Contains(low, "gateway timeout"):
		return "http_504_upstream"
	case strings.Contains(low, "503") || strings.Contains(low, "service unavailable"):
		return "http_503_upstream"
	case strings.Contains(low, "500") || strings.Contains(low, "internal server error"):
		return "http_500_upstream"
	case strings.Contains(low, "5xx") || strings.Contains(low, "upstream model error"):
		return "http_5xx_upstream"
	case strings.Contains(low, "429") || strings.Contains(low, "rate limit"):
		return "http_429_rate_limit"
	case strings.Contains(low, "400") || strings.Contains(low, "bad request"):
		return "http_400_bad_request"
	default:
		return "upstream_error"
	}
}

func classifyTerminalStallBucket(s int64) string {
	switch {
	case s < 300:
		return "lt_300s"
	case s < 900:
		return "300s_to_900s"
	case s < 1800:
		return "900s_to_1800s"
	case s < 3600:
		return "1800s_to_3600s"
	default:
		return "gt_3600s"
	}
}

func parseCodexAuditUsage(payload map[string]any, line int, rel string, state *auditParseState, refusals *[]AuditRefusalRow) {
	info, ok := payload["info"].(map[string]any)
	if !ok {
		if payload["info"] == nil {
			return
		}
		*refusals = append(*refusals, newAuditRefusal(AuditSourceCodex, rel, line, "codex_token_info_not_object", "token_count.info must be an object or null"))
		return
	}
	state.usageSeen++
	observeCodexLastTokenUsage(info, line, rel, state, refusals)
	total, ok := info["total_token_usage"].(map[string]any)
	if !ok {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceCodex, rel, line, "codex_total_usage_missing", "cumulative total_token_usage is required; last_token_usage is not summed"))
		return
	}
	input, err := auditRequiredInt(total, "input_tokens")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceCodex, rel, line, "codex_input_tokens", err.Error()))
		return
	}
	output, err := auditRequiredInt(total, "output_tokens")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceCodex, rel, line, "codex_output_tokens", err.Error()))
		return
	}
	cacheRead, err := auditOptionalInt(total, "cached_input_tokens")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceCodex, rel, line, "codex_read_bucket", err.Error()))
		return
	}
	// Keep the provider's exact wire key while avoiding a local identifier that
	// could be confused with fak's distinct cache concept family.
	cacheWrite, err := auditOptionalInt(total, "ca"+"che_write_input_tokens")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceCodex, rel, line, "codex_write_bucket", err.Error()))
		return
	}
	if cacheRead+cacheWrite > input {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceCodex, rel, line, "codex_bucket_subsets_exceed_input", "cached plus cache-write tokens exceed cumulative input_tokens"))
		return
	}
	raw := auditCodexRawTokens{Input: input, Output: output, CacheRead: cacheRead, CacheWrite: cacheWrite}
	if state.codexRawTotal != nil && !raw.atLeast(*state.codexRawTotal) {
		if !state.codexResetArmed {
			*refusals = append(*refusals, newAuditRefusal(AuditSourceCodex, rel, line, "codex_total_usage_decreased", "cumulative total_token_usage decreased without a versioned task_started boundary"))
			return
		}
		state.codexCompleted.add(state.codexRawTotal.normalized())
		state.row.UsageRecords++
	}
	state.codexResetArmed = false
	state.codexRawTotal = &raw
	state.usageExact++
	state.row.Tokens = state.codexCompleted
	state.row.Tokens.add(raw.normalized())
}

func observeCodexLastTokenUsage(info map[string]any, line int, rel string, state *auditParseState, refusals *[]AuditRefusalRow) {
	raw, exists := info["last_token_usage"]
	if !exists || raw == nil {
		return
	}
	last, ok := raw.(map[string]any)
	if !ok {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceCodex, rel, line, "codex_last_usage_not_object", "last_token_usage must be an object or null"))
		return
	}
	cachedInput, err := auditRequiredInt(last, "cached_input_tokens")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceCodex, rel, line, "codex_last_cached_input_tokens", err.Error()))
		return
	}
	if state.codexCacheSamples == 0 {
		state.codexCacheMin = cachedInput
		state.codexCacheMax = cachedInput
	} else {
		state.codexCacheMin = min(state.codexCacheMin, cachedInput)
		state.codexCacheMax = max(state.codexCacheMax, cachedInput)
	}
	state.codexCacheSamples++
}

func (t auditCodexRawTokens) atLeast(previous auditCodexRawTokens) bool {
	return t.Input >= previous.Input && t.Output >= previous.Output &&
		t.CacheRead >= previous.CacheRead && t.CacheWrite >= previous.CacheWrite
}

func (t auditCodexRawTokens) normalized() AuditTokens {
	return AuditTokens{
		InputTokens: t.Input - t.CacheRead - t.CacheWrite, OutputTokens: t.Output,
		CacheReadTokens: t.CacheRead, CacheCreateTokens: t.CacheWrite,
	}
}

func parseCodexResponseItem(payload map[string]any, line int, rel string, state *auditParseState, refusals *[]AuditRefusalRow) {
	kind, _ := payload["type"].(string)
	if _, hasUsage := payload["usage"]; hasUsage {
		*refusals = append(*refusals, newAuditRefusal(AuditSourceCodex, rel, line, "codex_response_item_usage", "response_item usage is not a supported cumulative token_count shape"))
	}
	switch kind {
	case "function_call", "custom_tool_call":
		id, _ := payload["call_id"].(string)
		if id == "" {
			id = "line:" + strconv.Itoa(line)
		}
		if _, seen := state.seenCalls[id]; seen {
			return
		}
		state.seenCalls[id] = struct{}{}
		name, _ := payload["name"].(string)
		args := payload["arguments"]
		if kind == "custom_tool_call" {
			args = payload["input"]
		}
		call := auditToolCall{name: name, args: auditCanonicalArgs(args), target: auditMutationTarget(name, args)}
		state.calls[id] = call
		state.row.ToolCalls++
		if state.integrityEnabled {
			state.integrity.observeToolCall(call.name, call.args, call.target, line)
		}
		if call.target != "" {
			state.mutationCounts[call.target]++
			auditAppendMutationEvent(state, call.target, QwenMutationWrite)
		}
	case "function_call_output", "custom_tool_call_output":
		id, _ := payload["call_id"].(string)
		call := state.calls[id]
		if auditExpectedWaitTimeout(call, payload["output"]) {
			state.row.ExpectedWaitTimeouts++
			return
		}
		isErr := auditOutputIsError(payload["output"])
		if state.integrityEnabled {
			state.integrity.observeToolResult(call, isErr, auditText(payload["output"]), line)
		}
		if !isErr {
			if call.target == "" {
				auditAppendMutationEvent(state, "", QwenMutationWitness)
			}
			return
		}
		auditRecordToolFailure(state, call, payload["output"], line)
	case "reasoning":
		if text := extractCodexItemText(payload["summary"], payload["content"]); text != "" {
			observeCodexAssistantText(text, "", state)
		}
	case "message":
		if role, _ := payload["role"].(string); role == "assistant" {
			if text := extractCodexItemText(payload["content"]); text != "" {
				observeCodexAssistantText("", text, state)
			}
		}
	}
}

func observeCodexAssistantText(reasoning, content string, state *auditParseState) {
	if state.seenCycleKeys == nil {
		state.seenCycleKeys = map[string]struct{}{}
	}
	if strings.TrimSpace(reasoning) != "" {
		key := "codex:" + reasoning
		if _, seen := state.seenCycleKeys[key]; seen {
			reasoning = ""
		} else {
			state.seenCycleKeys[key] = struct{}{}
		}
	}
	if strings.TrimSpace(content) != "" {
		key := "codex:" + content
		if _, seen := state.seenCycleKeys[key]; seen {
			content = ""
		} else {
			state.seenCycleKeys[key] = struct{}{}
		}
	}
	observeAuditAssistantTurn(reasoning, content, state)
}

func extractCodexItemText(fields ...any) string {
	var buf strings.Builder
	for _, raw := range fields {
		switch v := raw.(type) {
		case string:
			if strings.TrimSpace(v) != "" {
				if buf.Len() > 0 {
					buf.WriteByte('\n')
				}
				buf.WriteString(v)
			}
		case []any:
			for _, elem := range v {
				m, _ := elem.(map[string]any)
				if m == nil {
					continue
				}
				if s, ok := m["text"].(string); ok && strings.TrimSpace(s) != "" {
					if buf.Len() > 0 {
						buf.WriteByte('\n')
					}
					buf.WriteString(s)
				}
			}
		}
	}
	return buf.String()
}

func auditRecordToolFailure(state *auditParseState, call auditToolCall, output any, line int) {
	state.row.ToolErrors++
	content := auditText(output)
	name := call.name
	if name == "" {
		name = "unknown"
	}
	signature := auditToolFailureSignature(name, call.args, content)
	state.toolErrorEvents = append(state.toolErrorEvents, QwenToolErrorEvent{Content: content, Index: line})
	state.toolErrorAttributions = append(state.toolErrorAttributions, qwenToolErrorAttribution{failureKey: signature, mutationTarget: call.target})
	state.failureCounts[signature]++
}

func auditToolFailureSignature(name, args, content string) string {
	if schemaKey, ok := auditSchemaValidationFailureKey(name, content); ok {
		return name + "\x00" + schemaKey
	}
	return name + "\x00" + args + "\x00" + auditNormalizedHead(content, 200)
}

func auditSchemaValidationFailureKey(name, content string) (string, bool) {
	low := strings.ToLower(content)
	if key, ok := extractSchemaMissingRequiredProperty(low); ok {
		return "schema_missing_required:" + key, true
	}
	if strings.EqualFold(strings.TrimSpace(name), "StructuredOutput") &&
		(strings.Contains(low, "does not match required schema") || strings.Contains(low, "schema validation")) {
		return "schema_validation:" + auditNormalizedHead(content, 200), true
	}
	return "", false
}

func extractSchemaMissingRequiredProperty(low string) (string, bool) {
	const marker = "must have required property"
	idx := strings.Index(low, marker)
	if idx < 0 {
		return "", false
	}
	rest := strings.TrimSpace(low[idx+len(marker):])
	if len(rest) < 2 {
		return "", false
	}
	quote := rest[0]
	if quote != '\'' && quote != '"' && quote != '`' {
		return "", false
	}
	end := strings.IndexByte(rest[1:], quote)
	if end <= 0 {
		return "", false
	}
	prop := strings.TrimSpace(rest[1 : 1+end])
	if prop == "" {
		return "", false
	}
	return prop, true
}

func auditRepeatedFailureCount(counts map[string]int) int {
	var repeated int
	for _, count := range counts {
		if count > 1 {
			repeated += count - 1
		}
	}
	return repeated
}

// auditExpectedWaitTimeout recognizes only the bounded wait_agent polling
// primitive and only when its result explicitly reports a timeout. A timeout
// from any other tool, or any other wait_agent error, remains a failed action.
func auditExpectedWaitTimeout(call auditToolCall, output any) bool {
	return auditIsWaitAgentTool(call.name) && auditOutputIsTimeout(output) && !auditOutputHasTerminalFailure(output)
}

func auditIsWaitAgentTool(name string) bool {
	name = strings.ToLower(strings.TrimSpace(name))
	if name == "wait_agent" {
		return true
	}
	for _, namespaceSeparator := range []string{".", "/", ":", "__"} {
		if strings.HasSuffix(name, namespaceSeparator+"wait_agent") {
			return true
		}
	}
	return false
}

func auditOutputIsTimeout(value any) bool {
	switch typed := value.(type) {
	case map[string]any:
		for _, key := range []string{"timed_out", "timedOut"} {
			if flag, _ := typed[key].(bool); flag {
				return true
			}
		}
		for _, key := range []string{"status", "outcome"} {
			if status, ok := typed[key].(string); ok && auditTimeoutStatus(status) {
				return true
			}
		}
		for _, key := range []string{"output", "content", "result", "text", "error", "message"} {
			if child, ok := typed[key]; ok && auditOutputIsTimeout(child) {
				return true
			}
		}
	case []any:
		for _, child := range typed {
			if auditOutputIsTimeout(child) {
				return true
			}
		}
	case string:
		trimmed := strings.TrimSpace(typed)
		if trimmed == "" {
			return false
		}
		var decoded any
		decoder := json.NewDecoder(strings.NewReader(trimmed))
		decoder.UseNumber()
		if (strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[")) && decoder.Decode(&decoded) == nil {
			return auditOutputIsTimeout(decoded)
		}
		normalized := strings.ToLower(strings.Join(strings.Fields(trimmed), " "))
		return auditTimeoutStatus(normalized)
	}
	return false
}

func auditOutputHasTerminalFailure(value any) bool {
	switch typed := value.(type) {
	case map[string]any:
		for _, key := range []string{"is_error", "isError"} {
			if flag, _ := typed[key].(bool); flag {
				return true
			}
		}
		if status, _ := typed["status"].(string); status != "" {
			switch strings.ToLower(strings.TrimSpace(status)) {
			case "failed", "error", "cancelled", "canceled":
				return true
			}
		}
		if raw, ok := typed["error"]; ok && auditText(raw) != "" && auditText(raw) != "<nil>" {
			return true
		}
		for _, key := range []string{"output", "content", "result"} {
			if child, ok := typed[key]; ok && auditOutputHasTerminalFailure(child) {
				return true
			}
		}
	case []any:
		for _, child := range typed {
			if auditOutputHasTerminalFailure(child) {
				return true
			}
		}
	case string:
		trimmed := strings.TrimSpace(typed)
		if trimmed == "" {
			return false
		}
		var decoded any
		decoder := json.NewDecoder(strings.NewReader(trimmed))
		decoder.UseNumber()
		if (strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[")) && decoder.Decode(&decoded) == nil {
			return auditOutputHasTerminalFailure(decoded)
		}
	}
	return false
}

func auditTimeoutStatus(value string) bool {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "timeout", "timed_out", "timed-out", "timed out":
		return true
	default:
		return false
	}
}

func auditAppendMutationEvent(state *auditParseState, target string, kind QwenMutationKind) {
	accounted := state.row.Tokens.accountedTotal()
	delta := accounted - state.mutationAccountedFor
	if delta < 0 {
		delta = 0
	}
	state.mutationAccountedFor = accounted
	state.mutationEvents = append(state.mutationEvents, QwenMutationEvent{
		TranscriptID: state.row.TranscriptID, Target: target, Kind: kind,
		AccountedTokens: uint64(delta), HypothesisID: state.mutationHypothesis,
	})
}

// auditMutationHypothesis deterministically uses only explicit assistant text.
// Empty text leaves the hypothesis unchanged rather than inferring one from edits.
func auditMutationHypothesis(content any) string {
	blocks, _ := content.([]any)
	var text strings.Builder
	for _, raw := range blocks {
		block, _ := raw.(map[string]any)
		if block["type"] != "text" && block["type"] != "input_text" && block["type"] != "output_text" {
			continue
		}
		text.WriteString(auditText(block["text"]))
	}
	return strings.TrimSpace(text.String())
}
func auditMutationTarget(name string, args any) string {
	lower := strings.ToLower(name)
	if !strings.Contains(lower, "edit") && !strings.Contains(lower, "write") && !strings.Contains(lower, "patch") {
		return ""
	}
	value := args
	if text, ok := args.(string); ok {
		var decoded any
		decoder := json.NewDecoder(strings.NewReader(text))
		decoder.UseNumber()
		if decoder.Decode(&decoded) == nil {
			value = decoded
		} else if match := regexp.MustCompile(`(?m)^\*\*\* (?:Update|Add|Delete) File: ([^\r\n]+)`).FindStringSubmatch(text); len(match) == 2 {
			return filepath.ToSlash(strings.TrimSpace(match[1]))
		}
	}
	object, _ := value.(map[string]any)
	for _, key := range []string{"file_path", "notebook_path", "path"} {
		if path, ok := object[key].(string); ok && strings.TrimSpace(path) != "" {
			return filepath.ToSlash(strings.TrimSpace(path))
		}
	}
	return ""
}

func auditOutputIsError(value any) bool {
	switch typed := value.(type) {
	case map[string]any:
		for _, key := range []string{"is_error", "isError", "timed_out", "timedOut"} {
			if flag, _ := typed[key].(bool); flag {
				return true
			}
		}
		for _, key := range []string{"exit_code", "exitCode"} {
			if code, err := auditAnyInt(typed[key]); err == nil && code != 0 {
				return true
			}
		}
		if status, _ := typed["status"].(string); status == "failed" || status == "error" || auditTimeoutStatus(status) {
			return true
		}
		for _, key := range []string{"output", "content", "result", "results", "text"} {
			if child, ok := typed[key]; ok && auditOutputIsError(child) {
				return true
			}
		}
	case []any:
		for _, child := range typed {
			if auditOutputIsError(child) {
				return true
			}
		}
	case string:
		trimmed := strings.TrimSpace(typed)
		if trimmed == "" {
			return false
		}
		var decoded any
		decoder := json.NewDecoder(strings.NewReader(trimmed))
		decoder.UseNumber()
		if (strings.HasPrefix(trimmed, "{") || strings.HasPrefix(trimmed, "[")) && decoder.Decode(&decoded) == nil {
			return auditOutputIsError(decoded)
		}
		lower := strings.ToLower(trimmed)
		return auditNonzeroExit.MatchString(trimmed) || strings.Contains(lower, `"is_error":true`) ||
			strings.Contains(lower, `"iserror":true`) || strings.Contains(lower, "timed out")
	}
	return false
}

func auditRecordType(record map[string]any) string {
	recordType, _ := record["type"].(string)
	if recordType == "" {
		return "<missing>"
	}
	if payload, ok := record["payload"].(map[string]any); ok {
		if subtype, ok := payload["type"].(string); ok && subtype != "" {
			return recordType + ":" + subtype
		}
	}
	return recordType
}

func newAuditRefusal(source, rel string, line int, code, detail string) AuditRefusalRow {
	return AuditRefusalRow{
		Schema: AuditSchema, Kind: "refusal", Source: source, SourcePath: rel,
		Line: line, Code: code, Detail: auditNormalizedHead(detail, 240),
	}
}

// auditPiSyntheticUserMarkers identifies harness-injected user lines that must
// never count as operator-authored prompt text. Markers are matched as a
// case-insensitive prefix of the trimmed message.
var auditPiSyntheticUserMarkers = []string{
	"[fak-router:auto-continue]",
	"[fak-router-autocontinue]",
	"[fak-loop-breaker]",
	"[fak-loopbreaker]",
}

func auditPiSyntheticUserText(text string) bool {
	trimmed := strings.TrimSpace(text)
	for _, marker := range auditPiSyntheticUserMarkers {
		if len(trimmed) >= len(marker) && strings.EqualFold(trimmed[:len(marker)], marker) {
			return true
		}
	}
	return false
}

// piContentText joins the text blocks of a Pi message content value. Pi stores
// content as a list of typed blocks ({type:"text",text:...}); a scalar string
// passes through unchanged.
func piContentText(content any) string {
	if scalar, ok := content.(string); ok {
		return scalar
	}
	blocks, _ := content.([]any)
	var builder strings.Builder
	for _, raw := range blocks {
		block, _ := raw.(map[string]any)
		if block["type"] != "text" {
			continue
		}
		text, _ := block["text"].(string)
		if strings.TrimSpace(text) == "" {
			continue
		}
		if builder.Len() > 0 {
			builder.WriteByte('\n')
		}
		builder.WriteString(text)
	}
	return builder.String()
}

func parsePiAuditRecord(record map[string]any, line int, rel string, state *auditParseState, refusals *[]AuditRefusalRow) {
	recordType, _ := record["type"].(string)
	switch recordType {
	case "session":
		if id, ok := record["id"].(string); ok && strings.TrimSpace(id) != "" {
			state.row.TranscriptID = id
		}
		if version, present := record["version"]; present {
			number, err := auditAnyInt(version)
			if err == nil && number != supportedPiSessionVersion {
				*refusals = append(*refusals, newAuditRefusal(AuditSourcePi, rel, line, "pi_session_version_unsupported", fmt.Sprintf("session declares version %d; the parser pins %d", number, supportedPiSessionVersion)))
			}
		}
	case "model_change":
		if model, ok := record["modelId"].(string); ok && model != "" {
			state.models[model] = struct{}{}
		}
	case "compaction":
		observePiCompaction(record, line, state)
		if usage, present := record["usage"]; present {
			parsePiAuditUsage(usage, record["id"], line, rel, state, refusals)
		}
	case "message":
		message, _ := record["message"].(map[string]any)
		if message == nil {
			*refusals = append(*refusals, newAuditRefusal(AuditSourcePi, rel, line, "pi_message_missing", "record type message has no message object"))
			return
		}
		role, _ := message["role"].(string)
		switch role {
		case "user":
			// Operator-authored prompts only; synthetic harness injections and
			// system-role preambles stay storage-plane data.
		case "assistant":
			if usage, present := message["usage"]; present {
				parsePiAuditUsage(usage, record["id"], line, rel, state, refusals)
			}
			state.mutationHypothesis = auditMutationHypothesis(message["content"])
			reasoningText, contentText := extractClaudeAssistantChannels(message["content"])
			observeAuditAssistantTurn(reasoningText, contentText, state)
			parsePiToolCalls(message["content"], record["id"], line, state)
		case "toolResult":
			parsePiToolResult(message, line, state)
		default:
			// system or unknown roles: storage-plane only.
		}
	case "context_edit", "custom_message", "session_info":
		// Harness bookkeeping envelopes (context edits, router-injected
		// annotations, session naming): storage-plane only; there is no token
		// or tool semantics to extract.
	}
}

// observePiCompaction records a Pi compaction boundary. Compaction restarts
// the visible context, so failures before the boundary cannot be repeats of
// failures after it: settle the current segment's repeat family into the
// accumulated total and start a fresh one.
func observePiCompaction(record map[string]any, line int, state *auditParseState) {
	state.repeatedFailuresAccumulated += auditRepeatedFailureCount(state.failureCounts)
	state.failureCounts = map[string]int{}
	event := AuditCompactionEvent{Line: line, Unit: "pi_compaction_record_utf8_bytes", Origin: "pi_compaction_record", Coverage: "summary_only"}
	if summary, ok := record["summary"].(string); ok {
		n := int64(len(summary))
		event.SummaryBytes = &n
	}
	state.row.CompactionEvents = append(state.row.CompactionEvents, event)
}

func parsePiToolCalls(content any, envelopeID any, line int, state *auditParseState) {
	blocks, _ := content.([]any)
	for i, raw := range blocks {
		block, _ := raw.(map[string]any)
		if block["type"] != "toolCall" {
			continue
		}
		id, _ := block["id"].(string)
		if id == "" {
			envelope, _ := envelopeID.(string)
			id = fmt.Sprintf("%s:%d", firstNonempty(envelope, "line:"+strconv.Itoa(line)), i)
		}
		if _, seen := state.seenCalls[id]; seen {
			continue
		}
		state.seenCalls[id] = struct{}{}
		name, _ := block["name"].(string)
		call := auditToolCall{name: name, args: auditCanonicalArgs(block["arguments"]), target: auditMutationTarget(name, block["arguments"])}
		state.calls[id] = call
		state.row.ToolCalls++
		if state.integrityEnabled {
			state.integrity.observeToolCall(call.name, call.args, call.target, line)
		}
		if call.target != "" {
			state.mutationCounts[call.target]++
			auditAppendMutationEvent(state, call.target, QwenMutationWrite)
		}
	}
}

func parsePiToolResult(message map[string]any, line int, state *auditParseState) {
	callID, _ := message["toolCallId"].(string)
	toolName, _ := message["toolName"].(string)
	isError, _ := message["isError"].(bool)
	content := piContentText(message["content"])
	call := state.calls[callID]
	if call.name == "" && toolName != "" {
		call.name = toolName
	}
	if state.integrityEnabled {
		state.integrity.observeToolResult(call, isError && !auditPiBenignNegative(call, content), content, line)
	}
	if isError {
		if auditPiBenignNegative(call, content) {
			state.row.ToolErrorsBenignNegative++
			return
		}
		auditRecordToolFailure(state, call, content, line)
		return
	}
	if call.target == "" {
		auditAppendMutationEvent(state, "", QwenMutationWitness)
	}
}

var auditPiTimeoutWarning = regexp.MustCompile(`command timed out after [0-9]+ seconds`)

// auditPiNonzeroExit recognizes Pi's bash result exit trailers with a
// non-zero status: "Command exited with code N", "process exited with code N",
// or "exit code/status N".
var auditPiNonzeroExit = regexp.MustCompile(`(?i)(?:process exited with code|command exited with code|exit (?:code|status)[:= ]+)\s*[1-9][0-9]*`)

var auditPiExitMarker = regexp.MustCompile(`(?i)(?:process exited with code|command exited with code|exit (?:code|status)[:= ]+)\s*[0-9]+`)

// auditPiNoMatchBody strips the trailing exit-code trailer from a Pi bash
// result, leaving the captured stdout/stderr body.
func auditPiNoMatchBody(content string) string {
	parts := auditPiExitMarker.Split(content, -1)
	return parts[0]
}

// auditPiShellCommand returns the lowercased base name of the first token of
// the shell command carried by a Pi call's arguments, or "" when the call
// carries no recognizable shell command.
func auditPiShellCommand(call auditToolCall) string {
	var decoded map[string]any
	if json.Unmarshal([]byte(call.args), &decoded) != nil {
		return ""
	}
	for _, key := range []string{"command", "script", "cmd"} {
		command, _ := decoded[key].(string)
		fields := strings.Fields(strings.ToLower(strings.TrimSpace(command)))
		if len(fields) == 0 {
			continue
		}
		return filepath.Base(fields[0])
	}
	return ""
}

// auditPiSearchProbe reports whether the failing call was a read-only search
// probe (grep/rg semantics): either a direct grep/rg tool, or a shell command
// whose first token is rg/grep.
func auditPiSearchProbe(call auditToolCall) bool {
	name := strings.ToLower(strings.TrimSpace(call.name))
	if name == "grep" || name == "rg" {
		return true
	}
	base := auditPiShellCommand(call)
	return base == "rg" || base == "rg.exe" || base == "grep" || base == "grep.exe"
}

// auditPiBenignNegative recognizes read-only probes that fail harmlessly: a
// search command exiting 1 with no match output, a harness timeout warning, or
// a transient git lock notice. Everything else with isError stays a real
// failure.
func auditPiBenignNegative(call auditToolCall, content string) bool {
	normalized := strings.ToLower(strings.Join(strings.Fields(content), " "))
	if normalized == "" {
		return false
	}
	if auditPiTimeoutWarning.MatchString(normalized) {
		return true
	}
	if strings.Contains(normalized, ".lock") && (strings.Contains(normalized, "another git process seems to be running") || strings.Contains(normalized, "file exists")) {
		base := auditPiShellCommand(call)
		return base == "git" || base == "git.exe"
	}
	if !auditPiNonzeroExit.MatchString(content) {
		return false
	}
	body := strings.TrimSpace(auditPiNoMatchBody(content))
	if body != "" && body != "(no output)" {
		return false
	}
	return auditPiSearchProbe(call)
}

func parsePiAuditUsage(value any, idRaw any, line int, rel string, state *auditParseState, refusals *[]AuditRefusalRow) {
	state.usageSeen++
	usage, ok := value.(map[string]any)
	if !ok {
		*refusals = append(*refusals, newAuditRefusal(AuditSourcePi, rel, line, "pi_usage_not_object", "message.usage must be an object"))
		return
	}
	input, err := auditRequiredInt(usage, "input")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourcePi, rel, line, "pi_usage_input_invalid", err.Error()))
		return
	}
	output, err := auditRequiredInt(usage, "output")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourcePi, rel, line, "pi_usage_output_invalid", err.Error()))
		return
	}
	cacheRead, err := auditOptionalInt(usage, "cacheRead")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourcePi, rel, line, "pi_usage_cache_read_invalid", err.Error()))
		return
	}
	cacheWrite, err := auditOptionalInt(usage, "cacheWrite")
	if err != nil {
		*refusals = append(*refusals, newAuditRefusal(AuditSourcePi, rel, line, "pi_usage_cache_write_invalid", err.Error()))
		return
	}
	tokens := AuditTokens{InputTokens: input, OutputTokens: output, CacheReadTokens: cacheRead, CacheCreateTokens: cacheWrite}
	id, _ := idRaw.(string)
	if id == "" {
		id = "line:" + strconv.Itoa(line)
	}
	if previous, seen := state.claudeUsageByID[id]; seen {
		state.usageDuplicates++
		if previous != tokens {
			*refusals = append(*refusals, newAuditRefusal(AuditSourcePi, rel, line, "pi_duplicate_usage_mismatch", "duplicate message id carries different usage"))
			return
		}
		state.usageExact++
		return
	}
	state.claudeUsageByID[id] = tokens
	state.usageExact++
	state.row.Tokens.add(tokens)
	state.row.UsageRecords++
}

func auditRequiredInt(object map[string]any, key string) (int64, error) {
	value, ok := object[key]
	if !ok {
		return 0, fmt.Errorf("%s is missing", key)
	}
	return auditAnyInt(value)
}

func auditOptionalInt(object map[string]any, key string) (int64, error) {
	value, ok := object[key]
	if !ok || value == nil {
		return 0, nil
	}
	return auditAnyInt(value)
}

func auditAnyInt(value any) (int64, error) {
	var number int64
	switch typed := value.(type) {
	case json.Number:
		parsed, err := typed.Int64()
		if err != nil {
			return 0, fmt.Errorf("must be an integer")
		}
		number = parsed
	case int:
		number = int64(typed)
	case int64:
		number = typed
	case float64:
		if math.Trunc(typed) != typed || typed > math.MaxInt64 {
			return 0, fmt.Errorf("must be an integer")
		}
		number = int64(typed)
	default:
		return 0, fmt.Errorf("must be a non-negative integer")
	}
	if number < 0 {
		return 0, fmt.Errorf("must be a non-negative integer")
	}
	return number, nil
}

func auditCanonicalArgs(value any) string {
	if text, ok := value.(string); ok {
		var decoded any
		decoder := json.NewDecoder(strings.NewReader(text))
		decoder.UseNumber()
		if decoder.Decode(&decoded) == nil {
			return auditCanonicalJSON(decoded)
		}
		return auditNormalizedHead(text, 1000)
	}
	return auditCanonicalJSON(value)
}

func auditCanonicalJSON(value any) string {
	encoded, err := json.Marshal(value)
	if err != nil {
		return "<unencodable>"
	}
	return string(encoded)
}

func auditText(value any) string {
	switch typed := value.(type) {
	case string:
		return typed
	case []any:
		var builder strings.Builder
		for _, child := range typed {
			builder.WriteString(auditText(child))
			builder.WriteByte(' ')
		}
		return builder.String()
	case map[string]any:
		for _, key := range []string{"text", "content", "output", "result"} {
			if child, ok := typed[key]; ok {
				return auditText(child)
			}
		}
		return auditCanonicalJSON(typed)
	default:
		return fmt.Sprint(value)
	}
}

func auditNormalizedHead(value string, limit int) string {
	value = strings.Join(strings.Fields(value), " ")
	if len(value) > limit {
		value = value[:limit]
	}
	return value
}

func auditPercentile(values []int64, percentile float64) *int64 {
	if len(values) == 0 {
		return nil
	}
	sorted := append([]int64(nil), values...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	index := int(math.Round((percentile / 100) * float64(len(sorted)-1)))
	if index < 0 {
		index = 0
	}
	if index >= len(sorted) {
		index = len(sorted) - 1
	}
	value := sorted[index]
	return &value
}
