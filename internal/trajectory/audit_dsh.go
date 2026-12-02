package trajectory

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// ErrTrajectorySchemaRefused indicates a transcript or session-log shape that
// cannot be represented without estimation and must fail closed.
var ErrTrajectorySchemaRefused = errors.New("TRAJECTORY_SCHEMA_REFUSED")

// DSHSessionStats captures per-session turn, step, wall-time, and sub-call
// metrics derived from durable DSH JSONL session logs.
type DSHSessionStats struct {
	Turns        int   `json:"turns"`
	Steps        int   `json:"steps"`
	LLMMs        int64 `json:"llm_ms"`
	ToolMs       int64 `json:"tool_ms"`
	TTFTMs       int64 `json:"ttft_ms"`
	TTFTSteps    int   `json:"ttft_steps"`
	DecodeMs     int64 `json:"decode_ms"`
	DecodeTokens int64 `json:"decode_tokens"`
	SubCalls     int   `json:"sub_calls"`
	MaxSubDepth  int   `json:"max_sub_depth"`
}

// DSHSessionLogAdapter ingests DSH JSONL session logs into normalized
// trajectory events with strict schema refusal on unknown shapes.
type DSHSessionLogAdapter struct{}

func (DSHSessionLogAdapter) Name() string       { return "dsh-session-log-jsonl" }
func (DSHSessionLogAdapter) Version() string    { return "1" }
func (DSHSessionLogAdapter) SourceType() string { return "dsh-session-log-jsonl" }

var dshEventMeanings = map[string]exportMeaning{
	"session/header":   {EventRunLifecycle, "started"},
	"session/end-seed": {EventCheckpoint, "saved"},
	"turn/start":       {EventRunLifecycle, "turn_started"},
	"turn/end":         {EventRunLifecycle, "turn_completed"},
	"step/start":       {EventRunLifecycle, "step_started"},
	"step/end":         {EventRunLifecycle, "step_completed"},
	"user/message":     {EventMessage, "completed"},
	"assistant/message": {
		EventMessage, "completed",
	},
	"llm/retry":          {EventObservation, "retry"},
	"tool/call":          {EventTool, "proposed"},
	"tool/result":        {EventTool, "completed"},
	"subagent/catalog":   {EventObservation, "subagent_catalog"},
	"subagent/call":      {EventTool, "subcall_started"},
	"subagent/result":    {EventTool, "subcall_completed"},
	"trajectory/subcall": {EventTool, "subcall"},
}

type dshRow struct {
	Type           string          `json:"type"`
	Kind           string          `json:"kind"`
	ID             string          `json:"id"`
	EventID        string          `json:"eventId"`
	SessionID      string          `json:"sessionId"`
	SessionIDSnake string          `json:"session_id"`
	Version        any             `json:"version"`
	FormatVersion  any             `json:"formatVersion"`
	Timestamp      string          `json:"timestamp"`
	Ts             string          `json:"ts"`
	Seq            uint64          `json:"seq"`
	TurnID         string          `json:"turnId"`
	StepID         string          `json:"stepId"`
	CallID         string          `json:"callId"`
	ToolName       string          `json:"toolName"`
	Name           string          `json:"name"`
	Model          string          `json:"model"`
	Status         string          `json:"status"`
	IsError        bool            `json:"isError"`
	Error          string          `json:"error"`
	IsSeeded       bool            `json:"isSeeded"`
	Depth          int             `json:"depth"`
	ParentStepID   string          `json:"parentStepId"`
	LLMMs          int64           `json:"llmMs"`
	ToolMs         int64           `json:"toolMs"`
	TTFTMs         int64           `json:"ttftMs"`
	DecodeMs       int64           `json:"decodeMs"`
	DurationMs     int64           `json:"durationMs"`
	Content        any             `json:"content"`
	Args           any             `json:"args"`
	Input          any             `json:"input"`
	Usage          json.RawMessage `json:"usage"`
	Payload        json.RawMessage `json:"payload"`
}

func (r *dshRow) eventType() string {
	if t := strings.TrimSpace(r.Type); t != "" {
		return t
	}
	if k := strings.TrimSpace(r.Kind); k != "" {
		return k
	}
	if r.Version != nil || r.FormatVersion != nil || r.IsSeeded {
		return "session/header"
	}
	return ""
}

func (r *dshRow) resolveVersion() (int, bool, error) {
	raw := r.Version
	if raw == nil {
		raw = r.FormatVersion
	}
	if raw == nil {
		return 0, false, nil
	}
	switch v := raw.(type) {
	case float64:
		iv := int(v)
		if float64(iv) != v || iv < 0 || iv > 4 {
			return 0, true, fmt.Errorf("%w: unsupported DSH format version %v", ErrTrajectorySchemaRefused, v)
		}
		return iv, true, nil
	case string:
		trimmed := strings.TrimPrefix(strings.TrimSpace(strings.ToLower(v)), "v")
		iv, err := strconv.Atoi(trimmed)
		if err != nil || iv < 0 || iv > 4 {
			return 0, true, fmt.Errorf("%w: unsupported DSH format version %q", ErrTrajectorySchemaRefused, v)
		}
		return iv, true, nil
	default:
		return 0, true, fmt.Errorf("%w: invalid DSH format version type %T", ErrTrajectorySchemaRefused, raw)
	}
}

func (r *dshRow) resolveSessionID() string {
	return firstExportValue(r.SessionID, r.SessionIDSnake)
}

func (r *dshRow) resolveEventID() string {
	return firstExportValue(r.ID, r.EventID)
}

func (r *dshRow) resolveTimestamp() string {
	return firstExportValue(r.Timestamp, r.Ts)
}

func (r *dshRow) resolveToolName() string {
	return firstExportValue(r.ToolName, r.Name)
}

// Ingest parses a DSH JSONL session log into normalized trajectory events and a
// fidelity receipt. Unknown format versions or event types fail closed with
// ErrTrajectorySchemaRefused. Malformed JSON lines are counted in the receipt
// and skipped so callers can inspect partial recovery vs refusal.
func (a DSHSessionLogAdapter) Ingest(data []byte) ([]Event, FidelityReceipt, error) {
	receipt := newReceipt(a.SourceType(), a.Name(), a.Version(), data)
	var events []Event
	sessionID := ""
	var schemaErr error

	_ = scanJSONL(data, func(index int, line []byte) error {
		var row dshRow
		if err := json.Unmarshal(line, &row); err != nil {
			receipt.InputRecords++
			receipt.MalformedRecord++
			return nil
		}
		receipt.InputRecords++

		if _, hasVer, err := row.resolveVersion(); err != nil {
			schemaErr = err
			return err
		} else if hasVer && sessionID == "" {
			sessionID = row.resolveSessionID()
		}

		evType := row.eventType()
		meaning, ok := dshEventMeanings[evType]
		if !ok {
			receipt.UnknownKinds[evType]++
			schemaErr = fmt.Errorf("%w: unknown DSH event type %q at line %d", ErrTrajectorySchemaRefused, evType, index+1)
			return schemaErr
		}

		if sid := row.resolveSessionID(); sid != "" && sessionID == "" {
			sessionID = sid
		}
		if sessionID == "" {
			sessionID = a.SourceType() + ":" + strings.TrimPrefix(receipt.SourceDigest, "sha256:")[:16]
		}

		payload := row.Payload
		if len(payload) == 0 || string(payload) == "null" {
			payload = line
		}
		stamp, synthetic := nativeTime(row.resolveTimestamp(), index)
		if synthetic {
			receipt.SyntheticTimes++
		}
		seq := row.Seq
		if seq == 0 {
			seq = uint64(index + 1)
		}
		eventID := canonicalEventID(a.Name(), index, row.resolveEventID())
		event := Event{
			Schema:         EventSchema,
			ID:             eventID,
			ConversationID: sessionID,
			Kind:           meaning.kind,
			Action:         meaning.action,
			Timestamp:      stamp,
			Sequence:       seq,
			Visibility:     VisibilityOperator,
			Source: EventSource{
				Type:           a.SourceType(),
				SessionID:      sessionID,
				EventID:        row.resolveEventID(),
				OrderingKey:    fmt.Sprint(seq),
				RawDigest:      digestBytes(line),
				Adapter:        a.Name(),
				AdapterVersion: a.Version(),
			},
			Payload: payload,
		}
		if err := event.Validate(); err != nil {
			schemaErr = err
			return err
		}
		events = append(events, event)
		return nil
	})

	if schemaErr != nil {
		receipt.EmittedEvents = len(events)
		_ = finishReceipt(&receipt, events)
		return events, receipt, schemaErr
	}
	if err := finishReceipt(&receipt, events); err != nil {
		return events, receipt, err
	}
	return events, receipt, nil
}

// ComputeDSHSessionStats folds DSH JSONL session-log rows into per-session
// turn, step, wall-time, sub-call, and disjoint token totals.
func ComputeDSHSessionStats(data []byte) (DSHSessionStats, AuditTokens, []string, error) {
	var stats DSHSessionStats
	var tokens AuditTokens
	modelSet := map[string]struct{}{}
	seenTurns := map[string]struct{}{}
	pendingCalls := map[string]struct{}{}
	subDepth := 0

	var schemaErr error
	_ = scanJSONL(data, func(index int, line []byte) error {
		var row dshRow
		if err := json.Unmarshal(line, &row); err != nil {
			return nil
		}
		if _, _, err := row.resolveVersion(); err != nil {
			schemaErr = err
			return err
		}
		evType := row.eventType()
		if _, ok := dshEventMeanings[evType]; !ok {
			schemaErr = fmt.Errorf("%w: unknown DSH event type %q at line %d", ErrTrajectorySchemaRefused, evType, index+1)
			return schemaErr
		}
		if row.Model != "" {
			modelSet[row.Model] = struct{}{}
		}
		switch evType {
		case "step/end":
			stats.Steps++
			if row.TurnID != "" {
				seenTurns[row.TurnID] = struct{}{}
			}
		case "turn/end":
			if row.TurnID == "" {
				stats.Turns++
			}
			pendingCalls = map[string]struct{}{}
		case "assistant/message":
			stats.LLMMs += row.LLMMs
			if row.TTFTMs > 0 {
				stats.TTFTMs += row.TTFTMs
				stats.TTFTSteps++
			}
			t, err := parseDSHUsage(row.Usage)
			if err != nil {
				schemaErr = err
				return err
			}
			tokens.add(t)
			if row.DecodeMs > 0 && t.OutputTokens > 0 {
				stats.DecodeMs += row.DecodeMs
				stats.DecodeTokens += t.OutputTokens
			}
		case "tool/call":
			if row.CallID != "" {
				pendingCalls[row.CallID] = struct{}{}
			}
		case "tool/result":
			if row.CallID != "" {
				delete(pendingCalls, row.CallID)
			}
			dur := row.ToolMs
			if dur == 0 {
				dur = row.DurationMs
			}
			stats.ToolMs += dur
		case "subagent/call", "trajectory/subcall":
			stats.SubCalls++
			subDepth++
			if row.Depth > subDepth {
				subDepth = row.Depth
			}
			if subDepth > stats.MaxSubDepth {
				stats.MaxSubDepth = subDepth
			}
		case "subagent/result":
			if subDepth > 0 {
				subDepth--
			}
		}
		return nil
	})
	if schemaErr != nil {
		return stats, tokens, nil, schemaErr
	}
	if len(seenTurns) > stats.Turns {
		stats.Turns = len(seenTurns)
	}
	models := make([]string, 0, len(modelSet))
	for m := range modelSet {
		models = append(models, m)
	}
	sort.Strings(models)
	return stats, tokens, models, nil
}

func parseDSHUsage(raw json.RawMessage) (AuditTokens, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return AuditTokens{}, nil
	}
	var m map[string]any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&m); err != nil {
		return AuditTokens{}, fmt.Errorf("%w: invalid DSH usage object: %v", ErrTrajectorySchemaRefused, err)
	}
	in := firstDSHInt(m, "input_tokens", "inputTokens")
	out := firstDSHInt(m, "output_tokens", "outputTokens")
	cc := firstDSHInt(m, "cache_create_tokens", "cacheCreationInputTokens", "cache_creation_input_tokens")
	cr := firstDSHInt(m, "cache_read_tokens", "cacheReadInputTokens", "cache_read_input_tokens")
	return AuditTokens{
		InputTokens:       in,
		OutputTokens:      out,
		CacheCreateTokens: cc,
		CacheReadTokens:   cr,
	}, nil
}

func firstDSHInt(m map[string]any, keys ...string) int64 {
	for _, k := range keys {
		val, ok := m[k]
		if !ok || val == nil {
			continue
		}
		switch n := val.(type) {
		case json.Number:
			if v, err := n.Int64(); err == nil {
				return v
			}
		case float64:
			return int64(n)
		}
	}
	return 0
}

func parseDSHAuditFile(path, rel string, denominator *AuditDenominatorRow) (AuditTranscriptRow, []AuditRefusalRow, []int64, []QwenToolErrorEvent, error) {
	file, err := os.Open(path)
	if err != nil {
		return AuditTranscriptRow{}, nil, nil, nil, fmt.Errorf("trajectory audit: open DSH transcript: %w", err)
	}
	defer file.Close()

	transcriptID := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	if parent := filepath.Base(filepath.Dir(path)); parent != "" && parent != "." && parent != ".." {
		if strings.HasPrefix(filepath.Base(path), "session") {
			transcriptID = parent
		}
	}

	row := AuditTranscriptRow{
		Schema:          AuditSchema,
		Kind:            "session",
		Source:          AuditSourceDSH,
		TranscriptID:    transcriptID,
		SourcePath:      rel,
		BuildIdentities: []AuditBuildIdentity{{Harness: AuditSourceDSH}},
	}

	var refusals []AuditRefusalRow
	models := map[string]struct{}{}
	failureCounts := map[string]int{}
	seenCalls := map[string]string{}
	seenCallObjs := map[string]auditToolCall{}
	integrityEnabled := IsAuditIntegrityEnabled()
	integrity := newAuditIntegrityTracker()
	hasher := sha256.New()

	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 64*1024), auditMaxLineBytes)
	lineNum := 0
	for scanner.Scan() {
		lineNum++
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		_, _ = hasher.Write(line)
		_, _ = hasher.Write([]byte{'\n'})
		denominator.Records++

		var parsed dshRow
		if err := json.Unmarshal(line, &parsed); err != nil {
			denominator.RefusedRecords++
			refusals = append(refusals, newAuditRefusal(AuditSourceDSH, rel, lineNum, "malformed_json", err.Error()))
			continue
		}
		if _, _, err := parsed.resolveVersion(); err != nil {
			denominator.RefusedRecords++
			refusals = append(refusals, newAuditRefusal(AuditSourceDSH, rel, lineNum, "TRAJECTORY_SCHEMA_REFUSED", err.Error()))
			continue
		}
		evType := parsed.eventType()
		if _, ok := dshEventMeanings[evType]; !ok {
			denominator.RefusedRecords++
			refusals = append(refusals, newAuditRefusal(AuditSourceDSH, rel, lineNum, "TRAJECTORY_SCHEMA_REFUSED", fmt.Sprintf("unknown DSH event type %q", evType)))
			continue
		}
		denominator.RecordTypes[evType]++
		if sid := parsed.resolveSessionID(); sid != "" {
			row.TranscriptID = sid
		}
		if parsed.Model != "" {
			models[parsed.Model] = struct{}{}
		}
		if evType == "assistant/message" && len(parsed.Usage) > 0 && string(parsed.Usage) != "null" {
			denominator.UsageRecordsSeen++
			tokens, uErr := parseDSHUsage(parsed.Usage)
			if uErr != nil {
				denominator.RefusedRecords++
				refusals = append(refusals, newAuditRefusal(AuditSourceDSH, rel, lineNum, "TRAJECTORY_SCHEMA_REFUSED", uErr.Error()))
				continue
			}
			denominator.UsageRecordsExact++
			denominator.UsageRecordsApplied++
			row.Tokens.add(tokens)
			row.UsageRecords++
		}
		if evType == "tool/call" || evType == "subagent/call" || evType == "trajectory/subcall" {
			row.ToolCalls++
			tName := parsed.resolveToolName()
			if parsed.CallID != "" {
				seenCalls[parsed.CallID] = tName
			}
			if integrityEnabled {
				rawArgs := parsed.Args
				if rawArgs == nil {
					rawArgs = parsed.Input
				}
				callObj := auditToolCall{name: tName, args: auditCanonicalArgs(rawArgs), target: auditMutationTarget(tName, rawArgs)}
				if parsed.CallID != "" {
					seenCallObjs[parsed.CallID] = callObj
				}
				integrity.observeToolCall(callObj.name, callObj.args, callObj.target, lineNum)
			}
		}
		if evType == "tool/result" || evType == "subagent/result" {
			isErr := parsed.IsError || strings.EqualFold(parsed.Status, "error") || strings.TrimSpace(parsed.Error) != ""
			if integrityEnabled {
				callObj := seenCallObjs[parsed.CallID]
				if callObj.name == "" {
					callObj.name = parsed.resolveToolName()
				}
				outText := auditText(parsed.Content)
				if strings.TrimSpace(outText) == "" {
					outText = parsed.Error
				}
				integrity.observeToolResult(callObj, isErr, outText, lineNum)
			}
			if isErr {
				row.ToolErrors++
				toolName := parsed.resolveToolName()
				if toolName == "" && parsed.CallID != "" {
					toolName = seenCalls[parsed.CallID]
				}
				if toolName != "" {
					failureCounts[toolName]++
				}
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return AuditTranscriptRow{}, nil, nil, nil, fmt.Errorf("trajectory audit: scan DSH transcript: %w", err)
	}

	row.Models = make([]string, 0, len(models))
	for m := range models {
		row.Models = append(row.Models, m)
	}
	sort.Strings(row.Models)
	for _, c := range failureCounts {
		if c >= 2 {
			row.RepeatedFailures += c - 1
		}
	}
	if integrityEnabled {
		row.integrityFindings = integrity.finalize(AuditSourceDSH, row.TranscriptID)
	}
	row.fragmentDigest = hex.EncodeToString(hasher.Sum(nil))
	return row, refusals, nil, nil, nil
}
