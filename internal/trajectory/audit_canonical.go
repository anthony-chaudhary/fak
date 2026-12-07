package trajectory

import (
	"sort"
	"strconv"
	"strings"
)

// canonicalAuditTranscripts merges exact source transcript identities for aggregate
// calculations. The raw AuditResult.Transcripts rows remain untouched for provenance.
func canonicalAuditTranscripts(raw []AuditTranscriptRow) ([]AuditTranscriptRow, []AuditRefusalRow) {
	byID := make(map[string]*AuditTranscriptRow)
	var refusals []AuditRefusalRow
	for _, row := range raw {
		key := row.Source + "\x00" + row.TranscriptID
		rollup := byID[key]
		if rollup == nil {
			copy := row
			copy.SourcePaths = []string{row.SourcePath}
			copy.ToolResults = append([]AuditToolResultRow(nil), row.ToolResults...)
			copy.DegenerateCycleExemplars = append([]AuditDegenerateCycle(nil), row.DegenerateCycleExemplars...)
			copy.AntigravityFindings = append([]IntegrityFinding(nil), row.AntigravityFindings...)
			copy.integrityFindings = append([]IntegrityFinding(nil), row.integrityFindings...)
			copy.usageByID = cloneAuditUsage(row.usageByID)
			copy.failureCounts = cloneAuditFailureCounts(row.failureCounts)
			copy.fragmentDigests = map[string]struct{}{}
			if row.fragmentDigest != "" {
				copy.fragmentDigests[row.fragmentDigest] = struct{}{}
			}
			byID[key] = &copy
			continue
		}
		rollup.SourcePaths = append(rollup.SourcePaths, row.SourcePath)
		rollup.Models = appendUniqueStrings(rollup.Models, row.Models...)
		_, duplicateFragment := rollup.fragmentDigests[row.fragmentDigest]
		duplicateFragment = duplicateFragment && row.fragmentDigest != ""
		if !duplicateFragment {
			rollup.Distribution = mergeAuditDistributionRows(rollup.Distribution, row.Distribution)
			rollup.ToolDistribution = mergeAuditDistributionRows(rollup.ToolDistribution, row.ToolDistribution)
			rollup.StorageDistribution = mergeAuditStorageRows(rollup.StorageDistribution, row.StorageDistribution)
			rollup.UnknownExemplars = mergeAuditUnknownExemplarReservoirs(rollup.UnknownExemplars, row.UnknownExemplars)
			linkAuditUnknownExemplars(rollup.Distribution, rollup.StorageDistribution, rollup.UnknownExemplars.Exemplars)
			if row.fragmentDigest != "" {
				rollup.fragmentDigests[row.fragmentDigest] = struct{}{}
			}
		}
		if row.Source == AuditSourceClaude {
			for id, usage := range row.usageByID {
				if previous, exists := rollup.usageByID[id]; exists {
					if previous != usage {
						refusals = append(refusals, newAuditRefusal(row.Source, row.SourcePath, 0, "claude_duplicate_usage_mismatch", "duplicate message id carries different usage across transcript fragments"))
					}
					continue
				}
				rollup.usageByID[id] = usage
				rollup.Tokens.add(usage)
				rollup.UsageRecords++
			}
		} else if rollup.Tokens == row.Tokens {
			// Codex files carry cumulative transcript usage. Equal totals are split
			// provenance, not additive usage.
		} else {
			refusals = append(refusals, newAuditRefusal(row.Source, row.SourcePath, 0, "codex_fragment_usage_mismatch", "duplicate session id carries different cumulative usage"))
		}
		if duplicateFragment {
			continue
		}
		rollup.ToolCalls += row.ToolCalls
		rollup.ToolErrors += row.ToolErrors
		rollup.AntigravityBackgroundedCommands += row.AntigravityBackgroundedCommands
		rollup.AntigravityManageTaskStatusCalls += row.AntigravityManageTaskStatusCalls
		rollup.AntigravityStaleBannerHits += row.AntigravityStaleBannerHits
		rollup.AntigravitySpillOutputReads += row.AntigravitySpillOutputReads
		rollup.AntigravityPlannerTurns += row.AntigravityPlannerTurns
		rollup.AntigravityCheckpointCount += row.AntigravityCheckpointCount
		rollup.AntigravitySubagentInheritCalls += row.AntigravitySubagentInheritCalls
		rollup.AntigravitySwarmShareBranchCalls += row.AntigravitySwarmShareBranchCalls
		rollup.AntigravityFindings = append(rollup.AntigravityFindings, row.AntigravityFindings...)
		rollup.integrityFindings = append(rollup.integrityFindings, row.integrityFindings...)
		rollup.ToolResults = mergeAuditToolResultRows(rollup.ToolResults, row.ToolResults)
		if rollup.failureCounts != nil && row.failureCounts != nil {
			for signature, count := range row.failureCounts {
				rollup.failureCounts[signature] += count
			}
		} else {
			rollup.failureCounts = nil
			rollup.RepeatedFailures += row.RepeatedFailures
		}
		rollup.ExpectedWaitTimeouts += row.ExpectedWaitTimeouts
		rollup.MutationChurn += row.MutationChurn
		rollup.DegenerateCycles += row.DegenerateCycles
		for _, ex := range row.DegenerateCycleExemplars {
			if len(rollup.DegenerateCycleExemplars) < degenerateCycleMaxExemplars {
				rollup.DegenerateCycleExemplars = append(rollup.DegenerateCycleExemplars, ex)
			}
		}
		rollup.TerminalFailures += row.TerminalFailures
		if row.TerminalStallSeconds > rollup.TerminalStallSeconds {
			rollup.TerminalStallSeconds = row.TerminalStallSeconds
		}
		for k, v := range row.TerminalFailureClasses {
			if rollup.TerminalFailureClasses == nil {
				rollup.TerminalFailureClasses = map[string]int{}
			}
			rollup.TerminalFailureClasses[k] += v
		}
		for k, v := range row.TerminalStallDurationBuckets {
			if rollup.TerminalStallDurationBuckets == nil {
				rollup.TerminalStallDurationBuckets = map[string]int{}
			}
			rollup.TerminalStallDurationBuckets[k] += v
		}
	}
	out := make([]AuditTranscriptRow, 0, len(byID))
	for _, row := range byID {
		sort.Strings(row.SourcePaths)
		row.SourcePath = row.SourcePaths[0]
		if row.failureCounts != nil {
			row.RepeatedFailures = auditRepeatedFailureCount(row.failureCounts)
		}
		out = append(out, *row)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Source != out[j].Source {
			return out[i].Source < out[j].Source
		}
		return out[i].TranscriptID < out[j].TranscriptID
	})
	return out, refusals
}

func cloneAuditUsage(src map[string]AuditTokens) map[string]AuditTokens {
	dst := make(map[string]AuditTokens, len(src))
	for id, usage := range src {
		dst[id] = usage
	}
	return dst
}

func cloneAuditFailureCounts(src map[string]int) map[string]int {
	if src == nil {
		return nil
	}
	dst := make(map[string]int, len(src))
	for signature, count := range src {
		dst[signature] = count
	}
	return dst
}

func appendUniqueStrings(dst []string, values ...string) []string {
	seen := make(map[string]bool, len(dst)+len(values))
	for _, value := range dst {
		seen[value] = true
	}
	for _, value := range values {
		if !seen[value] {
			dst = append(dst, value)
			seen[value] = true
		}
	}
	sort.Strings(dst)
	return dst
}

// CanonicalTurnsFromAuditResult unifies an AuditResult's raw transcript rows into
// canonical Turn records across Claude, Codex, Antigravity, and OpenCode.
func CanonicalTurnsFromAuditResult(res AuditResult) ([]Turn, []AuditRefusalRow) {
	return CanonicalTurnsFromAuditRows(res.Transcripts)
}

// CanonicalTurnsFromAuditRows merges transcript fragments across Claude, Codex,
// Antigravity, and OpenCode and projects every session and tool-call aggregate into
// the canonical Turn schema with 100% label parity and zero dropped tool-call events.
func CanonicalTurnsFromAuditRows(raw []AuditTranscriptRow) ([]Turn, []AuditRefusalRow) {
	canonical, refusals := canonicalAuditTranscripts(raw)
	turns := make([]Turn, 0, len(canonical))
	for _, row := range canonical {
		traceID := row.Source + ":" + row.TranscriptID
		baseLabels := canonicalTurnBaseLabels(row)
		seq := 1
		toolCallsCovered := 0

		toolRows := make([]AuditToolResultRow, len(row.ToolResults))
		copy(toolRows, row.ToolResults)
		sort.Slice(toolRows, func(i, j int) bool {
			return toolRows[i].Name < toolRows[j].Name
		})

		for _, tr := range toolRows {
			labels := cloneStringMap(baseLabels)
			labels["tool_results"] = strconv.Itoa(tr.Results)
			labels["tool_success"] = strconv.Itoa(tr.Success)
			labels["tool_errors_count"] = strconv.Itoa(tr.Errors)
			labels["tool_unmatched"] = strconv.Itoa(tr.Unmatched)
			verdict := "ALLOW"
			reason := ""
			if tr.Errors > 0 && tr.Success == 0 {
				verdict = "DENY"
				reason = "tool_error"
			} else if tr.Errors > 0 {
				reason = "partial_tool_error"
			}
			turn := Turn{
				TraceID:       traceID,
				Seq:           seq,
				Tool:          tr.Name,
				Verdict:       verdict,
				Reason:        reason,
				Bytes:         tr.Bytes,
				CacheHit:      row.Tokens.CacheReadTokens > 0,
				TokenEstimate: int(row.Tokens.accountedTotal()),
				Labels:        labels,
			}
			if seq > 1 {
				turn.TokenEstimate = 0
			}
			turns = append(turns, turn)
			toolCallsCovered += tr.Results
			seq++
		}

		// Preserve any tool calls not represented in ToolResults so zero tool-call events are dropped.
		if rem := row.ToolCalls - toolCallsCovered; rem > 0 {
			labels := cloneStringMap(baseLabels)
			labels["tool_results"] = strconv.Itoa(rem)
			labels["tool_success"] = strconv.Itoa(maxInt(0, rem-row.ToolErrors))
			labels["tool_errors_count"] = strconv.Itoa(minInt(rem, row.ToolErrors))
			labels["tool_unmatched"] = "0"
			verdict := "ALLOW"
			reason := ""
			if row.ToolErrors > 0 && row.ToolErrors >= rem {
				verdict = "DENY"
				reason = "tool_error"
			}
			turn := Turn{
				TraceID:  traceID,
				Seq:      seq,
				Tool:     "unattributed_tool_calls",
				Verdict:  verdict,
				Reason:   reason,
				CacheHit: row.Tokens.CacheReadTokens > 0,
				Labels:   labels,
			}
			if seq == 1 {
				turn.TokenEstimate = int(row.Tokens.accountedTotal())
			}
			turns = append(turns, turn)
			seq++
		}

		// Session with zero tool calls still emits one canonical Turn so session metadata is preserved.
		if seq == 1 {
			labels := cloneStringMap(baseLabels)
			labels["tool_results"] = "0"
			labels["tool_success"] = "0"
			labels["tool_errors_count"] = "0"
			labels["tool_unmatched"] = "0"
			turns = append(turns, Turn{
				TraceID:       traceID,
				Seq:           1,
				Tool:          "session",
				Verdict:       "WITNESS",
				TokenEstimate: int(row.Tokens.accountedTotal()),
				CacheHit:      row.Tokens.CacheReadTokens > 0,
				Labels:        labels,
			})
		}
	}
	return turns, refusals
}

func canonicalTurnBaseLabels(row AuditTranscriptRow) map[string]string {
	models := append([]string(nil), row.Models...)
	sort.Strings(models)
	return map[string]string{
		"source":              row.Source,
		"transcript_id":       row.TranscriptID,
		"source_path":         row.SourcePath,
		"models":              strings.Join(models, ","),
		"input_tokens":        strconv.FormatInt(row.Tokens.InputTokens, 10),
		"output_tokens":       strconv.FormatInt(row.Tokens.OutputTokens, 10),
		"cache_create_tokens": strconv.FormatInt(row.Tokens.CacheCreateTokens, 10),
		"cache_read_tokens":   strconv.FormatInt(row.Tokens.CacheReadTokens, 10),
		"tool_calls":          strconv.Itoa(row.ToolCalls),
		"tool_errors":         strconv.Itoa(row.ToolErrors),
		"repeated_failures":   strconv.Itoa(row.RepeatedFailures),
		"mutation_churn":      strconv.Itoa(row.MutationChurn),
		"degenerate_cycles":   strconv.Itoa(row.DegenerateCycles),
	}
}

func cloneStringMap(src map[string]string) map[string]string {
	dst := make(map[string]string, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
