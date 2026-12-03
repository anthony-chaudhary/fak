package providerjobaccounting

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"slices"
)

// SchemaName is the closed schema identifier every ledger record must carry.
const SchemaName = "fak-provider-job-accounting/1"

// IssueID is the issue whose contract defines the record set.
const IssueID = "#9575"

// ContextBuckets are the only workload context sizes the contract admits.
var ContextBuckets = []int{35000, 64000, 128000, 200000}

// WorkloadRatios are the only input-to-output ratios the contract admits.
var WorkloadRatios = []int{200, 300}

// RawCounterKeys is the closed counter set a job receipt must spell out,
// with an explicit null when the provider did not report the metric.
var RawCounterKeys = []string{
	"input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens",
	"reasoning_tokens", "tool_calls", "search_calls", "container_sessions",
	"request_attempts", "provider_reported_cost_usd",
}

// ReadLedger decodes a JSONL ledger: one object per line. Empty lines and a
// record-less input are rejected rather than silently skipped.
func ReadLedger(r io.Reader) ([]map[string]any, error) {
	var records []map[string]any
	scanner := bufio.NewScanner(r)
	for line := 1; scanner.Scan(); line++ {
		if len(scanner.Bytes()) == 0 {
			return nil, fmt.Errorf("line %d is empty", line)
		}
		var record map[string]any
		if err := json.Unmarshal(scanner.Bytes(), &record); err != nil {
			return nil, fmt.Errorf("line %d: %w", line, err)
		}
		records = append(records, record)
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if len(records) == 0 {
		return nil, fmt.Errorf("ledger has no records")
	}
	return records, nil
}

// ValidateLedger checks the whole ledger: closed schema/issue constants,
// unique record ids, correction ordering, and each record against the rules
// of its record_kind.
func ValidateLedger(records []map[string]any) error {
	seen := make(map[string]struct{}, len(records))
	for i, record := range records {
		if record["schema"] != SchemaName || record["issue"] != IssueID {
			return fmt.Errorf("record %d has wrong schema or issue", i+1)
		}
		id, ok := record["record_id"].(string)
		if !ok || id == "" {
			return fmt.Errorf("record %d has no record_id", i+1)
		}
		if _, duplicate := seen[id]; duplicate {
			return fmt.Errorf("record %d duplicates record_id %q", i+1, id)
		}
		if correction := record["corrects_record_id"]; correction != nil {
			corrects, ok := correction.(string)
			if !ok {
				return fmt.Errorf("record %q has invalid correction reference", id)
			}
			if _, earlier := seen[corrects]; !earlier {
				return fmt.Errorf("record %q correction does not reference an earlier record", id)
			}
		}
		seen[id] = struct{}{}
		if err := ValidateRecord(record); err != nil {
			return err
		}
	}
	return nil
}

// ValidateRecord checks one record against the rules of its record_kind.
func ValidateRecord(record map[string]any) error {
	id, _ := record["record_id"].(string)
	switch record["record_kind"] {
	case "official_commercial_terms":
		if _, ok := record["official_commercial_terms"].(map[string]any); !ok {
			return fmt.Errorf("terms record %q lacks official terms", id)
		}
	case "job_receipt":
		if err := validateJob(record); err != nil {
			return fmt.Errorf("job %q: %w", id, err)
		}
	case "provider_counter_observation":
		if err := validateCounterObservation(record); err != nil {
			return fmt.Errorf("provider counter observation %q: %w", id, err)
		}
	default:
		return fmt.Errorf("record %q has unsupported kind", id)
	}
	return nil
}

// validateCounterObservation enforces the counter-only scope: observed turns
// must carry the three input-side counters as numbers while every outcome
// field stays an explicit null, and no job-shaped fields may appear at all.
func validateCounterObservation(record map[string]any) error {
	if record["observation_scope"] != "counter_only_not_a_quality_qualified_job_receipt" {
		return fmt.Errorf("wrong observation scope")
	}
	turns, ok := record["turns"].([]any)
	if !ok || len(turns) == 0 {
		return fmt.Errorf("missing observed turns")
	}
	for i, value := range turns {
		turn, ok := value.(map[string]any)
		if !ok {
			return fmt.Errorf("turn %d is not an object", i+1)
		}
		for _, key := range []string{"input_tokens", "cached_input_tokens", "cache_write_input_tokens"} {
			if _, ok := number(turn[key]); !ok {
				return fmt.Errorf("turn %d lacks observed %s", i+1, key)
			}
		}
		for _, key := range []string{"output_tokens", "reasoning_tokens", "outcome", "quality_result", "elapsed_seconds", "cost_usd"} {
			if value, present := turn[key]; !present || value != nil {
				return fmt.Errorf("turn %d %s must be explicit null", i+1, key)
			}
		}
	}
	for _, forbidden := range []string{"workload_envelope", "local_job_outcome", "derived_accounting"} {
		if _, present := record[forbidden]; present {
			return fmt.Errorf("must not contain %s", forbidden)
		}
	}
	return nil
}

// validateJob enforces the job-receipt rules: closed workload envelope, the
// full raw-counter set spelled out (null when unavailable), qualified cost
// and wall time present iff completion passed quality, and both cost
// partitions summing to the attempted job cost.
func validateJob(record map[string]any) error {
	envelope, ok := record["workload_envelope"].(map[string]any)
	if !ok {
		return fmt.Errorf("missing workload envelope")
	}
	if !containsJSONNumber(ContextBuckets, envelope["context_bucket_tokens"]) {
		return fmt.Errorf("unsupported context bucket")
	}
	if !containsJSONNumber(WorkloadRatios, envelope["input_to_output_ratio"]) {
		return fmt.Errorf("unsupported workload ratio")
	}
	raw, ok := record["raw_provider_counters"].(map[string]any)
	if !ok {
		return fmt.Errorf("missing raw provider counters")
	}
	for _, key := range RawCounterKeys {
		if _, present := raw[key]; !present {
			return fmt.Errorf("raw provider counter %q must be present (null when unavailable)", key)
		}
	}
	outcome, ok := record["local_job_outcome"].(map[string]any)
	if !ok {
		return fmt.Errorf("missing local job outcome")
	}
	quality, ok := outcome["quality_gate"].(map[string]any)
	if !ok {
		return fmt.Errorf("missing quality gate")
	}
	derived, ok := record["derived_accounting"].(map[string]any)
	if !ok {
		return fmt.Errorf("missing derived accounting")
	}
	qualified := outcome["status"] == "completed" && quality["status"] == "pass"
	if qualified != (derived["quality_qualified_completed_job_cost_usd"] != nil && derived["qualified_wall_time_seconds"] != nil) {
		return fmt.Errorf("qualified cost and wall time must exist iff completion passes quality")
	}
	attempted, ok := number(derived["attempted_job_cost_usd"])
	if !ok {
		return fmt.Errorf("attempted job cost must be numeric")
	}
	for _, key := range []string{"meter_cost_usd", "phase_cost_attribution_usd"} {
		partition, ok := derived[key].(map[string]any)
		if !ok {
			return fmt.Errorf("missing %s", key)
		}
		total, complete := sumNumbers(partition)
		if complete && math.Abs(total-attempted) > 1e-9 {
			return fmt.Errorf("%s total %.12g != attempted job cost %.12g", key, total, attempted)
		}
	}
	return nil
}

func containsJSONNumber(values []int, value any) bool {
	n, ok := number(value)
	if !ok {
		return false
	}
	return slices.Contains(values, int(n)) && n == float64(int(n))
}

// number reports value as a non-negative float; JSON numbers decode to float64.
func number(value any) (float64, bool) {
	n, ok := value.(float64)
	return n, ok && n >= 0
}

// sumNumbers totals a cost partition; it reports complete=false when any entry
// is missing, null, or non-numeric so callers can skip the cross-check.
func sumNumbers(values map[string]any) (float64, bool) {
	var total float64
	for _, value := range values {
		if value == nil {
			return 0, false
		}
		n, ok := number(value)
		if !ok {
			return 0, false
		}
		total += n
	}
	return total, true
}
