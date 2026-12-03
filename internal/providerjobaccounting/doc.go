// Package providerjobaccounting implements the repository-level conformance
// contract for provider-neutral completed-job accounting artifacts defined by
// issue #9575 (docs/standards/provider-job-accounting.md).
//
// ReadLedger decodes a JSONL ledger and ValidateLedger rejects any malformed
// record, unobserved field, or inconsistent total; the `fak
// providerjobaccounting` verb (cmd/fak/providerjobaccounting.go) is the
// production call path over this API.
//
// Invariant: provider job accounting is fail-closed and deterministic. Any malformed
// records, unobserved fields, or inconsistent totals reject the ledger.
//
// Guard: ledger validation mandates explicit null counters when provider metrics are
// absent, preventing fabricated telemetry or unverified completion claims.
package providerjobaccounting
