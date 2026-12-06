package dojo

// ledger.go holds the durable, append-only history surface: one JSONL row per
// dojo tick (a flattened projection of the folded report) and the per-tick trend
// of the mean calibration error against the most recent prior row. This is the
// loop's memory — the gym answers "are our predictors getting better calibrated
// over time" only because the calibration error is trended, not re-derived from
// scratch each run. Mirrors internal/cadencereport's ledger.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/jsonlledger"
)

// MinRecalibrationSample is the minimum sample count required before admitting
// any dojo-rsi recalibration commit into DefaultLedgerRel.
const MinRecalibrationSample = 20

const GenesisHashSentinel = "genesis"

// LedgerRow is one durable, append-only history line (a flattened projection of
// the folded report, so the ledger is a self-describing time series).
type LedgerRow struct {
	Schema       string  `json:"schema"`
	Date         string  `json:"date"`
	Commit       string  `json:"commit"`
	GeneratedAt  string  `json:"generated_at"`
	Verdict      string  `json:"verdict"`
	LeverCount   int     `json:"lever_count"`
	EpisodeCount int     `json:"episode_count"`
	Measured     int     `json:"measured"`
	Calibrated   int     `json:"calibrated"`
	MeanCalibErr float64 `json:"mean_calib_err"`
	Grade        string  `json:"grade"`
	Sample       int     `json:"sample,omitempty"`
	PrevHash     string  `json:"prev_hash,omitempty"`
	Hash         string  `json:"hash,omitempty"`
}

// Trend is the per-tick delta vs the previous ledger row: did the mean
// calibration error fall (improved), rise (regressed), or hold (flat)?
type Trend struct {
	PrevDate       string  `json:"prev_date"`
	PrevCommit     string  `json:"prev_commit"`
	Direction      string  `json:"direction"` // improved | regressed | flat | new
	CalibErrFrom   float64 `json:"calib_err_from"`
	CalibErrTo     float64 `json:"calib_err_to"`
	CalibErrDelta  float64 `json:"calib_err_delta"`
	CalibratedFrom int     `json:"calibrated_from"`
	CalibratedTo   int     `json:"calibrated_to"`
	Summary        string  `json:"summary"`
}

// trendDisplayEpsilon is the smallest mean-calib-err delta the trend summary can
// render as nonzero at its %.3f precision (the rounding boundary, 0.0005). A
// change below it prints "+0.000", so the direction is reported "flat" rather
// than a regressed/improved label the operator cannot see in the numbers.
const trendDisplayEpsilon = 5e-4

// RowFromReport projects a folded report into one durable ledger row.
func RowFromReport(r Report) LedgerRow {
	return LedgerRow{
		Schema:       LedgerSchema,
		Date:         r.Date,
		Commit:       r.Commit,
		GeneratedAt:  r.GeneratedAt,
		Verdict:      r.Verdict,
		LeverCount:   r.LeverCount,
		EpisodeCount: r.EpisodeCount,
		Measured:     r.Measured,
		Calibrated:   r.Calibrated,
		MeanCalibErr: r.MeanCalibErr,
		Grade:        r.Grade,
	}
}

// ParseLedger parses an append-only JSONL ledger, tolerating blank lines and
// skipping any line that is not a valid row (so a hand-edit can't crash the
// reader). Rows are returned in file order.
func ParseLedger(content string) []LedgerRow {
	// Reject rows that are not our schema. A foreign JSONL (e.g. another tool's
	// history with its own "date" field) unmarshals cleanly into LedgerRow —
	// extra fields are dropped, Date survives — so it would otherwise pollute the
	// trend. Committed rows are written via RowFromReport, which stamps
	// Schema=LedgerSchema, so this only keeps lines that were ours.
	return jsonlledger.Parse(content, func(r LedgerRow) bool {
		return r.Schema == LedgerSchema && r.Date != ""
	})
}

// TrendVsLast computes the per-tick trend of `row` against the most recent prior
// row in `prior`. With no prior row the trend is "new" (the first tick
// establishes the series). Direction reads the mean calibration error: a fall is
// an improvement (the predictors got closer to billed reality).
func TrendVsLast(row LedgerRow, prior []LedgerRow) Trend {
	last, ok := latestBefore(row, prior)
	if !ok {
		return Trend{
			Direction:    "new",
			CalibErrTo:   row.MeanCalibErr,
			CalibratedTo: row.Calibrated,
			Summary: fmt.Sprintf("first dojo tick (mean calib-err %.3f, grade %s, %d/%d calibrated)",
				row.MeanCalibErr, row.Grade, row.Calibrated, row.Measured),
		}
	}
	delta := row.MeanCalibErr - last.MeanCalibErr
	// The direction must agree with the magnitude the summary renders at %.3f: a
	// delta that rounds to +0.000 reads as a contradiction if we still call it
	// "regressed"/"improved" (a real dogfood finding — a +0.00045 corpus drift
	// printed "calibration regressed +0.000 (0.341->0.341)"). So a change finer
	// than the displayed precision is "flat", not a direction the operator can't
	// see. trendDisplayEpsilon is the %.3f rounding boundary.
	dir := "flat"
	if delta <= -trendDisplayEpsilon {
		dir = "improved"
	} else if delta >= trendDisplayEpsilon {
		dir = "regressed"
	}
	return Trend{
		PrevDate:       last.Date,
		PrevCommit:     last.Commit,
		Direction:      dir,
		CalibErrFrom:   last.MeanCalibErr,
		CalibErrTo:     row.MeanCalibErr,
		CalibErrDelta:  delta,
		CalibratedFrom: last.Calibrated,
		CalibratedTo:   row.Calibrated,
		Summary: fmt.Sprintf("calibration %s %+.3f (%.3f->%.3f) vs %s; %d/%d episodes calibrated",
			dir, delta, last.MeanCalibErr, row.MeanCalibErr, last.Date, row.Calibrated, row.Measured),
	}
}

// latestBefore returns the most recent prior row that STRICTLY PRECEDES `row`,
// comparing by (date, then generated_at). Two rows are excluded: one with the
// exact same generated_at as `row` (idempotent re-append, mirroring the cadence
// ledger's rule), and any row that is not strictly before `row` in (date,
// generated_at) order — so a `--date` backfill (a 2026-06-20 row appended when a
// 2026-06-27 row already exists) trends against the prior 06-20 data, never the
// 06-27 FUTURE row. Without the strict-before filter, a backfill would print
// "improved ... vs 2026-06-27" while stamping a 06-20 tick — a direction computed
// against data from the future, contradicting this function's name and doc.
func latestBefore(row LedgerRow, prior []LedgerRow) (LedgerRow, bool) {
	cands := make([]LedgerRow, 0, len(prior))
	for _, p := range prior {
		if p.GeneratedAt != "" && p.GeneratedAt == row.GeneratedAt {
			continue
		}
		// Keep only rows strictly before `row`: an earlier date, or the same date
		// with an earlier generated_at. A same-date row whose generated_at does not
		// sort before `row`'s (including the empty-string case) cannot be proven to
		// precede it, so it is not a valid prior.
		if !(p.Date < row.Date || (p.Date == row.Date && p.GeneratedAt < row.GeneratedAt)) {
			continue
		}
		cands = append(cands, p)
	}
	if len(cands) == 0 {
		return LedgerRow{}, false
	}
	sort.SliceStable(cands, func(i, j int) bool {
		if cands[i].Date != cands[j].Date {
			return cands[i].Date < cands[j].Date
		}
		return cands[i].GeneratedAt < cands[j].GeneratedAt
	})
	return cands[len(cands)-1], true
}

// AppendLedgerLine renders the JSONL line for a row (no trailing newline); the
// caller appends it with a newline. Keeping the rendering pure makes the writer
// testable without touching disk.
func AppendLedgerLine(row LedgerRow) (string, error) {
	b, err := json.Marshal(row)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

// RowHash computes the deterministic SHA-256 content hash for a LedgerRow
// (excluding the Hash field itself).
func RowHash(row LedgerRow) string {
	copyRow := row
	copyRow.Hash = ""
	b, _ := json.Marshal(copyRow)
	sum := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(sum[:])
}

// ChainLedgerRow links candidate to the last row in prior via PrevHash and
// stamps its deterministic Hash.
func ChainLedgerRow(candidate LedgerRow, prior []LedgerRow) LedgerRow {
	if len(prior) > 0 {
		last := prior[len(prior)-1]
		if last.Hash != "" {
			candidate.PrevHash = last.Hash
		} else {
			candidate.PrevHash = RowHash(last)
		}
	}
	candidate.Hash = RowHash(candidate)
	return candidate
}

// VerifyLedgerChain verifies that every chained row in rows has a valid Hash
// and that consecutive chained rows link via PrevHash.
func VerifyLedgerChain(rows []LedgerRow) error {
	for i, r := range rows {
		if r.Hash == "" {
			if i > 0 && rows[i-1].Hash != "" {
				return fmt.Errorf("ledger row %d (%s): missing hash after chained row", i, r.Date)
			}
			continue
		}
		want := RowHash(r)
		if r.Hash != want {
			return fmt.Errorf("ledger row %d (%s): hash mismatch (got %s, want %s)", i, r.Date, r.Hash, want)
		}
		if i == 0 {
			if r.PrevHash != "" && r.PrevHash != GenesisHashSentinel {
				return fmt.Errorf("ledger row %d (%s): unexpected genesis prev_hash %s", i, r.Date, r.PrevHash)
			}
			continue
		}
		prevWant := rows[i-1].Hash
		if prevWant == "" {
			prevWant = RowHash(rows[i-1])
			if r.PrevHash != prevWant && r.PrevHash != GenesisHashSentinel {
				return fmt.Errorf("ledger row %d (%s): prev_hash mismatch (got %s, want %s)", i, r.Date, r.PrevHash, prevWant)
			}
			continue
		}
		if r.PrevHash != prevWant {
			return fmt.Errorf("ledger row %d (%s): prev_hash mismatch (got %s, want %s)", i, r.Date, r.PrevHash, prevWant)
		}
	}
	return nil
}

type LedgerVerifyReport struct {
	Schema      string `json:"schema"`
	Valid       bool   `json:"valid"`
	RowCount    int    `json:"row_count"`
	ChainedRows int    `json:"chained_rows"`
	LegacyRows  int    `json:"legacy_rows"`
	MerkleRoot  string `json:"merkle_root,omitempty"`
	Error       string `json:"error,omitempty"`
}

func AppendLedgerRow(prior []LedgerRow, candidate LedgerRow) (LedgerRow, string, error) {
	if err := VerifyLedgerChain(prior); err != nil {
		return LedgerRow{}, "", err
	}
	if len(prior) == 0 && candidate.PrevHash == "" {
		candidate.PrevHash = GenesisHashSentinel
	}
	chained := ChainLedgerRow(candidate, prior)
	line, err := AppendLedgerLine(chained)
	if err != nil {
		return LedgerRow{}, "", err
	}
	return chained, line, nil
}

func ParseLedgerStrict(content string) ([]LedgerRow, error) {
	var rows []LedgerRow
	for idx, raw := range strings.Split(content, "\n") {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			continue
		}
		var r LedgerRow
		if err := json.Unmarshal([]byte(trimmed), &r); err != nil {
			return nil, fmt.Errorf("ledger line %d: invalid json: %w", idx+1, err)
		}
		if r.Schema != LedgerSchema || r.Date == "" {
			return nil, fmt.Errorf("ledger line %d: invalid ledger row schema=%q date=%q", idx+1, r.Schema, r.Date)
		}
		rows = append(rows, r)
	}
	return rows, nil
}

func LedgerMerkleRoot(rows []LedgerRow) string {
	if len(rows) == 0 {
		return ""
	}
	level := make([][32]byte, len(rows))
	for i, r := range rows {
		h := r.Hash
		if h == "" {
			h = RowHash(r)
		}
		level[i] = sha256.Sum256([]byte("dojo-merkle-leaf:" + h))
	}
	for len(level) > 1 {
		next := make([][32]byte, 0, (len(level)+1)/2)
		for i := 0; i < len(level); i += 2 {
			left := level[i]
			right := left
			if i+1 < len(level) {
				right = level[i+1]
			}
			buf := make([]byte, 0, 17+64+1)
			buf = append(buf, "dojo-merkle-node:"...)
			buf = append(buf, hex.EncodeToString(left[:])...)
			buf = append(buf, ':')
			buf = append(buf, hex.EncodeToString(right[:])...)
			next = append(next, sha256.Sum256(buf))
		}
		level = next
	}
	return "sha256:" + hex.EncodeToString(level[0][:])
}

func VerifyLedger(content string) (LedgerVerifyReport, error) {
	rep := LedgerVerifyReport{Schema: "fak-dojo-ledger-verify/1"}
	rows, err := ParseLedgerStrict(content)
	if err != nil {
		rep.Error = err.Error()
		return rep, err
	}
	rep.RowCount = len(rows)
	for _, r := range rows {
		if r.Hash != "" {
			rep.ChainedRows++
		} else {
			rep.LegacyRows++
		}
	}
	if err := VerifyLedgerChain(rows); err != nil {
		rep.Error = err.Error()
		return rep, err
	}
	rep.MerkleRoot = LedgerMerkleRoot(rows)
	rep.Valid = true
	return rep, nil
}

// AdmitRecalibrationCommit enforces the append-only DefaultLedgerRel hash-chain
// and the Sample >= 20 floor before admitting a dojo-rsi recalibration commit.
func AdmitRecalibrationCommit(ledgerContent string, candidate LedgerRow, sample int) (LedgerRow, error) {
	if sample < MinRecalibrationSample {
		return LedgerRow{}, fmt.Errorf("recalibration commit rejected: sample %d < floor %d", sample, MinRecalibrationSample)
	}
	var prior []LedgerRow
	if strings.TrimSpace(ledgerContent) != "" {
		prior = ParseLedger(ledgerContent)
		if err := VerifyLedgerChain(prior); err != nil {
			return LedgerRow{}, fmt.Errorf("recalibration commit rejected: %w", err)
		}
	}
	if candidate.Sample == 0 {
		candidate.Sample = sample
	}
	return ChainLedgerRow(candidate, prior), nil
}
