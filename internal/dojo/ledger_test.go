package dojo

import (
	"strings"
	"testing"
)

func TestDojoLedger_HashChainVerification(t *testing.T) {
	mkRow := func(date, commit, genAt string, errVal float64, grade string) LedgerRow {
		return LedgerRow{
			Schema:       LedgerSchema,
			Date:         date,
			Commit:       commit,
			GeneratedAt:  genAt,
			Verdict:      "OK",
			LeverCount:   1,
			EpisodeCount: 2,
			Measured:     2,
			Calibrated:   2,
			MeanCalibErr: errVal,
			Grade:        grade,
		}
	}

	r0, l0, err := AppendLedgerRow(nil, mkRow("2026-12-01", "c0", "2026-12-01T00:00:00Z", 0.05, "A"))
	if err != nil {
		t.Fatalf("append r0: %v", err)
	}
	if r0.PrevHash != GenesisHashSentinel || r0.Hash == "" {
		t.Fatalf("unexpected genesis row: %+v", r0)
	}

	r1, l1, err := AppendLedgerRow([]LedgerRow{r0}, mkRow("2026-12-02", "c1", "2026-12-02T00:00:00Z", 0.04, "A"))
	if err != nil {
		t.Fatalf("append r1: %v", err)
	}
	if r1.PrevHash != r0.Hash {
		t.Fatalf("r1.PrevHash = %q, want %q", r1.PrevHash, r0.Hash)
	}

	r2, l2, err := AppendLedgerRow([]LedgerRow{r0, r1}, mkRow("2026-12-03", "c2", "2026-12-03T00:00:00Z", 0.03, "A"))
	if err != nil {
		t.Fatalf("append r2: %v", err)
	}

	validLedger := l0 + "\n" + l1 + "\n" + l2 + "\n"
	rep, err := VerifyLedger(validLedger)
	if err != nil {
		t.Fatalf("VerifyLedger(valid) failed: %v", err)
	}
	if !rep.Valid || rep.RowCount != 3 || rep.ChainedRows != 3 || rep.LegacyRows != 0 {
		t.Fatalf("unexpected verify report: %+v", rep)
	}
	wantRoot := LedgerMerkleRoot([]LedgerRow{r0, r1, r2})
	if rep.MerkleRoot == "" || rep.MerkleRoot != wantRoot {
		t.Fatalf("merkle root = %q, want %q", rep.MerkleRoot, wantRoot)
	}
	if got2 := LedgerMerkleRoot([]LedgerRow{r0, r1, r2}); got2 != wantRoot {
		t.Fatalf("non-deterministic merkle root: %q != %q", got2, wantRoot)
	}

	tamperedErr := strings.Replace(l1, "0.04", "0.99", 1)
	if _, err := VerifyLedger(l0 + "\n" + tamperedErr + "\n" + l2 + "\n"); err == nil {
		t.Fatal("expected modified mean_calib_err to fail closed")
	}

	droppedMiddle := l0 + "\n" + l2 + "\n"
	if _, err := VerifyLedger(droppedMiddle); err == nil {
		t.Fatal("expected dropped middle row to fail closed")
	}
	if LedgerMerkleRoot([]LedgerRow{r0, r2}) == wantRoot {
		t.Fatal("expected dropped entry to change merkle root")
	}

	reordered := l0 + "\n" + l2 + "\n" + l1 + "\n"
	if _, err := VerifyLedger(reordered); err == nil {
		t.Fatal("expected reordered entries to fail closed")
	}
	if LedgerMerkleRoot([]LedgerRow{r0, r2, r1}) == wantRoot {
		t.Fatal("expected reordered entries to change merkle root")
	}

	if _, err := VerifyLedger(validLedger + "{not-json}\n"); err == nil {
		t.Fatal("expected malformed json line to fail closed")
	}

	legacyRow := mkRow("2026-11-30", "legacy", "2026-11-30T00:00:00Z", 0.20, "C")
	legacyLine, err := AppendLedgerLine(legacyRow)
	if err != nil {
		t.Fatalf("append legacy: %v", err)
	}
	chainedAfterLegacy, chainedLine, err := AppendLedgerRow([]LedgerRow{legacyRow}, mkRow("2026-12-01", "c3", "2026-12-01T00:00:00Z", 0.10, "B"))
	if err != nil {
		t.Fatalf("append after legacy: %v", err)
	}
	if chainedAfterLegacy.PrevHash != RowHash(legacyRow) {
		t.Fatalf("chainedAfterLegacy.PrevHash = %q, want %q", chainedAfterLegacy.PrevHash, RowHash(legacyRow))
	}
	legacyRep, err := VerifyLedger(legacyLine + "\n" + chainedLine + "\n")
	if err != nil {
		t.Fatalf("VerifyLedger(legacy+chained) failed: %v", err)
	}
	if legacyRep.LegacyRows != 1 || legacyRep.ChainedRows != 1 {
		t.Fatalf("unexpected legacy/chained counts: %+v", legacyRep)
	}

	if _, err := VerifyLedger(chainedLine + "\n" + legacyLine + "\n"); err == nil {
		t.Fatal("expected unhashed row after chained row to fail closed")
	}

	badGenesis := r0
	badGenesis.PrevHash = "sha256:forged"
	badGenesis.Hash = RowHash(badGenesis)
	if err := VerifyLedgerChain([]LedgerRow{badGenesis}); err == nil {
		t.Fatal("expected non-genesis prev_hash on row 0 to fail closed")
	}
}
