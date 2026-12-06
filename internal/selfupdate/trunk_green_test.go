package selfupdate

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestTrunkGreenVerdictRecordAndNewestGreenAncestor(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("FAK_TRUNK_GREEN_LEDGER", filepath.Join(dir, "trunk-green.jsonl"))

	commitA := strings.Repeat("a", 40)
	commitB := strings.Repeat("b", 40)
	commitC := strings.Repeat("c", 40)
	now := time.Date(2026, 12, 6, 10, 0, 0, 0, time.UTC)

	if err := RecordTrunkVerdict(dir, commitA, TrunkVerdictGreen, "smoke", "", now); err != nil {
		t.Fatalf("RecordTrunkVerdict A: %v", err)
	}
	if err := RecordTrunkVerdict(dir, commitB, TrunkVerdictGreen, "smoke", "", now.Add(time.Minute)); err != nil {
		t.Fatalf("RecordTrunkVerdict B: %v", err)
	}
	if err := RecordTrunkVerdict(dir, commitC, TrunkVerdictRed, "build", "compile error", now.Add(2*time.Minute)); err != nil {
		t.Fatalf("RecordTrunkVerdict C: %v", err)
	}

	runner := func(_ context.Context, _, name string, args ...string) (string, bool) {
		if name == "git" && len(args) >= 4 && args[0] == "rev-list" {
			return commitC + "\n" + commitB + "\n" + commitA + "\n", true
		}
		return "", false
	}

	got, found, err := NewestGreenAncestor(context.Background(), runner, dir, commitC, 10)
	if err != nil || !found || got != commitB {
		t.Fatalf("NewestGreenAncestor = (%q, %v, %v), want (%q, true, nil)", got, found, err, commitB)
	}

	verdicts, err := LoadTrunkVerdicts(dir)
	if err != nil {
		t.Fatalf("LoadTrunkVerdicts: %v", err)
	}
	if verdicts[commitC].Verdict != TrunkVerdictRed || verdicts[commitB].Verdict != TrunkVerdictGreen {
		t.Fatalf("unexpected verdicts map: %+v", verdicts)
	}

	if err := os.WriteFile(filepath.Join(dir, "empty.jsonl"), []byte(""), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("FAK_TRUNK_GREEN_LEDGER", filepath.Join(dir, "empty.jsonl"))
	got2, found2, err2 := NewestGreenAncestor(context.Background(), runner, dir, commitC, 10)
	if err2 != nil || found2 || got2 != "" {
		t.Fatalf("expected no green ancestor on empty ledger, got (%q, %v, %v)", got2, found2, err2)
	}
}
