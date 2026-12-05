package model

import "testing"

func TestV41GroupedPrefillCarriesNoUnreadTriples(t *testing.T) {
	t.Cleanup(func() { v41ForceTokenMajor = false })

	ids := []int{1, 1, 1, 1, 1, 1, 1, 1}

	grouped, _ := v41TierOnlyBudgetModel(t, 0)
	enableV41RetentionWitness()
	v41ForceTokenMajor = false
	if _, err := grouped.forwardV41(ids, nil); err != nil {
		t.Fatalf("grouped %d-token prefill: %v", len(ids), err)
	}
	groupedRetentions := v41Retentions()
	if groupedRetentions != 0 {
		t.Fatalf("expert-major grouped prefill retained %d expert triples; "+
			"the grouped path materializes each expert once and never re-reads it, "+
			"so every retained copy is dead work on the first-token path (fak#13697)",
			groupedRetentions)
	}

	tokenMajor, _ := v41TierOnlyBudgetModel(t, 0)
	enableV41RetentionWitness()
	v41ForceTokenMajor = true
	if _, err := tokenMajor.forwardV41(ids, nil); err != nil {
		t.Fatalf("token-major %d-token prefill: %v", len(ids), err)
	}
	tokenMajorRetentions := v41Retentions()
	v41ForceTokenMajor = false
	if tokenMajorRetentions == 0 {
		t.Fatal("token-major prefill retained no expert triples; the retention witness " +
			"is vacuous (the cache is disabled, so the grouped zero proves nothing)")
	}

	t.Logf("expert triple retentions over an %d-token prefill: grouped=%d token-major=%d",
		len(ids), groupedRetentions, tokenMajorRetentions)
}

func TestV41GroupedPrefillOutputUnchangedByCarryFix(t *testing.T) {
	t.Cleanup(func() { v41ForceTokenMajor = false })
	ids := []int{1, 1, 1, 1, 1, 1, 1, 1}

	grouped, _ := v41TierOnlyBudgetModel(t, 0)
	v41ForceTokenMajor = false
	gAct, gErr := grouped.forwardV41(ids, nil)
	if gErr != nil {
		t.Fatalf("grouped prefill: %v", gErr)
	}

	tokenMajor, _ := v41TierOnlyBudgetModel(t, 0)
	v41ForceTokenMajor = true
	tmAct, tmErr := tokenMajor.forwardV41(ids, nil)
	v41ForceTokenMajor = false
	if tmErr != nil {
		t.Fatalf("token-major prefill: %v", tmErr)
	}

	if len(gAct.Logits) != len(tmAct.Logits) {
		t.Fatalf("grouped emitted %d logit rows, token-major %d", len(gAct.Logits), len(tmAct.Logits))
	}
	for pos := range tmAct.Logits {
		for i := range tmAct.Logits[pos] {
			if gAct.Logits[pos][i] != tmAct.Logits[pos][i] {
				t.Fatalf("position %d component %d: grouped %g, token-major %g "+
					"(dropping the unread grouped retention must not change arithmetic)",
					pos, i, gAct.Logits[pos][i], tmAct.Logits[pos][i])
			}
		}
	}
}
