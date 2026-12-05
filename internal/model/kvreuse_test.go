package model

import "testing"

func TestKVPrefixReuseMatchesRecompute(t *testing.T) {
	m, doc := loadFixture(t)
	if len(doc.Prompts) < 2 {
		t.Skip("need >=2 prompts")
	}
	prefix := doc.Prompts[0].Ids
	suffix := doc.Prompts[1].Ids

	base := m.NewSession()
	base.Prefill(prefix)

	reuse := m.SessionFromPrefix(base.Cache)
	lReuse := reuse.Prefill(suffix)

	full := m.NewSession()
	lFull := full.Prefill(append(append([]int{}, prefix...), suffix...))

	d, _ := maxAbsDiff(lReuse, lFull)
	t.Logf("KV-prefix reuse vs full recompute: last-logit max|Δ|=%.3e (prefix prefill SKIPPED: %d positions)",
		d, len(prefix))
	if argmax(lReuse) != argmax(lFull) {
		t.Errorf("reuse argmax %d != recompute %d", argmax(lReuse), argmax(lFull))
	}
	if d != 0 {
		t.Errorf("KV-prefix reuse not bit-identical to recompute (max|Δ|=%.3e)", d)
	}
	if reuse.Cache.Len() != len(prefix)+len(suffix) {
		t.Errorf("reuse cache len %d != %d", reuse.Cache.Len(), len(prefix)+len(suffix))
	}

	gReuse := greedyContinue(reuse, lReuse, 8)
	gFull := greedyContinue(full, lFull, 8)
	t.Logf("reuse greedy=%v", gReuse)
	t.Logf("full  greedy=%v", gFull)
	if !eq(gReuse, gFull) {
		t.Errorf("reuse continuation != recompute\n  reuse=%v\n  full =%v", gReuse, gFull)
	}
}
