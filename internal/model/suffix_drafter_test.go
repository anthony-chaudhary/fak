package model

import (
	"context"
	"fmt"
	"testing"
)

func TestOnlineSuffixDrafterImprovesAcceptanceAcrossAgenticTurns(t *testing.T) {
	cfg := DefaultOnlineSuffixConfig()
	cfg.MinMatchDepth = 2
	cfg.DepthScaleAlpha = 2.0
	cfg.MaxDraft = 12
	drafter := NewOnlineSuffixDrafter(cfg)

	scope := SuffixScope{TenantID: "tenant-alpha", SessionID: "sess-001"}
	turn1 := []int{101, 102, 103, 104, 201, 202, 203, 204, 205, 206, 207, 208}
	querySuffix := []int{101, 102, 103, 104}
	expectedCont := []int{201, 202, 203, 204, 205, 206, 207, 208}

	before := drafter.ProposeScoped(scope, querySuffix, 8)
	if len(before.Tokens) != 0 || before.ExpectedScore != 0 {
		t.Fatalf("turn 1 cold proposal = %+v, want empty", before)
	}

	drafter.Ingest(scope, turn1)

	after := drafter.ProposeScoped(scope, querySuffix, 8)
	if after.MatchDepth != len(querySuffix) {
		t.Fatalf("match depth = %d, want %d", after.MatchDepth, len(querySuffix))
	}
	if len(after.Tokens) != len(expectedCont) {
		t.Fatalf("proposed len = %d, want %d (%v)", len(after.Tokens), len(expectedCont), after.Tokens)
	}
	accepted := 0
	for i := range expectedCont {
		if after.Tokens[i] != expectedCont[i] {
			break
		}
		accepted++
	}
	if accepted != len(expectedCont) {
		t.Fatalf("accepted = %d, want %d", accepted, len(expectedCont))
	}
	if after.ExpectedScore <= 0 {
		t.Fatalf("expected score = %f, want > 0", after.ExpectedScore)
	}

	ctx := WithSuffixScope(context.Background(), scope)
	prop, err := drafter.Propose(ctx, querySuffix, 8)
	if err != nil {
		t.Fatalf("Propose error: %v", err)
	}
	if len(prop.Tokens) != len(expectedCont) {
		t.Fatalf("ProposalGenerator tokens len = %d, want %d", len(prop.Tokens), len(expectedCont))
	}
	if drafter.Name() != "suffix" {
		t.Fatalf("Name() = %q, want suffix", drafter.Name())
	}

	drafter.Ingest(scope, []int{101, 102, 103, 104, 201, 202, 203, 204, 205, 206})
	drafter.Ingest(scope, []int{101, 102, 103, 104, 999, 998, 997})
	weighted := drafter.ProposeScoped(scope, querySuffix, 6)
	if len(weighted.Tokens) == 0 || weighted.Tokens[0] != 201 {
		t.Fatalf("frequency-weighted proposal = %v, want leading token 201", weighted.Tokens)
	}
	if weighted.ExpectedScore >= after.ExpectedScore {
		t.Fatalf("branching expected score %f should be lower than deterministic score %f", weighted.ExpectedScore, after.ExpectedScore)
	}
}

func TestOnlineSuffixDrafterStrictTenantAndSessionIsolation(t *testing.T) {
	drafter := NewOnlineSuffixDrafter(DefaultOnlineSuffixConfig())

	scopeA1 := SuffixScope{TenantID: "tenant-a", SessionID: "sess-1"}
	scopeA2 := SuffixScope{TenantID: "tenant-a", SessionID: "sess-2"}
	scopeB1 := SuffixScope{TenantID: "tenant-b", SessionID: "sess-1"}
	emptyScope := SuffixScope{}

	secretSpan := []int{501, 502, 503, 504, 9001, 9002, 9003, 9004}
	prefix := []int{501, 502, 503, 504}
	drafter.Ingest(scopeA1, secretSpan)

	own := drafter.ProposeScoped(scopeA1, prefix, 4)
	if len(own.Tokens) != 4 || own.Tokens[0] != 9001 {
		t.Fatalf("owner scope proposal = %+v, want [9001 9002 9003 9004]", own)
	}

	for name, other := range map[string]SuffixScope{
		"same tenant different session": scopeA2,
		"different tenant same session": scopeB1,
		"empty default scope":           emptyScope,
	} {
		leaked := drafter.ProposeScoped(other, prefix, 4)
		if len(leaked.Tokens) != 0 || leaked.ExpectedScore != 0 {
			t.Fatalf("%s leaked tokens: %+v", name, leaked)
		}
		prop, err := drafter.Propose(WithSuffixScope(context.Background(), other), prefix, 4)
		if err != nil {
			t.Fatalf("%s Propose error: %v", name, err)
		}
		if len(prop.Tokens) != 0 {
			t.Fatalf("%s ProposalGenerator leaked tokens: %v", name, prop.Tokens)
		}
	}
}

func TestOnlineSuffixDrafterBoundedMemoryLRU(t *testing.T) {
	const maxBytes int64 = 4096
	cfg := DefaultOnlineSuffixConfig()
	cfg.MaxBytes = maxBytes
	drafter := NewOnlineSuffixDrafter(cfg)

	const spanLen = 16
	perSpanBytes := suffixSpanBytes(spanLen)
	totalSpans := int((10 * maxBytes) / perSpanBytes)
	if totalSpans < 80 {
		totalSpans = 80
	}

	for i := 0; i < totalSpans; i++ {
		scope := SuffixScope{
			TenantID:  fmt.Sprintf("tenant-%d", i%4),
			SessionID: fmt.Sprintf("sess-%d", i),
		}
		base := (i + 1) * 100
		span := make([]int, spanLen)
		for j := 0; j < spanLen; j++ {
			span[j] = base + j
		}
		drafter.Ingest(scope, span)
		if used := drafter.BytesUsed(); used > maxBytes {
			t.Fatalf("step %d: BytesUsed() = %d exceeds MaxBytes %d", i, used, maxBytes)
		}
		if used := drafter.BytesUsed(); used < 0 {
			t.Fatalf("step %d: BytesUsed() = %d is negative", i, used)
		}
	}

	if drafter.Evictions() == 0 {
		t.Fatal("expected LRU evictions after streaming 10x MaxBytes")
	}

	oldestScope := SuffixScope{TenantID: "tenant-0", SessionID: "sess-0"}
	oldestRes := drafter.ProposeScoped(oldestScope, []int{100, 101, 102}, 4)
	if len(oldestRes.Tokens) != 0 {
		t.Fatalf("oldest scope was not evicted: %+v", oldestRes)
	}

	lastIdx := totalSpans - 1
	newestScope := SuffixScope{
		TenantID:  fmt.Sprintf("tenant-%d", lastIdx%4),
		SessionID: fmt.Sprintf("sess-%d", lastIdx),
	}
	newestBase := (lastIdx + 1) * 100
	newestRes := drafter.ProposeScoped(newestScope, []int{newestBase, newestBase + 1, newestBase + 2}, 4)
	if len(newestRes.Tokens) == 0 || newestRes.Tokens[0] != newestBase+3 {
		t.Fatalf("newest scope missing after LRU eviction: %+v", newestRes)
	}
}
