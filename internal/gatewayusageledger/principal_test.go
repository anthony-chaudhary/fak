package gatewayusageledger

import (
	"path/filepath"
	"testing"
	"time"
)

func TestFoldByPrincipalSplitsDistinctPrincipals(t *testing.T) {
	path := filepath.Join(t.TempDir(), "usage.jsonl")
	now := time.Unix(1700000000, 0).UTC()

	r1 := NewRow("exit", "serve", "http", "sess-1", time.Second, nil, Counters{
		InputTokens:  100,
		OutputTokens: 25,
		Submits:      2,
	}, now)
	r1.Principal = "alice"

	r2 := NewRow("exit", "serve", "http", "sess-2", time.Second, nil, Counters{
		InputTokens:  300,
		OutputTokens: 75,
		Submits:      4,
	}, now.Add(time.Second))
	r2.Principal = "bob"

	r3 := NewRow("exit", "serve", "http", "sess-3", time.Second, nil, Counters{
		InputTokens:  50,
		OutputTokens: 10,
		Submits:      1,
	}, now.Add(2*time.Second))

	for _, r := range []Row{r1, r2, r3} {
		if err := Append(path, r); err != nil {
			t.Fatalf("append row: %v", err)
		}
	}

	got := ReadLedgerFile(path)
	if len(got) != 3 {
		t.Fatalf("read %d rows, want 3", len(got))
	}
	if got[0].Principal != "alice" || got[1].Principal != "bob" || got[2].Principal != "" {
		t.Fatalf("unexpected principals: %q %q %q", got[0].Principal, got[1].Principal, got[2].Principal)
	}

	byPrincipal := FoldByPrincipal(got)
	if len(byPrincipal) != 2 {
		t.Fatalf("got %d principals, want 2", len(byPrincipal))
	}
	if byPrincipal["alice"].InputTokens != 100 || byPrincipal["alice"].OutputTokens != 25 || byPrincipal["alice"].Submits != 2 {
		t.Fatalf("alice counters mismatch: %+v", byPrincipal["alice"])
	}
	if byPrincipal["bob"].InputTokens != 300 || byPrincipal["bob"].OutputTokens != 75 || byPrincipal["bob"].Submits != 4 {
		t.Fatalf("bob counters mismatch: %+v", byPrincipal["bob"])
	}
}
