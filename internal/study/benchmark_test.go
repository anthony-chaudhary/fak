package study

import (
	"fmt"
	"testing"
)

func BenchmarkCanonical(b *testing.B) {
	rec := Record{
		Schema:   Schema,
		Title:    "borrow bounded lexical search",
		Observed: "2026-08-26",
		Sources: []Source{
			{URL: "https://example.test/repo", Revision: "abc123"},
			{URL: "https://example.test/paper", Revision: "def456", License: "MIT"},
			{URL: "https://example.test/bench", Revision: "ghi789"},
		},
		Observations: []string{
			"source pins candidate decisions",
			"evidence paths are repo-relative",
		},
		Candidates: []Candidate{
			{Effect: "reuse prior studies", Status: "ABSENT", Disposition: "DEFAULT", Evidence: []string{"internal/study/store.go"}},
			{Effect: "cache canonical digests", Status: "PARTIAL", Disposition: "OPTIONAL-MODULE", Evidence: []string{"docs/sota/README.md"}},
			{Effect: "ship fleet receipts", Status: "PRESENT", Disposition: "RECIPE", Evidence: []string{"fak/BENCHMARK-AUTHORITY.md"}},
		},
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := canonical(rec); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSearch(b *testing.B) {
	store := b.TempDir()
	const seeded = 64
	for i := 0; i < seeded; i++ {
		rec := Record{
			Schema:   Schema,
			Title:    fmt.Sprintf("receiptstore seed record %02d", i),
			Observed: "2026-08-26",
			Sources:  []Source{{URL: "https://example.test/repo", Revision: "abc123"}},
			Candidates: []Candidate{{
				Effect:      "reuse prior studies",
				Status:      "ABSENT",
				Disposition: "DEFAULT",
				Evidence:    []string{"internal/study/store.go"},
			}},
		}
		if _, err := Add(store, rec); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		m, err := Search(store, "receiptstore", 100)
		if err != nil {
			b.Fatal(err)
		}
		if len(m) != seeded {
			b.Fatalf("expected %d matches, got %d", seeded, len(m))
		}
	}
}
