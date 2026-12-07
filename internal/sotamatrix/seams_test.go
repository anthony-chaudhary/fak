package sotamatrix

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestGeneralizedSeamsWellFormed(t *testing.T) {
	seams := Seams()
	if len(generalizedSeams) == 0 {
		t.Fatal("generalized seams registry is empty")
	}
	if len(seams) != len(generalizedSeams) {
		t.Fatalf("len(Seams()) = %d, want every registered seam (%d)", len(seams), len(generalizedSeams))
	}

	root := filepath.Join("..", "..")
	seenID := make(map[string]bool, len(seams))
	seenSlug := make(map[string]bool, len(seams))
	validRungs := map[string]bool{
		"R3_MULTI_MODEL_PROVEN": true,
		"R4_DEFAULT_GENERAL":    true,
	}

	for i, s := range seams {
		if s.ID == "" || seenID[s.ID] {
			t.Fatalf("invalid or duplicate ID %q", s.ID)
		}
		seenID[s.ID] = true
		if i > 0 && seams[i-1].ID >= s.ID {
			t.Errorf("Seams() not sorted by ID: %q before %q", seams[i-1].ID, s.ID)
		}
		if s.Slug == "" || seenSlug[s.Slug] || s.Slug != strings.ToLower(s.Slug) || strings.ContainsAny(s.Slug, " _") {
			t.Fatalf("invalid or duplicate Slug %q on %s", s.Slug, s.ID)
		}
		seenSlug[s.Slug] = true
		if strings.TrimSpace(s.Title) == "" || strings.TrimSpace(s.Category) == "" || strings.TrimSpace(s.WhenToReuse) == "" {
			t.Errorf("%s missing Title, Category, or WhenToReuse", s.ID)
		}
		if !validRungs[s.Rung] {
			t.Errorf("%s invalid Rung %q", s.ID, s.Rung)
		}
		if len(s.Symbols) == 0 || len(s.Anchors) == 0 || len(s.FileGlobs) == 0 {
			t.Errorf("%s must declare Symbols, Anchors, and FileGlobs", s.ID)
		}
		for _, a := range s.Anchors {
			if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(a))); err != nil {
				t.Errorf("%s anchor %q missing on disk: %v", s.ID, a, err)
			}
		}
		for _, op := range s.OpSlugs {
			if _, ok := BySlug(op); !ok {
				t.Errorf("%s references unknown OpSlug %q", s.ID, op)
			}
		}
	}
}

func TestMatchSeams(t *testing.T) {
	if got, ok := SeamByKey("g-inf-01"); !ok || got.Slug != "cascade-attention" {
		t.Fatalf("SeamByKey(g-inf-01) = (%+v, %v), want cascade-attention", got, ok)
	}
	if got, ok := SeamByKey("cuda-ptx-hot-reload"); !ok || got.ID != "G-INF-17" {
		t.Fatalf("SeamByKey(cuda-ptx-hot-reload) = (%+v, %v), want G-INF-17", got, ok)
	}

	byPath := SeamsForPath(`internal\compute\cascade_attention.go`)
	if len(byPath) == 0 || byPath[0].ID != "G-INF-01" {
		t.Fatalf("SeamsForPath(cascade_attention.go) = %+v, want G-INF-01", byPath)
	}

	for _, tc := range []struct {
		query  string
		wantID string
	}{
		{query: "moe expert cache", wantID: "G-INF-02"},
		{query: "speculative decode", wantID: "G-INF-07"},
		{query: "cuda ptx hot reload", wantID: "G-INF-17"},
	} {
		got := MatchSeams(tc.query)
		if len(got) == 0 {
			t.Fatalf("MatchSeams(%q) returned 0 matches", tc.query)
		}
		found := false
		for _, s := range got {
			if s.ID == tc.wantID {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("MatchSeams(%q) did not contain %s: got %+v", tc.query, tc.wantID, got)
		}
	}
}

func TestSeamsCopyIsolation(t *testing.T) {
	seams := Seams()
	seams[0].Symbols[0] = "MUTATED"
	seams[0].Anchors[0] = "MUTATED"
	fresh, ok := SeamByKey(seams[0].ID)
	if !ok {
		t.Fatalf("SeamByKey(%s) failed", seams[0].ID)
	}
	if fresh.Symbols[0] == "MUTATED" || fresh.Anchors[0] == "MUTATED" {
		t.Fatal("mutating returned Seams slice modified package state")
	}
}
