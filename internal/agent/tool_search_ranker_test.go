package agent

import (
	"encoding/json"
	"testing"
)

func sampleToolSearchCandidates() []ToolSearchCandidate {
	return []ToolSearchCandidate{
		{
			Def: ToolDef{
				Type: "function",
				Function: ToolDefFunction{
					Name:        "git_status",
					Description: "Show the working tree status for modified and untracked files.",
					Parameters:  rawSchema(`{"type":"object","properties":{"short":{"type":"boolean","description":"Give output in short format"},"branch":{"type":"boolean","description":"Show branch info"}},"required":[]}`),
				},
			},
			Category: "git",
			Tags:     []string{"vcs", "repository", "diff"},
			Active:   true,
		},
		{
			Def: ToolDef{
				Type: "function",
				Function: ToolDefFunction{
					Name:        "git_status_porcelain",
					Description: "Machine-readable git working tree status output.",
					Parameters:  rawSchema(`{"type":"object","properties":{"z":{"type":"boolean","description":"Terminate entries with NUL"}}}`),
				},
			},
			Category: "git",
			Tags:     []string{"vcs", "porcelain"},
			Active:   false,
		},
		{
			Def: ToolDef{
				Type: "function",
				Function: ToolDefFunction{
					Name:        "archive_bundle",
					Description: "Create a compressed bundle.\nSupports tar and zip archives with checksum verification.",
					Parameters:  rawSchema(`{"type":"object","properties":{"destination_path":{"type":"string","description":"Output archive path on disk with full directory structure"},"compression_level":{"type":"integer","description":"Compression level from 1 to 9"},"include_witness":{"type":"boolean","description":"Embed cryptographic witness manifest"}},"required":["destination_path"]}`),
				},
			},
			Category: "storage",
			Tags:     []string{"archive", "tar", "zip"},
			Active:   false,
		},
		{
			Def: ToolDef{
				Type: "function",
				Function: ToolDefFunction{
					Name:        "fak_read",
					Description: "Read files through the fak kernel cache.",
					Parameters:  rawSchema(`{"type":"object","properties":{"file_path":{"type":"string","description":"Target file path"}}}`),
				},
			},
			Category: "kernel",
			Tags:     []string{"cache", "file"},
			Active:   true,
		},
	}
}

func TestToolSearchRankerHybridRRF(t *testing.T) {
	candidates := sampleToolSearchCandidates()

	t.Run("exact_and_prefix_outrank_bm25", func(t *testing.T) {
		resp := RankToolCandidates(candidates, ToolSearchRequest{
			Query:       "git_status",
			DetailLevel: "name",
		})
		if len(resp.Tools) < 2 {
			t.Fatalf("expected at least 2 results, got %d", len(resp.Tools))
		}
		if resp.Tools[0].Name != "git_status" {
			t.Fatalf("expected exact match git_status first, got %q", resp.Tools[0].Name)
		}
		if resp.Tools[1].Name != "git_status_porcelain" {
			t.Fatalf("expected prefix match git_status_porcelain second, got %q", resp.Tools[1].Name)
		}
	})

	t.Run("bm25_matches_param_name_and_tags", func(t *testing.T) {
		resp := RankToolCandidates(candidates, ToolSearchRequest{
			Query:       "compression_level",
			DetailLevel: "name",
		})
		if len(resp.Tools) == 0 || resp.Tools[0].Name != "archive_bundle" {
			t.Fatalf("expected archive_bundle via parameter name BM25, got %+v", resp.Tools)
		}

		tagResp := RankToolCandidates(candidates, ToolSearchRequest{
			Query:       "porcelain",
			DetailLevel: "name",
		})
		if len(tagResp.Tools) == 0 || tagResp.Tools[0].Name != "git_status_porcelain" {
			t.Fatalf("expected git_status_porcelain via tag BM25, got %+v", tagResp.Tools)
		}
	})

	t.Run("deterministic_tie_break_and_limit_bounds", func(t *testing.T) {
		r1 := RankToolCandidates(candidates, ToolSearchRequest{DetailLevel: "name", Limit: 2})
		r2 := RankToolCandidates(candidates, ToolSearchRequest{DetailLevel: "name", Limit: 2})
		if len(r1.Tools) != 2 || r1.Total != 4 {
			t.Fatalf("unexpected limit/total: returned=%d total=%d", len(r1.Tools), r1.Total)
		}
		if r1.Tools[0].Name != r2.Tools[0].Name || r1.Tools[1].Name != r2.Tools[1].Name {
			t.Fatalf("non-deterministic tie-break: %+v vs %+v", r1.Tools, r2.Tools)
		}
		if r1.Tools[0].Name >= r1.Tools[1].Name {
			t.Fatalf("expected alphabetical tie-break, got %q then %q", r1.Tools[0].Name, r1.Tools[1].Name)
		}
	})
}

func TestToolSearchRankerDisclosureLevelsAndSavings(t *testing.T) {
	candidates := sampleToolSearchCandidates()

	t.Run("categories_rollup", func(t *testing.T) {
		resp := RankToolCandidates(candidates, ToolSearchRequest{
			DetailLevel: "categories",
		})
		if resp.DetailLevel != "categories" || len(resp.Tools) != 0 {
			t.Fatalf("unexpected categories response: %+v", resp)
		}
		if len(resp.Categories) != 3 {
			t.Fatalf("expected 3 categories, got %d (%+v)", len(resp.Categories), resp.Categories)
		}
		byName := make(map[string]ToolCategorySummary)
		for _, c := range resp.Categories {
			byName[c.Category] = c
		}
		gitCat, ok := byName["git"]
		if !ok || gitCat.Count != 2 || gitCat.ActiveCount != 1 || len(gitCat.SampleTools) != 2 {
			t.Fatalf("unexpected git category summary: %+v", gitCat)
		}
	})

	t.Run("name_stub_full_shapes_and_byte_savings", func(t *testing.T) {
		nameResp := RankToolCandidates(candidates, ToolSearchRequest{Query: "archive_bundle", DetailLevel: "name"})
		stubResp := RankToolCandidates(candidates, ToolSearchRequest{Query: "archive_bundle", DetailLevel: "stub"})
		fullResp := RankToolCandidates(candidates, ToolSearchRequest{Query: "archive_bundle", DetailLevel: "full"})

		if len(nameResp.Tools) != 1 || len(stubResp.Tools) != 1 || len(fullResp.Tools) != 1 {
			t.Fatalf("expected 1 tool in each level")
		}
		if nameResp.Tools[0].Description != "" || len(nameResp.Tools[0].Parameters) != 0 {
			t.Fatalf("name level leaked description or parameters: %+v", nameResp.Tools[0])
		}
		if stubResp.Tools[0].Description == "" || len(stubResp.Tools[0].Parameters) == 0 {
			t.Fatalf("stub level missing description or parameters: %+v", stubResp.Tools[0])
		}
		if len(fullResp.Tools[0].InputSchema) == 0 || len(fullResp.Tools[0].Parameters) == 0 {
			t.Fatalf("full level missing inputSchema or parameters: %+v", fullResp.Tools[0])
		}

		nameBytes, _ := json.Marshal(nameResp.Tools[0])
		stubBytes, _ := json.Marshal(stubResp.Tools[0])
		fullBytes, _ := json.Marshal(fullResp.Tools[0])
		if len(nameBytes) >= len(stubBytes) || len(stubBytes) >= len(fullBytes) {
			t.Fatalf("expected name < stub < full byte sizes, got name=%d stub=%d full=%d", len(nameBytes), len(stubBytes), len(fullBytes))
		}
	})
}
