package sasscorpus

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSassCorpusEmbeddedValidAndTenX(t *testing.T) {
	c, err := LoadEmbedded()
	if err != nil {
		t.Fatalf("LoadEmbedded: %v", err)
	}
	if issues := c.Validate(); len(issues) != 0 {
		t.Fatalf("Validate reported %d issues: %+v", len(issues), issues[0])
	}
	sum := c.Summary()
	if sum.BaselineRecords != 57 {
		t.Fatalf("BaselineRecords = %d, want 57", sum.BaselineRecords)
	}
	if sum.TotalRecords < 570 {
		t.Fatalf("TotalRecords = %d, want >= 570 (10x baseline)", sum.TotalRecords)
	}
	if sum.ExpansionFactor < 10.0 {
		t.Fatalf("ExpansionFactor = %.2f, want >= 10.0", sum.ExpansionFactor)
	}
	for _, axis := range []string{"kernels", "climb_pairs", "lowering", "microarch", "cross_vendor"} {
		if sum.AxisCounts[axis] == 0 {
			t.Errorf("axis %q has 0 records", axis)
		}
	}
}

func TestSassCorpusQueryAndShow(t *testing.T) {
	c, err := LoadEmbedded()
	if err != nil {
		t.Fatalf("LoadEmbedded: %v", err)
	}

	t.Run("query I2F.U64", func(t *testing.T) {
		res := c.Query(QueryOptions{Term: "I2F.U64", Limit: 25})
		if res.TotalHits < 3 {
			t.Fatalf("TotalHits(I2F.U64) = %d, want >= 3", res.TotalHits)
		}
	})

	t.Run("query OMMA.SF", func(t *testing.T) {
		res := c.Query(QueryOptions{Term: "OMMA.SF", Limit: 25})
		if res.TotalHits < 3 {
			t.Fatalf("TotalHits(OMMA.SF) = %d, want >= 3", res.TotalHits)
		}
	})

	t.Run("query backend metal", func(t *testing.T) {
		res := c.Query(QueryOptions{Backend: "metal", Axis: "kernels", Limit: 200})
		if res.TotalHits < 20 {
			t.Fatalf("TotalHits(metal kernels) = %d, want >= 20", res.TotalHits)
		}
	})

	t.Run("show direct ids across all axes", func(t *testing.T) {
		for _, wantID := range []string{
			"climb:iq_gemv_i2f_u64_sum",
			"lower:i2f_u64_vs_bitcast",
			"microarch:sm:sm_120",
			"microarch:ctrl:ctrl_delay",
			"microarch:eiattr:eiattr_cuda_api_version",
			"xvendor:rosetta:fp64_scalar_vec",
		} {
			if _, _, ok := c.Show(wantID); !ok {
				t.Errorf("Show(%q) not found", wantID)
			}
		}
	})

	t.Run("summary includes cross-axis pending captures", func(t *testing.T) {
		sum := c.Summary()
		kernelPending := 0
		for _, k := range c.Kernels {
			if k.CaptureTicket != "" {
				kernelPending++
			}
		}
		if sum.HWPendingCaptures <= kernelPending {
			t.Fatalf("HWPendingCaptures = %d, want > kernelPending %d (should include microarch + cross_vendor)", sum.HWPendingCaptures, kernelPending)
		}
		if len(sum.CaptureTickets) != 3 {
			t.Fatalf("CaptureTickets len = %d, want 3", len(sum.CaptureTickets))
		}
	})
}

func TestSassCorpusValidateRejectsCorruption(t *testing.T) {
	c, err := LoadEmbedded()
	if err != nil {
		t.Fatalf("LoadEmbedded: %v", err)
	}

	t.Run("bad hash rejected", func(t *testing.T) {
		clone := *c
		clone.RawFiles = map[string][]byte{}
		for k, v := range c.RawFiles {
			clone.RawFiles[k] = append([]byte(nil), v...)
		}
		clone.RawFiles["fak_climb_pairs.jsonl"] = append(clone.RawFiles["fak_climb_pairs.jsonl"], ' ')
		if issues := clone.Validate(); len(issues) == 0 {
			t.Fatal("expected Validate to catch byte/sha256 mismatch")
		}
	})

	t.Run("missing directory error", func(t *testing.T) {
		if _, err := LoadFromRoot(t.TempDir()); err == nil {
			t.Fatal("expected error for missing docs/data/sass")
		}
	})

	t.Run("roundtrip temp docs tree", func(t *testing.T) {
		tmp := t.TempDir()
		sassDir := filepath.Join(tmp, "docs", "data", "sass")
		if err := os.MkdirAll(sassDir, 0o755); err != nil {
			t.Fatal(err)
		}
		for name, raw := range c.RawFiles {
			if err := os.WriteFile(filepath.Join(sassDir, name), raw, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		loaded, err := LoadFromRoot(tmp)
		if err != nil {
			t.Fatalf("LoadFromRoot: %v", err)
		}
		if issues := loaded.Validate(); len(issues) != 0 {
			t.Fatalf("Validate after LoadFromRoot: %+v", issues)
		}
	})
}
