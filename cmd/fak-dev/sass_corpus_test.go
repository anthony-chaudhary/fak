package main

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestSassCorpusCLICommands(t *testing.T) {
	t.Run("summary json", func(t *testing.T) {
		var out, errOut strings.Builder
		code := run(&out, &errOut, []string{"sass-corpus", "summary", "--json"})
		if code != 0 {
			t.Fatalf("code=%d stderr=%s", code, errOut.String())
		}
		var payload struct {
			Source  string `json:"source"`
			Summary struct {
				TotalRecords    int     `json:"total_records"`
				ExpansionFactor float64 `json:"expansion_factor"`
			} `json:"summary"`
		}
		if err := json.Unmarshal([]byte(out.String()), &payload); err != nil {
			t.Fatalf("json parse: %v\n%s", err, out.String())
		}
		if payload.Summary.TotalRecords < 570 || payload.Summary.ExpansionFactor < 10.0 {
			t.Fatalf("unexpected summary: %+v", payload.Summary)
		}
	})

	t.Run("query lowering I2F.U64", func(t *testing.T) {
		var out, errOut strings.Builder
		code := run(&out, &errOut, []string{"sass-corpus", "query", "--axis", "lowering", "--json", "I2F.U64"})
		if code != 0 {
			t.Fatalf("code=%d stderr=%s", code, errOut.String())
		}
		if !strings.Contains(out.String(), "lower:i2f_u64_vs_bitcast") {
			t.Fatalf("missing expected lowering hit in %s", out.String())
		}
	})

	t.Run("show exact record", func(t *testing.T) {
		var out, errOut strings.Builder
		code := run(&out, &errOut, []string{"sass-corpus", "show", "--json", "microarch:sm:sm_120f"})
		if code != 0 {
			t.Fatalf("code=%d stderr=%s", code, errOut.String())
		}
		if !strings.Contains(out.String(), "OMMA.SF") {
			t.Fatalf("missing OMMA.SF in %s", out.String())
		}
	})

	t.Run("check fails on missing explicit root", func(t *testing.T) {
		var out, errOut strings.Builder
		code := run(&out, &errOut, []string{"sass-corpus", "check", "--root", t.TempDir()})
		if code == 0 {
			t.Fatal("expected nonzero exit for missing root")
		}
	})

	t.Run("check embedded ok", func(t *testing.T) {
		var out, errOut strings.Builder
		code := run(&out, &errOut, []string{"sass-corpus", "check", "--json"})
		if code != 0 {
			t.Fatalf("code=%d stderr=%s", code, errOut.String())
		}
		if !strings.Contains(out.String(), `"ok": true`) {
			t.Fatalf("expected ok:true in %s", out.String())
		}
	})
}
