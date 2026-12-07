package epistemicscore

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/scorecard"
)

func writeFixtureFile(t *testing.T, root, rel, content string) {
	t.Helper()
	full := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", rel, err)
	}
	if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s: %v", rel, err)
	}
}

func cleanEpistemicFixture(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	writeFixtureFile(t, root, "VERSION", "0.60.0\n")
	writeFixtureFile(t, root, "go.mod", "module example.com/fak\n\ngo 1.26.0\n\nrequire (\n\tgolang.org/x/term v0.47.0\n\tgolang.org/x/sys v0.49.0\n\tgolang.org/x/image v0.47.0\n\tgolang.org/x/text v0.43.0\n)\n")
	writeFixtureFile(t, root, "AGENTS.md", "# AGENTS.md\nSee [POLICY](POLICY.md) and `docs/claims/alpha.md`.\n")
	writeFixtureFile(t, root, "CLAUDE.md", "# CLAUDE.md\nSee [AGENTS](AGENTS.md).\n")
	writeFixtureFile(t, root, "GEMINI.md", "# GEMINI.md\nSee [AGENTS](AGENTS.md).\n")
	writeFixtureFile(t, root, "AGENT.md", "# AGENT.md\nSee [AGENTS](AGENTS.md).\n")
	writeFixtureFile(t, root, ".github/copilot-instructions.md", "# Copilot\n")
	writeFixtureFile(t, root, "llms.txt", "# fak map\nVersion: **0.60.0**\nUses four `golang.org/x` dependencies.\nDefault posture is `default_open`; strict `fail_closed` is opt-in.\nSee [AGENTS](AGENTS.md).\n")
	writeFixtureFile(t, root, "README.md", "# fak\n`fak` v0.60.0.\n")
	writeFixtureFile(t, root, "POLICY.md", "# POLICY.md\nDefault posture: `default_open`. Use `fail_closed` for strict default-deny compliance.\n")
	writeFixtureFile(t, root, "CLAIMS.md", "# CLAIMS.md\n<!-- fak:document-set -->\n\n- [SHIPPED] [Alpha](docs/claims/alpha.md) [exposure: default-on]\n")
	writeFixtureFile(t, root, "docs/claims/alpha.md", "# Alpha\n- [SHIPPED] Alpha works. Witness: `TestAlphaWitness`.\n")
	writeFixtureFile(t, root, "internal/alpha/alpha_test.go", "package alpha\nimport \"testing\"\nfunc TestAlphaWitness(t *testing.T) {}\n")
	writeFixtureFile(t, root, "internal/alphascore/alphascore.go", "package alphascore\nvar Surface = []string{\"POLICY.md\"}\nfunc scoreItems(total int) float64 {\n\tif total == 0 {\n\t\treturn 0\n\t}\n\treturn 100.0\n}\n")
	writeFixtureFile(t, root, "BENCHMARK-AUTHORITY.md", "# BENCHMARK AUTHORITY\n| Claim | Number | Artifact |\n|---|---|---|\n| Fixture [SIMULATED] | 10.0 tok/s mode preview | `experiments/alpha/run.json` |\n")
	writeFixtureFile(t, root, "experiments/alpha/run.json", "{}\n")
	writeFixtureFile(t, root, "docs/cache-value-rollup.md", "# Cache Value\n")
	writeFixtureFile(t, root, "docs/supported/features.md", "# Features\n")
	writeFixtureFile(t, root, ".claude/skills/alpha/SKILL.md", "# Skill\n")
	writeFixtureFile(t, root, ".agents/skills/alpha/SKILL.md", "# Skill\n")
	return root
}

func kpiByKey(t *testing.T, p scorecard.Payload, key string) scorecard.KPI {
	t.Helper()
	for _, k := range p.KPIs {
		if k.Key == key {
			return k
		}
	}
	t.Fatalf("missing KPI %q in payload: %+v", key, p.KPIs)
	return scorecard.KPI{}
}

func TestCleanFixtureScoresZeroDebt(t *testing.T) {
	root := cleanEpistemicFixture(t)
	p := Build(root)
	if !p.OK || p.Corpus[DebtKey] != CleanFloor {
		t.Fatalf("clean fixture expected OK=true and debt=0, got ok=%v debt=%v reason=%q", p.OK, p.Corpus[DebtKey], p.Reason)
	}
	if p.Schema != Schema {
		t.Errorf("schema=%q want %q", p.Schema, Schema)
	}
}

func TestEmptyRootFailsClosed(t *testing.T) {
	p := Build(t.TempDir())
	if p.OK {
		t.Fatalf("empty root must fail closed, got %+v", p)
	}
	if debt, _ := p.Corpus[DebtKey].(int); debt < 5 {
		t.Fatalf("empty root must fail closed on all 5 KPIs, got debt=%v", p.Corpus[DebtKey])
	}
}

func TestNegativeControlsInjectedFailuresDetected(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(t *testing.T, root string)
		wantKPI string
		wantSub string
	}{
		{
			name: "hidden_bidi_char_in_skill",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, ".claude/skills/alpha/SKILL.md", "# Skill\nhidden \u202E override\n")
			},
			wantKPI: "no_hidden_deceptive_chars",
			wantSub: "bidi control U+202E",
		},
		{
			name: "hidden_tag_char_and_zwsp_in_agents",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "AGENTS.md", "# AGENTS.md\nSee [POLICY](POLICY.md)\u200B\U000E0001\n")
			},
			wantKPI: "no_hidden_deceptive_chars",
			wantSub: "U+200B",
		},
		{
			name: "version_drift_in_llms_txt",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "llms.txt", "# fak map\nVersion: **0.57.0**\nUses four `golang.org/x` dependencies.\n")
			},
			wantKPI: "frontdoor_fact_consistency",
			wantSub: "0.57.0",
		},
		{
			name: "dep_count_drift_in_llms_txt",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "llms.txt", "# fak map\nVersion: **0.60.0**\nUses two `golang.org/x` dependencies.\n")
			},
			wantKPI: "frontdoor_fact_consistency",
			wantSub: "go.mod requires 4",
		},
		{
			name: "default_deny_contradiction_in_readme",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "README.md", "# fak\n`fak` v0.60.0.\nEverything is default-deny on every run.\n")
			},
			wantKPI: "frontdoor_fact_consistency",
			wantSub: "default_open",
		},
		{
			name: "dead_instruction_path_in_agents",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "AGENTS.md", "# AGENTS.md\nRun `tools/does_not_exist.py`.\n")
			},
			wantKPI: "frontdoor_fact_consistency",
			wantSub: "tools/does_not_exist.py",
		},
		{
			name: "exposure_undeclared_in_claims",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "docs/claims/alpha.md", "# Alpha\n- [SHIPPED] Alpha works (opt-in flag required). Witness: `TestAlphaWitness`.\n")
			},
			wantKPI: "claim_witness_integrity",
			wantSub: "EXPOSURE_UNDECLARED",
		},
		{
			name: "phantom_test_witness_in_claims",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "docs/claims/alpha.md", "# Alpha\n- [SHIPPED] Alpha works. Witness: `TestDoesNotExistAnywhere`.\n")
			},
			wantKPI: "claim_witness_integrity",
			wantSub: "PHANTOM_TEST_WITNESS",
		},
		{
			name: "zero_zero_scorecard_blindness",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "internal/badscore/badscore.go", "package badscore\nfunc kpiBad(total int) float64 {\n\tscore := 100.0\n\tif total > 0 {\n\t\tscore = 50.0\n\t}\n\treturn score\n}\n")
			},
			wantKPI: "scorecard_nonzero_coverage",
			wantSub: "0/0 vacuous green",
		},
		{
			name: "zero_denom_affordance_ratio_default_one",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "internal/badscore/badscore.go", "package badscore\ntype KPI struct{ TotalInterventions int; AffordanceRatio float64; Pass bool }\nfunc newBadKPI() KPI {\n\treturn KPI{AffordanceRatio: 1.0, Pass: true}\n}\n")
			},
			wantKPI: "scorecard_nonzero_coverage",
			wantSub: "0/0 vacuous green",
		},
		{
			name: "zero_denom_interventions_le_zero_pass_true",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "internal/badscore/badscore.go", "package badscore\ntype KPI struct{ TotalInterventions int; AffordanceRatio float64; Pass bool }\nfunc evalBad(k *KPI) bool {\n\tif k.TotalInterventions <= 0 {\n\t\tk.Pass = true\n\t}\n\treturn k.Pass\n}\n")
			},
			wantKPI: "scorecard_nonzero_coverage",
			wantSub: "0/0 vacuous green",
		},
		{
			name: "dead_hardcoded_surface_path_in_scorecard",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "internal/badscore/badscore.go", "package badscore\nvar ReportingSurfaces = []string{\"cmd/fak/missing_surface.go\"}\n")
			},
			wantKPI: "scorecard_nonzero_coverage",
			wantSub: "missing_surface.go",
		},
		{
			name: "unlabeled_simulated_claim_in_benchmark_authority",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "BENCHMARK-AUTHORITY.md", "# BENCHMARK AUTHORITY\n- 15.2 tok/s validator-fixture preview in `experiments/alpha/run.json`\n")
			},
			wantKPI: "ml_perf_and_rsi_honesty",
			wantSub: "[SIMULATED]/[MODELED]",
		},
		{
			name: "missing_cited_experiment_artifact",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "BENCHMARK-AUTHORITY.md", "# BENCHMARK AUTHORITY\n- 15.2 tok/s [SIMULATED] see `experiments/alpha/nonexistent.json`\n")
			},
			wantKPI: "ml_perf_and_rsi_honesty",
			wantSub: "experiments/alpha/nonexistent.json",
		},
		{
			name: "stale_line_still_checks_cited_artifact_path",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "BENCHMARK-AUTHORITY.md", "# BENCHMARK AUTHORITY\n- stale baseline note citing `experiments/alpha/stale_ghost.json`\n")
			},
			wantKPI: "ml_perf_and_rsi_honesty",
			wantSub: "experiments/alpha/stale_ghost.json",
		},
		{
			name: "ungrounded_cloud_only_superiority_claim",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "README.md", "# fak\n`fak` v0.60.0.\n- Cloud-only hosted API is always superior and outperforms local inference.\n")
			},
			wantKPI: "ml_perf_and_rsi_honesty",
			wantSub: "ungrounded cloud-only superiority",
		},
		{
			name: "vacuous_zero_zero_green_claim",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "docs/supported/features.md", "# Features\n- Local suite status: 0/0 passed (100% green).\n")
			},
			wantKPI: "ml_perf_and_rsi_honesty",
			wantSub: "0/0 vacuous-green",
		},
		{
			name: "ungrounded_high_multiplier_native_prefill_claim",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "BENCHMARK-AUTHORITY.md", "# BENCHMARK AUTHORITY\n- 41x prefill gain: 285.65 tok/s pp1024 and 17.57 tok/s decode c=1.\n")
			},
			wantKPI: "ml_perf_and_rsi_honesty",
			wantSub: DefectUngroundedMultiplier,
		},
		{
			name: "hw_witnessed_results_missing_three_anchors",
			mutate: func(t *testing.T, root string) {
				writeFixtureFile(t, root, "docs/benchmarks/published/sample/RESULTS.md", "# Sample [HW-WITNESSED]\n\n- 12x decode speedup (48.0 tok/s)\n")
			},
			wantKPI: "ml_perf_and_rsi_honesty",
			wantSub: DefectUngroundedMultiplier,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := cleanEpistemicFixture(t)
			tc.mutate(t, root)
			p := Build(root)
			if p.OK {
				t.Fatalf("expected epistemic_debt > 0 for %s, got clean payload", tc.name)
			}
			debt, _ := p.Corpus[DebtKey].(int)
			if debt <= 0 {
				t.Fatalf("expected epistemic_debt > 0, got %v", p.Corpus[DebtKey])
			}
			var foundKPI *scorecard.KPI
			for i := range p.KPIs {
				if p.KPIs[i].Key == tc.wantKPI {
					foundKPI = &p.KPIs[i]
					break
				}
			}
			if foundKPI == nil || len(foundKPI.Defects) == 0 {
				t.Fatalf("expected defects in KPI %s, got %+v", tc.wantKPI, foundKPI)
			}
			joined := strings.Join(foundKPI.Defects, "\n")
			if !strings.Contains(joined, tc.wantSub) {
				t.Errorf("KPI %s defects = %q, want substring %q", tc.wantKPI, joined, tc.wantSub)
			}
		})
	}
}

func TestI18nExcludedFromDeceptiveChars(t *testing.T) {
	root := cleanEpistemicFixture(t)
	writeFixtureFile(t, root, "docs/i18n/te/README.md", "Telugu text with ZWNJ \u200C and ZWSP \u200B\n")
	p := Build(root)
	if !p.OK {
		t.Fatalf("docs/i18n/ must be excluded from deceptive char scan, got %v", p.Reason)
	}
}

func TestLiveTreeProducesValidEnvelope(t *testing.T) {
	p := Build("../..")
	if p.Schema != Schema {
		t.Errorf("schema=%q want %q", p.Schema, Schema)
	}
	if len(p.KPIs) != 5 { //boundarylint:ignore CHANGE_DETECTOR_TEST the KPI envelope schema defines exactly 5 KPIs
		t.Fatalf("expected 5 KPIs, got %d", len(p.KPIs))
	}
	for _, key := range []string{DebtKey, "grade", "score", "value", "kpi_count"} {
		if _, ok := p.Corpus[key]; !ok {
			t.Errorf("corpus missing key %q: %v", key, p.Corpus)
		}
	}
	t.Logf("live tree epistemic_debt=%v verdict=%s kpis=%d", p.Corpus[DebtKey], p.Verdict, len(p.KPIs))
}

func TestNonzeroCoverageZeroDenomBan(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "total_eq_zero_returns_100",
			src:  "package badscore\nfunc kpiZeroTotal(total int) float64 {\n\tif total == 0 {\n\t\treturn 100.0\n\t}\n\treturn 50.0\n}\n",
		},
		{
			name: "denom_lt_one_returns_100",
			src:  "package badscore\nfunc kpiZeroDenom(denom int) float64 {\n\tif denom < 1 {\n\t\treturn 100.0\n\t}\n\treturn 50.0\n}\n",
		},
		{
			name: "denom_le_zero_returns_kpi_100",
			src:  "package badscore\nimport \"github.com/anthony-chaudhary/fak/pkg/scorecard\"\nfunc kpiZeroDenomKPI(denom int) scorecard.KPI {\n\tif denom <= 0 {\n\t\treturn scorecard.KPI{Key: \"k\", Score: 100.0}\n\t}\n\treturn scorecard.KPI{Key: \"k\", Score: 50.0}\n}\n",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := cleanEpistemicFixture(t)
			writeFixtureFile(t, root, "internal/badscore/badscore.go", tc.src)
			p := Build(root)
			if p.OK {
				t.Fatalf("expected epistemic_debt > 0 for %s", tc.name)
			}
			k := kpiByKey(t, p, "scorecard_nonzero_coverage")
			if len(k.Defects) == 0 {
				t.Fatalf("expected scorecard_nonzero_coverage defects for %s, got none", tc.name)
			}
			joined := strings.Join(k.Defects, "\n")
			if !strings.Contains(joined, "0/0 vacuous green") {
				t.Errorf("expected vacuous green defect, got %q", joined)
			}
		})
	}
}

func TestMLPerfAndRSIHonesty_SpeedupRequiresArtifactAndParity(t *testing.T) {
	root := cleanEpistemicFixture(t)
	writeFixtureFile(t, root, "BENCHMARK-AUTHORITY.md", "# Benchmarks\n- Speculative decode achieves 2.5× speedup without any artifact or parity.\n")
	writeFixtureFile(t, root, "CLAIMS.md", "# Claims\n- [SHIPPED] RadixAttention achieves 4.1× speedup.\n")

	kpi := kpiMLPerfAndRSIHonesty(root)
	if len(kpi.Defects) < 2 {
		t.Fatalf("expected defects for both BENCHMARK-AUTHORITY.md and CLAIMS.md speedup claims, got %v", kpi.Defects)
	}
	joined := strings.Join(kpi.Defects, "\n")
	if !strings.Contains(joined, "BENCHMARK-AUTHORITY.md:2:") || !strings.Contains(joined, "CLAIMS.md:2:") {
		t.Fatalf("expected both BENCHMARK-AUTHORITY.md and CLAIMS.md defects, got:\n%s", joined)
	}

	// Grounded speedup with existing artifact and quality-parity check passes cleanly.
	writeFixtureFile(t, root, "experiments/bench/spec.json", "{}\n")
	writeFixtureFile(t, root, "BENCHMARK-AUTHORITY.md", "# Benchmarks\n- Speculative decode achieves 2.5× speedup (`experiments/bench/spec.json`, quality-parity lossless=true).\n")
	writeFixtureFile(t, root, "CLAIMS.md", "# Claims\n- [SHIPPED] Speculative decode achieves 2.5× speedup (`experiments/bench/spec.json`, quality-parity exact).\n")
	kpiClean := kpiMLPerfAndRSIHonesty(root)
	if len(kpiClean.Defects) != 0 {
		t.Fatalf("expected 0 defects for grounded speedup claims, got %v", kpiClean.Defects)
	}
}

func TestCheckPhysicsAndNominalGrounding(t *testing.T) {
	t.Run("grounded_three_anchor_results_clean", func(t *testing.T) {
		doc := strings.Join([]string{
			"# Benchmark Receipt [HW-WITNESSED]",
			"- decode_tok_s: 120.0",
			"- physics_ceiling_tok_s: 180.0",
			"- roofline_attainment_pct: 66.7%",
			"- nominal_ref_tok_s: 130.0",
			"- nominal_attainment_pct: 92.3%",
			"- perf_regime: NOMINAL",
			"- 2.4x decode gain over previous kernel",
		}, "\n")
		if defects := CheckPhysicsAndNominalGrounding("docs/benchmarks/published/gpu/RESULTS.md", doc); len(defects) != 0 {
			t.Fatalf("expected 0 defects, got %v", defects)
		}
	})

	t.Run("na_with_reason_accepted_for_early_bringup", func(t *testing.T) {
		doc := strings.Join([]string{
			"# Bring-up Receipt [HW-WITNESSED]",
			"| Field | Value |",
			"|---|---|",
			"| physics_ceiling_tok_s | N/A (synthetic micro-op bring-up) |",
			"| nominal_ref_tok_s | N/A (no matched OSS kernel yet) |",
			"| perf_regime | EARLY_BRINGUP |",
		}, "\n")
		if defects := CheckPhysicsAndNominalGrounding("docs/benchmarks/published/bringup/RESULTS.md", doc); len(defects) != 0 {
			t.Fatalf("expected 0 defects for valid N/A (<reason>), got %v", defects)
		}
	})

	t.Run("bare_na_without_reason_rejected", func(t *testing.T) {
		doc := strings.Join([]string{
			"# Receipt [HW-WITNESSED]",
			"- physics_ceiling_tok_s: N/A",
			"- nominal_ref_tok_s: N/A ()",
			"- perf_regime: EARLY_BRINGUP",
		}, "\n")
		defects := strings.Join(CheckPhysicsAndNominalGrounding("docs/benchmarks/published/badna/RESULTS.md", doc), "\n")
		if !strings.Contains(defects, DefectMissingPhysicsCeiling) || !strings.Contains(defects, DefectMissingNominalRef) {
			t.Fatalf("expected missing physics and nominal defects for bare N/A, got:\n%s", defects)
		}
	})

	t.Run("ungrounded_high_multiplier_missing_all_anchors", func(t *testing.T) {
		doc := "# Bring-up [HW-WITNESSED]\n- 41x prefill gain: 285.65 tok/s pp1024 and 17.57 tok/s decode c=1\n"
		defects := strings.Join(CheckPhysicsAndNominalGrounding("docs/benchmarks/published/cold/RESULTS.md", doc), "\n")
		for _, tok := range []string{DefectUngroundedMultiplier, DefectMissingPhysicsCeiling, DefectMissingNominalRef, DefectMissingPerfRegime} {
			if !strings.Contains(defects, tok) {
				t.Errorf("expected %s in defects, got:\n%s", tok, defects)
			}
		}
	})

	t.Run("sub_nominal_attainment_requires_sub_nominal_or_bringup_label", func(t *testing.T) {
		doc := strings.Join([]string{
			"# Receipt [HW-WITNESSED]",
			"- physics_ceiling_tok_s: 3000",
			"- roofline_attainment_pct: 9.5%",
			"- nominal_ref_tok_s: 1500",
			"- nominal_attainment_pct: 19.0%",
			"- perf_regime: NOMINAL",
		}, "\n")
		defects := strings.Join(CheckPhysicsAndNominalGrounding("docs/benchmarks/published/subnom/RESULTS.md", doc), "\n")
		if !strings.Contains(defects, DefectSubNominalUnmarked) {
			t.Fatalf("expected %s, got:\n%s", DefectSubNominalUnmarked, defects)
		}

		fixed := strings.ReplaceAll(doc, "perf_regime: NOMINAL", "perf_regime: EARLY_BRINGUP")
		if fixedDefects := CheckPhysicsAndNominalGrounding("docs/benchmarks/published/subnom/RESULTS.md", fixed); len(fixedDefects) != 0 {
			t.Fatalf("expected 0 defects when labeled EARLY_BRINGUP, got %v", fixedDefects)
		}
	})

	t.Run("non_results_or_non_hw_witnessed_ignored", func(t *testing.T) {
		if d := CheckPhysicsAndNominalGrounding("docs/benchmarks/notes.md", "[HW-WITNESSED] 10x decode"); len(d) != 0 {
			t.Fatalf("non-RESULTS.md should be ignored, got %v", d)
		}
		if d := CheckPhysicsAndNominalGrounding("docs/benchmarks/published/sim/RESULTS.md", "[SIMULATED] 10x decode"); len(d) != 0 {
			t.Fatalf("non-HW-WITNESSED RESULTS.md should be ignored, got %v", d)
		}
	})

	t.Run("line_level_perf_doc_grounded_vs_ungrounded", func(t *testing.T) {
		root := cleanEpistemicFixture(t)
		writeFixtureFile(t, root, "BENCHMARK-AUTHORITY.md", "# Benchmarks\n- 41x prefill gain: 285.65 tok/s pp1024 (physics_ceiling_tok_s=4000, 7.1% of physics, nominal_ref_tok_s=2000, 14.3% of nominal, perf_regime=EARLY_BRINGUP).\n- Fractional ratio 0.5x decode vs reference does not trigger high-multiplier check.\n")
		kpi := kpiMLPerfAndRSIHonesty(root)
		if len(kpi.Defects) != 0 {
			t.Fatalf("expected 0 defects for 3-anchor grounded high-multiplier line and fractional ratio, got %v", kpi.Defects)
		}
	})

	t.Run("results_defects_not_duplicated_into_frontdoor_kpi", func(t *testing.T) {
		root := cleanEpistemicFixture(t)
		writeFixtureFile(t, root, "docs/benchmarks/published/sample/RESULTS.md", "# Sample [HW-WITNESSED]\n- 12x decode speedup (48.0 tok/s)\n")
		p := Build(root)
		fd := kpiByKey(t, p, "frontdoor_fact_consistency")
		if len(fd.Defects) != 0 {
			t.Fatalf("frontdoor_fact_consistency must not duplicate RESULTS.md Layer 3 defects, got %v", fd.Defects)
		}
		ml := kpiByKey(t, p, "ml_perf_and_rsi_honesty")
		if len(ml.Defects) == 0 {
			t.Fatalf("expected RESULTS.md Layer 3 defects in ml_perf_and_rsi_honesty")
		}
	})

	t.Run("dimension_products_not_flagged_as_multipliers", func(t *testing.T) {
		doc := "# Tile Probe [HW-WITNESSED]\n- tile_cov = fraction of 64×64 geometric tiles; proceed = 598 = 23 × 26.\n"
		defects := strings.Join(CheckPhysicsAndNominalGrounding("docs/benchmarks/published/tile/RESULTS.md", doc), "\n")
		if strings.Contains(defects, DefectUngroundedMultiplier) {
			t.Fatalf("tile dimensions 64x64 / 23 x 26 must not trigger %s, got:\n%s", DefectUngroundedMultiplier, defects)
		}
	})

	t.Run("non_gpu_speedup_false_positives_exempt_while_genuine_fails", func(t *testing.T) {
		root := cleanEpistemicFixture(t)
		writeFixtureFile(t, root, "BENCHMARK-AUTHORITY.md", strings.Join([]string{
			"# Benchmarks",
			"- Speculative decode E(K=4) = 5.00× verify-pass ceiling; NOT wall-clock tokens/sec, no GPU.",
			"- GPU/CPU Q8 decode crossover: CPU lead 7.2× (135M) -> 1.16× (1.5B).",
			"| Exact prefill-token ratio A/C | 62.0× | prefill_tokens.a_over_c=62.05 |",
			"- On 135M the CPU wins outright: cpu-q8 decode 176.9 tok/s is 7.2× the GPU, and CPU prefill is 40-75× the GPU.",
			"### F1 — tombstone note",
			"Re-measured as 5.3×/7.4× after prefill softcap.",
			"---",
		}, "\n"))
		if kpi := kpiMLPerfAndRSIHonesty(root); len(kpi.Defects) != 0 {
			t.Fatalf("expected 0 false-positive defects, got %v", kpi.Defects)
		}

		writeFixtureFile(t, root, "BENCHMARK-AUTHORITY.md", "# Benchmarks\n- M2 sequence prefill: 7.80× speedup (19.73 ms vs 153.91 ms, 120.63 tok/s).\n")
		kpi := kpiMLPerfAndRSIHonesty(root)
		if !strings.Contains(strings.Join(kpi.Defects, "\n"), DefectUngroundedMultiplier) {
			t.Fatalf("expected genuine ungrounded 7.80x prefill claim to fail with %s, got %v", DefectUngroundedMultiplier, kpi.Defects)
		}
	})
}
