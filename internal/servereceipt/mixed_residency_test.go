package servereceipt

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestMixedResidency12GBFit(t *testing.T) {
	facts := Facts{
		Schema:               FactsSchema,
		Model:                "Qwen4-35B-A3B-GSQ-RCO-IQ2_S",
		WeightsBytes:         11_880_000_000,
		OffloadedLookupBytes: 1_020_000_000 + 21_760_000_000,
		OptionalMTPBytes:     490_000_000,
		CheckpointQuant:      "IQ2_S",
		ObservedAt:           "2026-12-09",
		SourceURLs:           []string{"https://example.invalid/qwen4-35b-a3b-iq2s"},
		NumAttentionHeads:    16,
		KV: KVShape{
			FullAttnLayers:   10,
			KVLoraRank:       512,
			QKRopeHeadDim:    512,
			LatentDTypeBytes: 2,
			TPReplicated:     true,
		},
	}
	cfg := Config{
		TP:                  1,
		PP:                  1,
		MaxNumSeqs:          1,
		GPUMemUtil:          0.95,
		ActivationReserveGB: 0.25,
	}

	for _, gpuKey := range []string{"rtx-4070-12gb", "rtx-5070-12gb"} {
		t.Run(gpuKey, func(t *testing.T) {
			receipt, err := Plan(facts, testGPU(t, gpuKey), cfg)
			if err != nil {
				t.Fatalf("Plan(%s): %v", gpuKey, err)
			}
			if receipt.Verdict != VerdictOK {
				t.Fatalf("verdict = %s (%s), want OK", receipt.Verdict, receipt.Reason)
			}
			ar := receipt.Arithmetic
			if ar.WeightsPerGPUBytes != 11_880_000_000 {
				t.Fatalf("weights_per_gpu = %d, want 11880000000", ar.WeightsPerGPUBytes)
			}
			if ar.OffloadedLookupBytes != 22_780_000_000 {
				t.Fatalf("offloaded_lookup = %d, want 22780000000", ar.OffloadedLookupBytes)
			}
			if ar.OptionalMTPBytes != 490_000_000 {
				t.Fatalf("optional_mtp = %d, want 490000000", ar.OptionalMTPBytes)
			}
			if ar.TotalCheckpointBytes != 35_150_000_000 {
				t.Fatalf("total_checkpoint = %d, want 35150000000", ar.TotalCheckpointBytes)
			}
			for _, w := range receipt.Warnings {
				if w == WarnFP4NotNative {
					t.Fatalf("spurious WarnFP4NotNative on %s for IQ2_S checkpoint", gpuKey)
				}
			}

			md := RenderMD(receipt)
			for _, sub := range []string{"checkpoint_quant IQ2_S", "offloaded_lookup =", "optional_mtp =", "total_checkpoint ="} {
				if !strings.Contains(md, sub) {
					t.Fatalf("RenderMD missing %q:\n%s", sub, md)
				}
			}

			raw, err := RenderJSON(receipt)
			if err != nil {
				t.Fatalf("RenderJSON: %v", err)
			}
			var rt Receipt
			if err := json.Unmarshal(raw, &rt); err != nil {
				t.Fatalf("Unmarshal: %v", err)
			}
			if doc := Validate(rt); !doc.OK {
				t.Fatalf("Validate(round-trip) failed: %+v", doc.Diffs)
			}

			mutLookup := rt
			mutLookup.Arithmetic.OffloadedLookupBytes++
			if doc := Validate(mutLookup); doc.OK {
				t.Fatal("Validate accepted perturbed offloaded_lookup_bytes")
			}

			mutMTP := rt
			mutMTP.Arithmetic.OptionalMTPBytes++
			if doc := Validate(mutMTP); doc.OK {
				t.Fatal("Validate accepted perturbed optional_mtp_bytes")
			}

			mutTotal := rt
			mutTotal.Arithmetic.TotalCheckpointBytes++
			if doc := Validate(mutTotal); doc.OK {
				t.Fatal("Validate accepted perturbed total_checkpoint_bytes")
			}
		})
	}

	allResident := facts
	allResident.WeightsBytes = facts.WeightsBytes + facts.OffloadedLookupBytes + facts.OptionalMTPBytes
	allResident.OffloadedLookupBytes = 0
	allResident.OptionalMTPBytes = 0
	infeasible, err := Plan(allResident, testGPU(t, "rtx-5070-12gb"), cfg)
	if err != nil {
		t.Fatalf("Plan(allResident): %v", err)
	}
	if infeasible.Verdict != VerdictInfeasible {
		t.Fatalf("all-resident verdict = %s, want INFEASIBLE", infeasible.Verdict)
	}
}

func TestCheckpointQuantSuppressesFP4Warning(t *testing.T) {
	base := loadTinyFacts(t)
	cfg := Config{TP: 1, PP: 1, MaxNumSeqs: 4, GPUMemUtil: 0.90, ActivationReserveGB: 1}

	cases := []struct {
		name     string
		gpuKey   string
		quant    string
		wantWarn bool
	}{
		{name: "rtx4070_unset_v1", gpuKey: "rtx-4070-12gb", quant: "", wantWarn: true},
		{name: "rtx4070_nvfp4", gpuKey: "rtx-4070-12gb", quant: "NVFP4", wantWarn: true},
		{name: "rtx4070_iq2s", gpuKey: "rtx-4070-12gb", quant: "IQ2_S", wantWarn: false},
		{name: "rtx4090_q4km", gpuKey: "rtx-4090-24gb", quant: "Q4_K_M", wantWarn: false},
		{name: "h200_iq2s_mix", gpuKey: "h200-141gb", quant: "IQ2_S+IQ4_NL+Q6_K", wantWarn: false},
		{name: "rtx5070_nvfp4", gpuKey: "rtx-5070-12gb", quant: "NVFP4", wantWarn: false},
		{name: "rtx5090_nvfp4", gpuKey: "rtx-5090-32gb", quant: "NVFP4", wantWarn: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := base
			f.CheckpointQuant = tc.quant
			r, err := Plan(f, testGPU(t, tc.gpuKey), cfg)
			if err != nil {
				t.Fatalf("Plan: %v", err)
			}
			got := false
			for _, w := range r.Warnings {
				if w == WarnFP4NotNative {
					got = true
				}
			}
			if got != tc.wantWarn {
				t.Fatalf("WarnFP4NotNative = %t, want %t (warnings: %v)", got, tc.wantWarn, r.Warnings)
			}
		})
	}
}

func TestMixedResidencyInputErrors(t *testing.T) {
	base := loadTinyFacts(t)
	gpu := testGPU(t, "rtx-5080-16gb")
	cfg := Config{TP: 1, PP: 1, MaxNumSeqs: 4, GPUMemUtil: 0.90, ActivationReserveGB: 1}

	negLookup := base
	negLookup.OffloadedLookupBytes = -1
	if _, err := Plan(negLookup, gpu, cfg); err == nil {
		t.Fatal("Plan(negative offloaded_lookup_bytes) = nil, want error")
	}

	negMTP := base
	negMTP.OptionalMTPBytes = -1
	if _, err := Plan(negMTP, gpu, cfg); err == nil {
		t.Fatal("Plan(negative optional_mtp_bytes) = nil, want error")
	}
}
