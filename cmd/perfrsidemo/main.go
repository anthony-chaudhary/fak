package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/perfrsiscore"
)

// deterministicFixture is a complete, self-consistent evidence set: every
// dimension with a current value has its owning cycle/improvement/provenance/
// learning/hardware section (see perfrsiscore owningSection and validate).
const deterministicFixture = `{
  "schema": "fak-performance-rsi-evidence/1",
  "snapshot": "fixture",
  "target_multiplier": 100,
  "dimensions": [
    {"id":"cycle_time","source":"cycle:fak-performance-rsi-cycle/1","direction":"lower","target":0.2,"unit":"hours","next_action":"shorten cycle"},
    {"id":"improvement_yield","source":"improvement:fak-performance-rsi-improvement/1","direction":"higher","target":100,"unit":"percent","next_action":"raise yield"},
    {"id":"evaluation_latency","source":"cycle:fak-performance-rsi-cycle/1","direction":"lower","target":0.01,"unit":"hours","next_action":"reduce evaluation latency","evidence_kind":"native_benchmark","engine":"fak-native/qwen3.8"},
    {"id":"receipt_coverage","source":"improvement:fak-performance-rsi-improvement/1","direction":"higher","target":100,"unit":"percent","next_action":"capture receipts"},
    {"id":"quality_gate_coverage","source":"improvement:fak-performance-rsi-improvement/1","direction":"higher","target":100,"unit":"percent","next_action":"add quality gates"},
    {"id":"experiment_throughput","source":"cycle:fak-performance-rsi-cycle/1","direction":"higher","target":10,"unit":"experiments/day","next_action":"increase safe throughput"},
    {"id":"hypothesis_calibration","source":"learning:fak-performance-rsi-learning/1","direction":"higher","target":100,"unit":"percent","next_action":"calibrate ranking"},
    {"id":"discovery_freshness","source":"provenance:fak-performance-rsi-provenance/1","direction":"lower","target":1,"unit":"hours","next_action":"refresh discovery"},
    {"id":"adaptation_speed","source":"provenance:fak-performance-rsi-provenance/1","direction":"lower","target":1,"unit":"hours","next_action":"adapt faster"},
    {"id":"reuse_ratio","source":"provenance:fak-performance-rsi-provenance/1","direction":"higher","target":100,"unit":"percent","next_action":"reuse mechanisms"},
    {"id":"learning_retention","source":"learning:fak-performance-rsi-learning/1","direction":"higher","target":100,"unit":"percent","next_action":"retain learning"},
    {"id":"production_transfer","source":"provenance:fak-performance-rsi-provenance/1","direction":"lower","target":100,"unit":"hours","next_action":"transfer experiments"},
    {"id":"hardware_utilization","source":"hardware:fak-performance-rsi-hardware/1","direction":"higher","target":100,"unit":"percent","next_action":"use hardware"},
    {"id":"attribution_quality","source":"improvement:fak-performance-rsi-improvement/1","direction":"higher","target":100,"unit":"percent","next_action":"improve attribution"},
    {"id":"automation_coverage","source":"cycle:fak-performance-rsi-cycle/1","direction":"higher","target":100,"unit":"percent","next_action":"automate loop"},
    {"id":"compounding_rate","source":"learning:fak-performance-rsi-learning/1","direction":"higher","target":100,"unit":"percent","next_action":"compound learning"}
  ],
  "cycle": {
    "schema": "fak-performance-rsi-cycle/1",
    "engine": "fak-native/qwen3.8",
    "idea_at": "2026-08-28T10:00:00Z",
    "queue_at": "2026-08-28T10:10:00Z",
    "execution_at": "2026-08-28T10:30:00Z",
    "evaluation_at": "2026-08-28T11:00:00Z",
    "landing_at": "2026-08-28T11:30:00Z",
    "learning_at": "2026-08-28T12:00:00Z",
    "operator_active_seconds": 1800
  },
  "improvement": {
    "schema": "fak-performance-rsi-improvement/1",
    "engine": "fak-native/qwen3.8",
    "hypothesis": "Fusing dispatch metadata preparation reduces matched end-to-end latency without changing output quality.",
    "changed_module": "internal/engine@r71+g8effa9524",
    "receipt_digest": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "receipt_artifact": "docs/_witnesses/issue-9781-performance-rsi-improvement.json",
    "baseline": {"value": 125.0, "unit": "milliseconds"},
    "candidate": {"value": 96.0, "unit": "milliseconds"},
    "quality": {"gate": "exact-output-parity", "baseline_passed": true, "candidate_passed": true, "parity": true},
    "net_true_gain": {"value": 20.0, "unit": "percent", "overhead_value": 4.0, "overhead_unit": "milliseconds", "includes_overhead": true},
    "baseline_envelope": {"model": "Qwen3.8", "quantization": "Q4_K_M", "hardware": "scrubbed CUDA accelerator", "workload": "128-token deterministic decode", "context_tokens": 4096, "batch_size": 1},
    "candidate_envelope": {"model": "Qwen3.8", "quantization": "Q4_K_M", "hardware": "scrubbed CUDA accelerator", "workload": "128-token deterministic decode", "context_tokens": 4096, "batch_size": 1},
    "causal": {"ablation": "disable fused dispatch metadata preparation only", "control_value": 124.0, "treatment_value": 96.0, "unit": "milliseconds", "isolates_change": true},
    "launch_context": {
      "schema": "fak.launch-context.v1",
      "hardware": {"platform": "linux", "backend": "vulkan", "driver_version": "24.1", "kernel_version": "6.10", "governor": "performance", "clocks_mhz": 2400, "thermal_c": 45, "power_w": 55},
      "code_version": {"sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
      "launch_params": {"argv": ["fak", "bench"], "env_keys": ["FAK_ENGINE"], "resolved_flags": {"ctx": "4096"}},
      "change_set": {"base": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "head": "cccccccccccccccccccccccccccccccccccccccc"},
      "kernels": ["q4k_matmul"],
      "input_conditions": {"shapes": ["1x4096"], "dtypes": ["q4_k"], "batch_size": 1, "concurrency": 1, "prompt_tokens": 512, "prefix_tokens": 128, "decode_tokens": 256},
      "threads": {"workers": 8, "observers": 1, "engine": 4},
      "intervals": [{"name": "decode", "ns": 1000}],
      "code_paths": ["internal/model/decode.go"]
    }
  },
  "provenance": {
    "schema": "fak-performance-rsi-provenance/1",
    "source": {"repository": "https://github.com/ml-explore/mlx", "revision": "43d2f06cb87e76895bf9a152bade4fee83408643", "published_at": "2026-08-24T12:15:56Z"},
    "discovery_at": "2026-08-25T04:19:02Z",
    "adaptation_started_at": "2026-08-28T14:03:05Z",
    "adaptation_start_explicit": true,
    "experiment": {"artifact": "internal/qwen38quantrun/metal_sequence_receipt_test.go", "linked": true},
    "reuse": {"reused_mechanisms": 1, "reinvented_mechanisms": 0, "classification": "adapted_known_art"},
    "production": {"module_at_rev": "internal/qwen38quantrun@r17+g5e0db65c5", "commit_sha": "5e0db65c50288ec16d9f4f6b5a50bf7174f709c9", "landed_at": "2026-08-28T14:54:34Z", "engine": "fak-native", "artifact": "internal/qwen38quantrun/metal_sequence_receipt.go"},
    "unit": "hours"
  },
  "learning": {
    "schema": "fak-performance-rsi-learning/1",
    "rows": [
      {"cycle_id": "c1", "hypothesis_id": "h1", "recurrence_key": "parser", "predicted_improvement_percent": 20, "confidence_percent": 50, "observed_improvement_percent": 10, "learning_id": "l1", "learning_recorded": true, "cycle_time_hours": 10, "engine": "fak-native", "artifact": "internal/perfrsiscore/testdata/complete.json"},
      {"cycle_id": "c2", "hypothesis_id": "h2", "recurrence_key": "parser", "predicted_improvement_percent": 12, "confidence_percent": 30, "observed_improvement_percent": 0, "learning_reused": true, "prior_learning_id": "l1", "cycle_time_hours": 8, "engine": "fak-native", "artifact": "internal/perfrsiscore/testdata/complete.json"},
      {"cycle_id": "c3", "hypothesis_id": "h3", "recurrence_key": "parser", "predicted_improvement_percent": 8, "confidence_percent": 20, "observed_improvement_percent": 0, "learning_reused": true, "prior_learning_id": "l1", "repeated_failure": true, "cycle_time_hours": 6, "engine": "fak-native", "artifact": "internal/perfrsiscore/testdata/complete.json"}
    ]
  },
  "hardware": {
    "schema": "fak-performance-rsi-hardware/1",
    "runs": [
      {"enqueued_at": "2026-08-28T10:00:00Z", "started_at": "2026-08-28T10:10:00Z", "ended_at": "2026-08-28T11:10:00Z", "requested_device_class": "cuda-l4", "active_utilization": 50, "utilization_unit": "percent", "workload_id": "workload-a", "engine": "fak-native"},
      {"enqueued_at": "2026-08-28T12:00:00Z", "started_at": "2026-08-28T12:20:00Z", "ended_at": "2026-08-28T15:20:00Z", "requested_device_class": "cuda-h100", "active_utilization": 90, "utilization_unit": "percent", "workload_id": "workload-b", "engine": "fak-native"}
    ]
  }
}`

func main() {
	os.Exit(run(os.Stdout, os.Stderr, os.Args[1:]))
}

func run(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("perfrsidemo", flag.ContinueOnError)
	fs.SetOutput(stderr)
	selfcheck := fs.Bool("selfcheck", false, "run deterministic performance-rsi scorecard selfcheck")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: perfrsidemo [-selfcheck]")
		return 2
	}

	evidence, err := perfrsiscore.Decode(strings.NewReader(deterministicFixture))
	if err != nil {
		fmt.Fprintf(stderr, "perfrsidemo: decode fixture: %v\n", err)
		return 1
	}

	report := perfrsiscore.Score(evidence)

	if *selfcheck {
		if err := validateSelfcheck(report); err != nil {
			fmt.Fprintf(stderr, "selfcheck: FAIL: %v\n", err)
			return 1
		}
		fmt.Fprintln(stdout, perfrsiscore.RenderHuman(report))
		fmt.Fprintln(stdout, "selfcheck: PASS (deterministic performance-rsi scorecard)")
		return 0
	}

	fmt.Fprintln(stdout, perfrsiscore.RenderHuman(report))
	return 0
}

func validateSelfcheck(report perfrsiscore.Report) error {
	if report.Schema != perfrsiscore.ReportSchema {
		return fmt.Errorf("schema = %q, want %q", report.Schema, perfrsiscore.ReportSchema)
	}

	canon := perfrsiscore.DimensionIDs()
	if len(report.Dimensions) != len(canon) {
		return fmt.Errorf("dimensions count = %d, want %d", len(report.Dimensions), len(canon))
	}

	seen := make(map[string]bool, len(canon))
	for _, d := range report.Dimensions {
		seen[d.ID] = true
	}
	for _, id := range canon {
		if !seen[id] {
			return fmt.Errorf("missing canonical dimension %q", id)
		}
	}

	if report.DominantBottleneck == "" {
		return fmt.Errorf("dominant bottleneck is empty")
	}
	if report.DominantBottleneck != "evaluation_latency" {
		return fmt.Errorf("dominant bottleneck = %q, want %q", report.DominantBottleneck, "evaluation_latency")
	}

	return nil
}
