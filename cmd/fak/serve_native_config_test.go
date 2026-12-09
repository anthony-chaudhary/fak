package main

import (
	"bytes"
	"flag"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cohortbatch"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestNativeControlFlagsExposeSharedPublicHelp(t *testing.T) {
	fs := flag.NewFlagSet("native-controls", flag.ContinueOnError)
	var out bytes.Buffer
	fs.SetOutput(&out)
	registerNativeControlFlags(fs)
	fs.PrintDefaults()
	for _, name := range []string{
		"native-qwen-q4k-prefill-chunk-tokens",
		"native-qwen35-metal-gdn-sequence",
		"native-q4k-gateup-slab",
		"kv-precision",
		"native-prefix-profile",
		"vulkan-q4k-profile",
		"vulkan-stage-q4k",
	} {
		if !strings.Contains(out.String(), "-"+name) {
			t.Errorf("shared native help omitted --%s\n%s", name, out.String())
		}
	}
}

func TestServeNativeFlagsReachTypedPlannerConfig(t *testing.T) {
	t.Setenv("FAK_BACKEND", "")
	t.Setenv("FAK_UP_KV_PRECISION", "")
	t.Setenv("FAK_INKERNEL_QWEN_Q4K_PREFILL_CHUNK_TOKENS", "4096")
	t.Setenv("FAK_INKERNEL_QWEN35_METAL_GDN_SEQUENCE", "off")
	t.Setenv("FAK_Q4K_GATEUP_SLAB", "0")
	fs, sf := newServeFlagSet()
	if err := fs.Parse([]string{
		"--native-qwen-q4k-prefill-chunk-tokens", "2048",
		"--native-qwen35-metal-gdn-sequence",
		"--native-q4k-gateup-slab",
	}); err != nil {
		t.Fatal(err)
	}
	want := agent.InKernelPlannerConfig{
		QwenQ4KPrefillChunkTokens: 2048,
		Qwen35MetalGDNSequence:    true,
		Q4KGateUpOutputSlab:       true,
		// fak#13263: the serve planner is structurally opted into the continuous
		// batch-decode coalescer (same wiring `fak up` already applies, #1590), so
		// concurrent same-prefix turns share one batched forward. The coalescer's
		// device half (q4k && metal && qwen35-hybrid) still gates at run time.
		BatchDecode: true,
	}
	if got := serveNativePlannerConfig(sf); !reflect.DeepEqual(got, want) {
		t.Fatalf("typed planner config = %+v, want %+v", got, want)
	}
}

func TestServeNativeProfileAndVulkanFlagsReachProductionCallers(t *testing.T) {
	t.Setenv("FAK_PREFIX_PROFILE", "legacy-prefix.jsonl")
	t.Setenv("FAK_VULKAN_Q4K_PROFILE", "0")
	t.Setenv("FAK_VULKAN_STAGE_Q4K", "0")
	oldPrefix, oldVulkan, oldSlab := configureNativePrefixProfile, configureNativeVulkanQ4K, configureNativeQ4KSlab
	t.Cleanup(func() {
		configureNativePrefixProfile, configureNativeVulkanQ4K, configureNativeQ4KSlab = oldPrefix, oldVulkan, oldSlab
	})
	var prefix string
	configureNativePrefixProfile = func(path string) { prefix = path }
	var profile, stage bool
	configureNativeVulkanQ4K = func(_ compute.Backend, gotProfile, gotStage bool) bool {
		profile, stage = gotProfile, gotStage
		return true
	}
	var slab bool
	configureNativeQ4KSlab = func(enabled bool) { slab = enabled }
	fs, sf := newServeFlagSet()
	if err := fs.Parse([]string{"--native-prefix-profile", "profiles/prefix.jsonl", "--native-q4k-gateup-slab", "--vulkan-q4k-profile", "--vulkan-stage-q4k"}); err != nil {
		t.Fatal(err)
	}
	if err := applyNativeControls(nil, serveNativeControlConfig(sf)); err != nil {
		t.Fatal(err)
	}
	if prefix != "profiles/prefix.jsonl" || !profile || !stage || !slab {
		t.Fatalf("production callers got prefix=%q profile=%t stage=%t slab=%t", prefix, profile, stage, slab)
	}
}

func TestServeGPULayersFlagsReachTypedPlannerConfig(t *testing.T) {
	fs, sf := newServeFlagSet()
	if err := fs.Parse([]string{"--gpu-layers", "16"}); err != nil {
		t.Fatal(err)
	}
	if got := serveNativePlannerConfig(sf).DenseGPULayers; got != 16 {
		t.Fatalf("--gpu-layers: DenseGPULayers = %d, want 16", got)
	}

	fs2, sf2 := newServeFlagSet()
	if err := fs2.Parse([]string{"--native-gpu-layers", "24"}); err != nil {
		t.Fatal(err)
	}
	if got := serveNativePlannerConfig(sf2).DenseGPULayers; got != 24 {
		t.Fatalf("--native-gpu-layers: DenseGPULayers = %d, want 24", got)
	}
}

// fak-test:justify why=regression when=changed:cmd/fak/serve*.go
// fak-test:runtime fast est=10ms lane=default
// HW receipts (fak-private docs/benchmarks/receipts + .fak/receipts/abba): h2h-paired-qwen3-8-27b-q4_k_m-raider-fak-20261106T0140Z-cuda.json, ...20261106T0222Z-cuda.json (collapsed), ...20261106T0343Z-cuda.json (parent healthy), abba-20261106T015048Z-comparison.json (knob isolation).
func TestServeNativeKVDefaultF32(t *testing.T) {
	// Closed contract: the resolved precision enum value, not prose.
	t.Run("cuda-unset-defaults-to-f32", func(t *testing.T) {
		t.Setenv("FAK_UP_KV_PRECISION", "")
		t.Setenv("FAK_BACKEND", "")
		fs, sf := newServeFlagSet()
		if err := fs.Parse([]string{"--backend", "cuda"}); err != nil {
			t.Fatal(err)
		}
		if got := serveNativePlannerConfig(sf).KVPrecision; got != model.KVPrecisionFP32 {
			t.Fatalf("unset --kv-precision on --backend cuda resolved %q, want the f32 default enum", got)
		}
		// The default publishes its tier so the fit-estimator seam charges the density the engine realizes.
		if got := os.Getenv("FAK_UP_KV_PRECISION"); got != string(model.KVPrecisionFP32) {
			t.Fatalf("published FAK_UP_KV_PRECISION = %q, want %q", got, model.KVPrecisionFP32)
		}
	})

	// The 16-bit tiers stay fully opt-in via flag and env after the default revert.
	for _, tc := range []struct {
		name string
		args []string
		env  string
		want model.KVPrecision
	}{
		{"flag-fp16", []string{"--backend", "cuda", "--kv-precision", "fp16"}, "", model.KVPrecisionFP16},
		{"flag-bf16", []string{"--backend", "cuda", "--kv-precision", "bf16"}, "", model.KVPrecisionBF16},
		{"env-fp16", []string{"--backend", "cuda"}, "fp16", model.KVPrecisionFP16},
		{"env-bf16", []string{"--backend", "cuda"}, "bf16", model.KVPrecisionBF16},
	} {
		t.Run(tc.name+"-still-selectable", func(t *testing.T) {
			t.Setenv("FAK_UP_KV_PRECISION", tc.env)
			t.Setenv("FAK_BACKEND", "")
			fs, sf := newServeFlagSet()
			if err := fs.Parse(tc.args); err != nil {
				t.Fatal(err)
			}
			if got := serveNativePlannerConfig(sf).KVPrecision; got != tc.want {
				t.Fatalf("%s resolved %q, want %q", tc.name, got, tc.want)
			}
		})
	}

	t.Run("explicit-f32-still-selectable", func(t *testing.T) {
		t.Setenv("FAK_UP_KV_PRECISION", "")
		t.Setenv("FAK_BACKEND", "")
		fs, sf := newServeFlagSet()
		if err := fs.Parse([]string{"--backend", "cuda", "--kv-precision", "f32"}); err != nil {
			t.Fatal(err)
		}
		if got := serveNativePlannerConfig(sf).KVPrecision; got != model.KVPrecisionFP32 {
			t.Fatalf("explicit f32 on --backend cuda resolved %q, want the exact f32 override", got)
		}
	})

	t.Run("env-override-to-f32-still-selectable", func(t *testing.T) {
		t.Setenv("FAK_UP_KV_PRECISION", "f32")
		t.Setenv("FAK_BACKEND", "")
		fs, sf := newServeFlagSet()
		if err := fs.Parse([]string{"--backend", "cuda"}); err != nil {
			t.Fatal(err)
		}
		if got := serveNativePlannerConfig(sf).KVPrecision; got != model.KVPrecisionFP32 {
			t.Fatalf("FAK_UP_KV_PRECISION=f32 on --backend cuda resolved %q, want the exact f32 override", got)
		}
	})

	t.Run("non-cuda-keeps-exact-f32-zero-value", func(t *testing.T) {
		t.Setenv("FAK_UP_KV_PRECISION", "")
		t.Setenv("FAK_BACKEND", "")
		for _, args := range [][]string{
			{}, // host
			{"--backend", "cpu"},
			{"--backend", "vulkan"},
			{"--metal"},
		} {
			fs, sf := newServeFlagSet()
			if err := fs.Parse(args); err != nil {
				t.Fatal(err)
			}
			if got := serveNativePlannerConfig(sf).KVPrecision; got != "" {
				t.Fatalf("%v: unset --kv-precision resolved %q, want the exact f32 zero value", args, got)
			}
		}
		if got := os.Getenv("FAK_UP_KV_PRECISION"); got != "" {
			t.Fatalf("non-CUDA default published FAK_UP_KV_PRECISION=%q, want untouched", got)
		}
	})

	t.Run("default-contract", func(t *testing.T) {
		t.Setenv("FAK_BACKEND", "")
		if got := defaultServeKVPrecisionForBackend(kvBackendCUDA); got != model.KVPrecisionFP32 {
			t.Fatalf("cuda default = %q, want the f32 enum", got)
		}
		for _, backend := range []string{kvBackendHost, kvBackendMetal, kvBackendVulkan} {
			if got := defaultServeKVPrecisionForBackend(backend); got != "" {
				t.Fatalf("%s default = %q, want the exact f32 zero value", backend, got)
			}
		}
		if got := serveRequestedKVBackendName(nil); got != kvBackendHost {
			t.Fatalf("nil flags backend = %q, want host", got)
		}
	})

	// Closed contract for the D3/splitkv interaction: the split-KV chunked-prefill
	// panel (attention.cuh, auto-enabled at prefix >= 1024) reads an f32 KV buffer -
	// qwen35SequenceAttentionLocked dispatches on the realized layer dtype - so the
	// arm is reachable only when the serve-resolved tier is the exact f32 tier. The
	// 16-bit tiers route prompt attention through fcuda_kv_attention_typed, which has
	// no partitioning arm; depth parity vs f32 is owed to the bench campaign, not
	// claimed here. Pinning the boolean forces a conscious update if a typed
	// split-KV arm lands or the default tier changes.
	t.Run("splitkv-panel-arm-reachability", func(t *testing.T) {
		const panelArmTier = model.KVPrecisionFP32
		cases := []struct {
			name string
			args []string
			env  string
			want bool
		}{
			{"cuda-default-f32", []string{"--backend", "cuda"}, "", true},
			{"cuda-explicit-fp16", []string{"--backend", "cuda", "--kv-precision", "fp16"}, "", false},
			{"cuda-bf16", []string{"--backend", "cuda", "--kv-precision", "bf16"}, "", false},
			{"cuda-explicit-f32-flag", []string{"--backend", "cuda", "--kv-precision", "f32"}, "", true},
			{"cuda-explicit-f32-env", []string{"--backend", "cuda"}, "f32", true},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Setenv("FAK_BACKEND", "")
				t.Setenv("FAK_UP_KV_PRECISION", tc.env)
				fs, sf := newServeFlagSet()
				if err := fs.Parse(tc.args); err != nil {
					t.Fatal(err)
				}
				prec := serveNativePlannerConfig(sf).KVPrecision
				if got := prec == panelArmTier; got != tc.want {
					t.Fatalf("%s: resolved %q reaches the f32-only split-KV panel arm = %v, want %v", tc.name, prec, got, tc.want)
				}
			})
		}
	})
}

// fak-test:justify why=regression when=changed:cmd/fak/serve*.go
// fak-test:runtime fast est=50ms lane=default
func TestServeV41EngramLookAheadConfig(t *testing.T) {
	fs, sf := newServeFlagSet()
	if serveNativePlannerConfig(sf).V41EngramLookAhead {
		t.Fatal("look-ahead must default off")
	}
	if !serveNativePlannerConfig(sf).BatchDecode {
		t.Fatal("flag must not change existing serve batching default")
	}
	var help bytes.Buffer
	printServeHelp(&help, fs, "native")
	if !strings.Contains(help.String(), "native-v41-engram-lookahead") {
		t.Fatal("public flag absent from native help")
	}
	if err := fs.Parse([]string{"--native-v41-engram-lookahead"}); err != nil {
		t.Fatal(err)
	}
	cfg := serveNativePlannerConfig(sf)
	if !cfg.V41EngramLookAhead || !cfg.BatchDecode {
		t.Fatal("flag lost or silently switched serving mode")
	}
	got := parseEffectiveServeConfig(t, "", "--native-v41-engram-lookahead").Values["native_v41_engram_lookahead"]
	if got.Value != true || got.Source != "flag" {
		t.Fatalf("effective readback=%+v", got)
	}
	for _, explicit := range []bool{false, true} {
		sf := independentProxyComputeFlags(t, "--base-url", "http://127.0.0.1:18091/v1")
		if explicit {
			sf.explicit["native-v41-engram-lookahead"] = true
		} else {
			*sf.nativeV41EngramLookAhead = true
		}
		remote, err := (&serveRuntime{}).proxyOnlyCompute(sf, func(string) string { return "" })
		if err != nil || remote {
			t.Fatalf("enabled/explicit compute flag ignored: %t %v", remote, err)
		}
	}
	shared := flag.NewFlagSet("shared", flag.ContinueOnError)
	registerNativeControlFlags(shared)
	if shared.Lookup("native-v41-engram-lookahead") != nil {
		t.Fatal("serve-only route advertised by unsupported guard")
	}
}

func TestValidateServeKVPrecisionQ4_0(t *testing.T) {
	for _, raw := range []string{"q4_0", "Q4_0", "q4"} {
		t.Run("flag_"+raw, func(t *testing.T) {
			t.Setenv("FAK_UP_KV_PRECISION", "")
			if err := validateServeKVPrecision(raw); err != nil {
				t.Fatalf("validateServeKVPrecision(%q) = %v, want nil", raw, err)
			}
			prec, ok := resolveKVPrecisionValue(raw)
			if !ok || prec != model.KVPrecisionQ4_0 {
				t.Fatalf("resolveKVPrecisionValue(%q) = (%q, %t), want (%q, true)", raw, prec, ok, model.KVPrecisionQ4_0)
			}
		})
	}

	t.Run("env_q4_0", func(t *testing.T) {
		t.Setenv("FAK_UP_KV_PRECISION", "q4_0")
		if err := validateServeKVPrecision(""); err != nil {
			t.Fatalf("validateServeKVPrecision(env=q4_0) = %v, want nil", err)
		}
		prec, ok := resolveKVPrecisionValue("")
		if !ok || prec != model.KVPrecisionQ4_0 {
			t.Fatalf("resolveKVPrecisionValue(env=q4_0) = (%q, %t), want (%q, true)", prec, ok, model.KVPrecisionQ4_0)
		}
	})

	t.Run("invalid_mentions_q4_0", func(t *testing.T) {
		t.Setenv("FAK_UP_KV_PRECISION", "")
		err := validateServeKVPrecision("q3_0")
		if err == nil || !strings.Contains(err.Error(), "q4_0") {
			t.Fatalf("validateServeKVPrecision(q3_0) = %v, want error mentioning q4_0", err)
		}
	})
}

// fak-test:runtime fast est=20ms lane=default
func TestServeNativeCUDACoalesceGapDefaultAndOverride(t *testing.T) {
	cases := []struct {
		name        string
		args        []string
		backendEnv  string
		gapEnv      string
		wantGap     time.Duration
		wantMaxWait time.Duration
	}{
		{"cuda-flag-default", []string{"--backend", "cuda"}, "", "", defaultCUDACoalesceGap, defaultCUDACoalesceMaxWait},
		{"cuda-env-default", nil, "cuda", "", defaultCUDACoalesceGap, defaultCUDACoalesceMaxWait},
		{"cuda-env-zero-disables", []string{"--backend", "cuda"}, "", "0", 0, 0},
		{"cuda-env-ms-override", []string{"--backend", "cuda"}, "", "5", 5 * time.Millisecond, cohortbatch.DefaultMaxWait},
		{"cuda-env-duration-override", []string{"--backend", "cuda"}, "", "3ms", 3 * time.Millisecond, cohortbatch.DefaultMaxWait},
		{"cuda-env-clamped-max", []string{"--backend", "cuda"}, "", "500", cohortbatch.MaxDuration, cohortbatch.MaxDuration},
		{"cpu-default-zero", []string{"--backend", "cpu"}, "", "", 0, 0},
		{"generic-dense-cohort-default", []string{"--native-generic-dense-cohort"}, "", "", cohortbatch.DefaultGap, cohortbatch.DefaultMaxWait},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("FAK_BACKEND", tc.backendEnv)
			t.Setenv("FAK_UP_KV_PRECISION", "")
			t.Setenv(serveCoalesceGapEnv, tc.gapEnv)
			fs, sf := newServeFlagSet()
			if err := fs.Parse(tc.args); err != nil {
				t.Fatal(err)
			}
			cfg := serveNativePlannerConfig(sf)
			if cfg.CoalesceGap != tc.wantGap || cfg.CoalesceMaxWait != tc.wantMaxWait {
				t.Fatalf("CoalesceGap=%s CoalesceMaxWait=%s, want %s/%s", cfg.CoalesceGap, cfg.CoalesceMaxWait, tc.wantGap, tc.wantMaxWait)
			}
		})
	}
}
