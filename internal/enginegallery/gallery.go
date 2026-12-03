package enginegallery

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

// Schema identifies the schema format for engine pack manifests.
const Schema = "fak.engine-pack/v1alpha1"

// Preset describes a curated fak engine composition preset.
type Preset struct {
	ID            string `json:"id"`
	Name          string `json:"name"`
	For           string `json:"for"`
	Problem       string `json:"problem"`
	Today         string `json:"today"`
	BetterBecause string `json:"better_because"`
	Witness       string `json:"witness"`
}

// Pack represents the serialized manifest written to engine.pack.json when initializing a preset.
type Pack struct {
	Schema        string               `json:"schema"`
	PresetID      string               `json:"preset_id"`
	Name          string               `json:"name"`
	SpecDigest    string               `json:"spec_digest"`
	Spec          enginekit.EngineSpec `json:"spec"`
	For           string               `json:"for"`
	Problem       string               `json:"problem"`
	Today         string               `json:"today"`
	BetterBecause string               `json:"better_because"`
	Witness       string               `json:"witness"`
	Upgrade       string               `json:"upgrade"`
}

// InitResult records the target directory and files created or preserved during preset initialization.
type InitResult struct {
	Directory string   `json:"directory"`
	Preset    string   `json:"preset"`
	Created   []string `json:"created"`
	Preserved []string `json:"preserved"`
}

var builtins = []Preset{
	{
		ID:            "consumer-16gb-128k",
		Name:          "Consumer 16GB 128K Local Engine",
		For:           "Local developers running 8B-class models at 128K context on a single 16GB GPU or unified-memory workstation",
		Problem:       "Stock local runners OOM or thrash host swap once prompt + KV cache crosses 32K tokens on 16GB VRAM",
		Today:         "Operators manually cap context at 8K-16K or fall back to slow CPU offload",
		BetterBecause: "Quantized FP8 paged KVMMU with cybernetic batch/KV-tier guardrails fits 128K context inside 16GB VRAM",
		Witness:       "fak engine selfcheck and 128K-context KV budget validation under 16GB VRAM",
	},
	{
		ID:            "airgapped-cyber-enclave",
		Name:          "Airgapped Cyber Enclave Engine",
		For:           "Regulated or classified environments requiring zero network egress, tenant isolation, and signed turn receipts",
		Problem:       "Standard inference servers permit telemetry egress, shared KV state across tenants, and unattested outputs",
		Today:         "Teams wrap external runtimes in brittle network namespaces without per-turn cryptographic receipts",
		BetterBecause: "Fail-closed cyber posture with all 4 locked floors (quarantine, zero_egress, tenant_isolation, signed_receipts)",
		Witness:       "Locked floor enforcement test (CodePolicyViolation on floor disable) and signed TurnReceipt digest",
	},
	{
		ID:            "cybernetic-autotune-lab",
		Name:          "Cybernetic Autotune Lab Engine",
		For:           "Inference researchers tuning speculative draft depth, batch size, and KV tier under closed-loop control",
		Problem:       "Static serving configs leave latency or throughput on the table as queue depth and KV pressure shift",
		Today:         "Manual parameter sweeps require server restarts and lack automatic regression rollback",
		BetterBecause: "Closed-loop PID cybernetics controller with bounded guardrails, hysteresis, cooldown, and regression rollback",
		Witness:       "Bounded ClampAction and RollbackOnRegression verification in offline selfcheck",
	},
	{
		ID:            "edge-embedded-robotics",
		Name:          "Edge Embedded Robotics Engine",
		For:           "On-device robotics and autonomous edge nodes with 8GB unified memory and strict 20ms latency SLOs",
		Problem:       "Cloud-sized serving stacks exceed embedded memory budgets and introduce unbounded tail latency",
		Today:         "Embedded teams strip down ad-hoc C++ runners without safety floors or deterministic telemetry",
		BetterBecause: "Compact 3B INT4 model, deterministic greedy/bounded decode, and locked zero_egress + quarantine floors",
		Witness:       "Offline selfcheck with 20ms latency SLO envelope and zero-egress floor verification",
	},
	{
		ID:            "agentic-tool-native",
		Name:          "Agentic Tool-Native Engine",
		For:           "Coding and tool-use agents executing multi-turn loops with shared system prompts and structured tool calls",
		Problem:       "Multi-turn agent loops re-prefill identical tool schemas and lose throughput to uncoordinated speculative decode",
		Today:         "Agents pay full prefill latency every turn and lack integrated cyber quarantine before tool dispatch",
		BetterBecause: "Radix prefix-reuse KVMMU, grammar-constrained tool decoding, and default_open cyber quarantine + signed receipts",
		Witness:       "Selfcheck NDJSON trace showing cyber.admitted, kv-radix reuse, and signed TurnReceipt",
	},
	{
		ID:            "multi-tenant-serving-fleet",
		Name:          "Multi-Tenant Serving Fleet Engine",
		For:           "Platform teams operating shared multi-GPU clusters across isolated tenants with SLA enforcement",
		Problem:       "Shared KV caches and unconstrained batching cause noisy-neighbor latency spikes and cross-tenant leakage",
		Today:         "Operators over-provision dedicated GPUs per tenant or run unisolated continuous batching",
		BetterBecause: "NVLink multi-GPU continuous batching paired with locked tenant_isolation, quarantine, and signed_receipts",
		Witness:       "Tenant-isolation admission check and multi-GPU fleet selfcheck receipt",
	},
}

// Builtins returns a sorted copy of all 6 built-in engine presets.
func Builtins() []Preset {
	out := append([]Preset(nil), builtins...)
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

// Find returns the built-in preset with the given ID, if it exists.
func Find(id string) (Preset, bool) {
	for _, p := range builtins {
		if p.ID == id {
			return p, true
		}
	}
	return Preset{}, false
}

// Validate checks that all presets have required metadata and build valid enginekit.Engines.
func Validate(presets []Preset) error {
	seen := make(map[string]bool, len(presets))
	for _, p := range presets {
		if p.ID == "" || p.Name == "" || p.For == "" || p.Problem == "" || p.Today == "" || p.BetterBecause == "" || p.Witness == "" {
			return fmt.Errorf("preset %q is incomplete", p.ID)
		}
		if seen[p.ID] {
			return fmt.Errorf("duplicate preset id %q", p.ID)
		}
		seen[p.ID] = true
		if _, err := p.BuildSpec("example.com/engine"); err != nil {
			return fmt.Errorf("preset %q failed BuildSpec: %w", p.ID, err)
		}
	}
	return nil
}

// BuildSpec constructs and validates the enginekit.Engine for this preset.
func (p Preset) BuildSpec(moduleName string) (enginekit.Engine, error) {
	if moduleName == "" {
		moduleName = "example.com/engine"
	}
	prov := enginekit.Provenance{
		Source:  moduleName,
		Version: enginekit.ContractVersion,
	}

	switch p.ID {
	case "consumer-16gb-128k":
		return enginekit.New(p.ID, "0.1.0").
			WithHardware(enginekit.HardwareTarget{
				Backend: "cuda",
				Device:  "consumer-16gb",
				VRAMGB:  16,
				Count:   1,
			}).
			WithModel(enginekit.ModelTarget{
				ID:            "qwen3.8-8b",
				Family:        "qwen3.8",
				Format:        "gguf",
				Quantization:  "q4_k_m",
				ContextWindow: 131072,
			}).
			WithUseCase(enginekit.UseCaseProfile{
				Audience:        "local-dev",
				UseCase:         "long-context-assistant",
				Workload:        "interactive",
				LatencySLOMs:    45,
				PrivacyBoundary: "local-only",
			}).
			WithCapabilities("cap.kv.paged", "cap.kv.fp8").
			WithComponent(enginekit.Component{
				ID:         "kv-paged-fp8",
				Plane:      enginekit.PlaneKVMMU,
				Requires:   []enginekit.Capability{"cap.kv.paged", "cap.kv.fp8"},
				Provides:   []enginekit.Capability{"cap.kv.reuse"},
				Config:     map[string]string{"tier": "fp8", "max_context": "131072"},
				Provenance: prov,
			}).
			WithComponent(enginekit.Component{
				ID:         "sched-interactive",
				Plane:      enginekit.PlaneScheduler,
				Requires:   []enginekit.Capability{"cap.kv.reuse"},
				Provenance: prov,
			}).
			WithComponent(enginekit.Component{
				ID:         "surface-openai",
				Plane:      enginekit.PlaneSurface,
				Provenance: prov,
			}).
			WithCybernetics(enginekit.CyberneticsPolicy{
				Enabled:   true,
				Mode:      "bounded-pid",
				Objective: "fit_16gb_128k",
				Guardrails: enginekit.ControlGuardrails{
					Enabled:              true,
					MinBatchSize:         1,
					MaxBatchSize:         4,
					MinDraftDepth:        0,
					MaxDraftDepth:        2,
					MinConcurrency:       1,
					MaxConcurrency:       2,
					AllowedKVTIers:       []string{"fp8", "int8"},
					CooldownSteps:        2,
					HysteresisPct:        5.0,
					RollbackOnRegression: true,
				},
			}).
			WithCyber(enginekit.CyberPolicy{
				Posture:           enginekit.CyberDefaultOpen,
				QuarantineEnabled: true,
			}).
			Build()

	case "airgapped-cyber-enclave":
		return enginekit.New(p.ID, "0.1.0").
			WithHardware(enginekit.HardwareTarget{
				Backend: "cuda",
				Device:  "enclave-gpu",
				VRAMGB:  48,
				Count:   1,
			}).
			WithModel(enginekit.ModelTarget{
				ID:            "qwen3.8-14b",
				Family:        "qwen3.8",
				Format:        "safetensors",
				Quantization:  "fp8",
				ContextWindow: 65536,
			}).
			WithUseCase(enginekit.UseCaseProfile{
				Audience:        "security-enclave",
				UseCase:         "airgapped-inference",
				Workload:        "regulated",
				LatencySLOMs:    80,
				PrivacyBoundary: "airgapped-zero-egress",
			}).
			WithCapabilities("cap.cyber.enclave").
			WithComponent(enginekit.Component{
				ID:         "cyber-enclave-gate",
				Plane:      enginekit.PlaneCyber,
				Requires:   []enginekit.Capability{"cap.cyber.enclave"},
				Provides:   []enginekit.Capability{"cap.cyber.attested"},
				Config:     map[string]string{"egress": "blocked"},
				Provenance: prov,
			}).
			WithComponent(enginekit.Component{
				ID:         "kv-tenant-isolated",
				Plane:      enginekit.PlaneKVMMU,
				Requires:   []enginekit.Capability{"cap.cyber.attested"},
				Provenance: prov,
			}).
			WithCybernetics(enginekit.CyberneticsPolicy{
				Enabled:   true,
				Mode:      "conservative",
				Objective: "deterministic_isolation",
				Guardrails: enginekit.ControlGuardrails{
					Enabled:              true,
					MinBatchSize:         1,
					MaxBatchSize:         8,
					MinDraftDepth:        0,
					MaxDraftDepth:        0,
					MinConcurrency:       1,
					MaxConcurrency:       4,
					AllowedKVTIers:       []string{"fp16"},
					CooldownSteps:        3,
					HysteresisPct:        10.0,
					RollbackOnRegression: true,
				},
			}).
			WithCyber(enginekit.CyberPolicy{
				Posture:           enginekit.CyberFailClosed,
				LockedFloors:      []string{"quarantine", "zero_egress", "tenant_isolation", "signed_receipts"},
				QuarantineEnabled: true,
				ZeroEgress:        true,
				TenantIsolation:   true,
				SignedReceipts:    true,
			}).
			Build()

	case "cybernetic-autotune-lab":
		return enginekit.New(p.ID, "0.1.0").
			WithHardware(enginekit.HardwareTarget{
				Backend: "cuda",
				Device:  "lab-workstation",
				VRAMGB:  32,
				Count:   1,
			}).
			WithModel(enginekit.ModelTarget{
				ID:            "qwen3.8-8b",
				Family:        "qwen3.8",
				Format:        "safetensors",
				Quantization:  "fp8",
				ContextWindow: 65536,
			}).
			WithUseCase(enginekit.UseCaseProfile{
				Audience:        "ml-systems-lab",
				UseCase:         "closed-loop-autotuning",
				Workload:        "sweep",
				LatencySLOMs:    30,
				PrivacyBoundary: "lab-local",
			}).
			WithCapabilities("cap.decode.speculative", "cap.kv.paged").
			WithComponent(enginekit.Component{
				ID:         "decode-speculative",
				Plane:      enginekit.PlaneDecoding,
				Requires:   []enginekit.Capability{"cap.decode.speculative"},
				Provides:   []enginekit.Capability{"cap.decode.telemetry"},
				Config:     map[string]string{"draft_policy": "adaptive"},
				Provenance: prov,
			}).
			WithComponent(enginekit.Component{
				ID:         "cybernetics-pid",
				Plane:      enginekit.PlaneCybernetics,
				Requires:   []enginekit.Capability{"cap.decode.telemetry", "cap.kv.paged"},
				Config:     map[string]string{"controller": "pid"},
				Provenance: prov,
			}).
			WithCybernetics(enginekit.CyberneticsPolicy{
				Enabled:   true,
				Mode:      "pid",
				Objective: "minimize_tau",
				Guardrails: enginekit.ControlGuardrails{
					Enabled:              true,
					MinBatchSize:         1,
					MaxBatchSize:         16,
					MinDraftDepth:        0,
					MaxDraftDepth:        6,
					MinConcurrency:       1,
					MaxConcurrency:       8,
					AllowedKVTIers:       []string{"fp8", "fp16"},
					CooldownSteps:        2,
					HysteresisPct:        5.0,
					RollbackOnRegression: true,
				},
			}).
			WithCyber(enginekit.CyberPolicy{
				Posture:           enginekit.CyberDefaultOpen,
				LockedFloors:      []string{"quarantine"},
				QuarantineEnabled: true,
			}).
			Build()

	case "edge-embedded-robotics":
		return enginekit.New(p.ID, "0.1.0").
			WithHardware(enginekit.HardwareTarget{
				Backend: "arm64-npu",
				Device:  "edge-robotics-8gb",
				VRAMGB:  8,
				Count:   1,
			}).
			WithModel(enginekit.ModelTarget{
				ID:            "qwen3.8-3b",
				Family:        "qwen3.8",
				Format:        "gguf",
				Quantization:  "q4_0",
				ContextWindow: 16384,
			}).
			WithUseCase(enginekit.UseCaseProfile{
				Audience:        "robotics-edge",
				UseCase:         "on-device-control",
				Workload:        "realtime",
				LatencySLOMs:    20,
				PrivacyBoundary: "device-only",
			}).
			WithCapabilities("cap.hardware.lowmem").
			WithComponent(enginekit.Component{
				ID:         "hw-edge-npu",
				Plane:      enginekit.PlaneHardware,
				Requires:   []enginekit.Capability{"cap.hardware.lowmem"},
				Provides:   []enginekit.Capability{"cap.model.int4"},
				Provenance: prov,
			}).
			WithComponent(enginekit.Component{
				ID:         "model-compact-3b",
				Plane:      enginekit.PlaneModel,
				Requires:   []enginekit.Capability{"cap.model.int4"},
				Provenance: prov,
			}).
			WithCybernetics(enginekit.CyberneticsPolicy{
				Enabled:   true,
				Mode:      "realtime-bound",
				Objective: "bound_ttft",
				Guardrails: enginekit.ControlGuardrails{
					Enabled:              true,
					MinBatchSize:         1,
					MaxBatchSize:         2,
					MinDraftDepth:        0,
					MaxDraftDepth:        2,
					MinConcurrency:       1,
					MaxConcurrency:       1,
					AllowedKVTIers:       []string{"int8"},
					CooldownSteps:        1,
					HysteresisPct:        3.0,
					RollbackOnRegression: true,
				},
			}).
			WithCyber(enginekit.CyberPolicy{
				Posture:           enginekit.CyberFailClosed,
				LockedFloors:      []string{"quarantine", "zero_egress"},
				QuarantineEnabled: true,
				ZeroEgress:        true,
			}).
			Build()

	case "agentic-tool-native":
		return enginekit.New(p.ID, "0.1.0").
			WithHardware(enginekit.HardwareTarget{
				Backend: "cuda",
				Device:  "workstation-24gb",
				VRAMGB:  24,
				Count:   1,
			}).
			WithModel(enginekit.ModelTarget{
				ID:            "qwen3.8-14b",
				Family:        "qwen3.8",
				Format:        "gguf",
				Quantization:  "q4_k_m",
				ContextWindow: 65536,
			}).
			WithUseCase(enginekit.UseCaseProfile{
				Audience:        "coding-agents",
				UseCase:         "multi-turn-tool-loop",
				Workload:        "agentic",
				LatencySLOMs:    40,
				PrivacyBoundary: "workspace-scoped",
			}).
			WithCapabilities("cap.kv.paged", "cap.decode.grammar").
			WithComponent(enginekit.Component{
				ID:         "kv-radix-prefix",
				Plane:      enginekit.PlaneKVMMU,
				Requires:   []enginekit.Capability{"cap.kv.paged"},
				Provides:   []enginekit.Capability{"cap.kv.prefix_reuse"},
				Provenance: prov,
			}).
			WithComponent(enginekit.Component{
				ID:         "decode-tool-grammar",
				Plane:      enginekit.PlaneDecoding,
				Requires:   []enginekit.Capability{"cap.decode.grammar", "cap.kv.prefix_reuse"},
				Provenance: prov,
			}).
			WithCybernetics(enginekit.CyberneticsPolicy{
				Enabled:   true,
				Mode:      "agentic-turn",
				Objective: "minimize_ttft",
				Guardrails: enginekit.ControlGuardrails{
					Enabled:              true,
					MinBatchSize:         1,
					MaxBatchSize:         8,
					MinDraftDepth:        0,
					MaxDraftDepth:        4,
					MinConcurrency:       1,
					MaxConcurrency:       4,
					AllowedKVTIers:       []string{"fp8", "fp16"},
					CooldownSteps:        2,
					HysteresisPct:        5.0,
					RollbackOnRegression: true,
				},
			}).
			WithCyber(enginekit.CyberPolicy{
				Posture:           enginekit.CyberDefaultOpen,
				LockedFloors:      []string{"quarantine", "signed_receipts"},
				QuarantineEnabled: true,
				SignedReceipts:    true,
			}).
			Build()

	case "multi-tenant-serving-fleet":
		return enginekit.New(p.ID, "0.1.0").
			WithHardware(enginekit.HardwareTarget{
				Backend:      "cuda",
				Device:       "h100-sxm",
				VRAMGB:       80,
				Count:        4,
				Interconnect: "nvlink",
			}).
			WithModel(enginekit.ModelTarget{
				ID:            "qwen3.8-32b",
				Family:        "qwen3.8",
				Format:        "safetensors",
				Quantization:  "fp8",
				ContextWindow: 131072,
			}).
			WithUseCase(enginekit.UseCaseProfile{
				Audience:        "platform-fleet",
				UseCase:         "multi-tenant-serving",
				Workload:        "high-throughput",
				LatencySLOMs:    60,
				PrivacyBoundary: "tenant-isolated",
			}).
			WithCapabilities("cap.sched.continuous", "cap.cyber.tenant_isolation").
			WithComponent(enginekit.Component{
				ID:         "sched-continuous-batch",
				Plane:      enginekit.PlaneScheduler,
				Requires:   []enginekit.Capability{"cap.sched.continuous"},
				Provides:   []enginekit.Capability{"cap.sched.fair"},
				Provenance: prov,
			}).
			WithComponent(enginekit.Component{
				ID:         "cyber-tenant-guard",
				Plane:      enginekit.PlaneCyber,
				Requires:   []enginekit.Capability{"cap.cyber.tenant_isolation", "cap.sched.fair"},
				Provenance: prov,
			}).
			WithCybernetics(enginekit.CyberneticsPolicy{
				Enabled:   true,
				Mode:      "fleet-slo",
				Objective: "maximize_goodput",
				Guardrails: enginekit.ControlGuardrails{
					Enabled:              true,
					MinBatchSize:         1,
					MaxBatchSize:         32,
					MinDraftDepth:        0,
					MaxDraftDepth:        4,
					MinConcurrency:       1,
					MaxConcurrency:       64,
					AllowedKVTIers:       []string{"fp8", "fp16"},
					CooldownSteps:        3,
					HysteresisPct:        5.0,
					RollbackOnRegression: true,
				},
			}).
			WithCyber(enginekit.CyberPolicy{
				Posture:           enginekit.CyberDefaultOpen,
				LockedFloors:      []string{"quarantine", "tenant_isolation", "signed_receipts"},
				QuarantineEnabled: true,
				TenantIsolation:   true,
				SignedReceipts:    true,
			}).
			Build()

	default:
		return enginekit.Engine{}, fmt.Errorf("unknown engine preset %q", p.ID)
	}
}

// Init scaffolds a preset pack into dir, writing engine.pack.json and README.md
// while preserving any existing files.
func Init(id, dir string) (InitResult, error) {
	p, ok := Find(id)
	if !ok {
		return InitResult{}, fmt.Errorf("unknown engine preset %q", id)
	}
	if dir == "" {
		return InitResult{}, errors.New("--dir is required")
	}
	eng, err := p.BuildSpec("example.com/engine")
	if err != nil {
		return InitResult{}, err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return InitResult{}, err
	}
	pack := Pack{
		Schema:        Schema,
		PresetID:      p.ID,
		Name:          p.Name,
		SpecDigest:    eng.SpecDigest(),
		Spec:          eng.Spec(),
		For:           p.For,
		Problem:       p.Problem,
		Today:         p.Today,
		BetterBecause: p.BetterBecause,
		Witness:       p.Witness,
		Upgrade:       "fak engine gallery init --id " + p.ID + " --dir .",
	}
	packBytes, err := json.MarshalIndent(pack, "", "  ")
	if err != nil {
		return InitResult{}, err
	}
	packBytes = append(packBytes, '\n')
	readme := renderREADME(p, eng)

	result := InitResult{Directory: dir, Preset: p.ID}
	for _, f := range []struct {
		name string
		body []byte
	}{
		{"engine.pack.json", packBytes},
		{"README.md", []byte(readme)},
	} {
		path := filepath.Join(dir, f.name)
		if _, err := os.Stat(path); err == nil {
			result.Preserved = append(result.Preserved, f.name)
			continue
		} else if !os.IsNotExist(err) {
			return result, err
		}
		if err := os.WriteFile(path, f.body, 0o644); err != nil {
			return result, err
		}
		result.Created = append(result.Created, f.name)
	}
	return result, nil
}

func renderREADME(p Preset, eng enginekit.Engine) string {
	spec := eng.Spec()
	return fmt.Sprintf(`# %s

- **Preset ID:** `+"`%s`"+`
- **Spec Digest:** `+"`%s`"+`
- **Hardware:** `+"`%s/%s`"+` (%d GB VRAM x %d)
- **Model:** `+"`%s`"+` (%s, %d ctx)
- **Cyber Posture:** `+"`%s`"+`

## Why this preset exists

- **For:** %s
- **Problem:** %s
- **Today:** %s
- **Better because:** %s
- **Witness:** %s

## Next

Scaffold a standalone Go engine module from this preset:

`+"```bash"+`
fak engine init --dir ./my-engine --module example.com/my-engine --preset %s
`+"```"+`
`, p.Name, p.ID, eng.SpecDigest(), spec.Hardware.Backend, spec.Hardware.Device, spec.Hardware.VRAMGB, spec.Hardware.Count, spec.Model.ID, spec.Model.Quantization, spec.Model.ContextWindow, spec.Cyber.Posture, p.For, p.Problem, p.Today, p.BetterBecause, p.Witness, p.ID)
}
