package debtlane

import (
	"os"
	"path/filepath"
	"testing"
)

func TestModelHardcodingWordBoundaryPrecisionAndWireModules(t *testing.T) {
	t.Run("coherence and substring false positives are ignored", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "internal", "gateway")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		src := `package gateway

const (
	coherenceHeader = "x-fak-harness-coherence"
	COHERENCE_BUS   = "coherence_bus"
	metricName      = "aglmetric_total"
)

type CoherenceBus struct {
	coherentState bool
}

func NewHarnessCoherence() *CoherenceBus {
	return &CoherenceBus{coherentState: true}
}
`
		if err := os.WriteFile(filepath.Join(dir, "harness_coherence.go"), []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		ev := inspectUnitEvidence(dir, "gateway", nil, nil, nil, nil, nil)
		if ev.ModelHardcodingCount != 0 || ev.HasModelHardcoding {
			t.Fatalf("ModelHardcodingCount=%d HasModelHardcoding=%v, want 0/false (issues=%v)", ev.ModelHardcodingCount, ev.HasModelHardcoding, ev.ModularityIssues)
		}
	})

	t.Run("true model family tokens still match across word and camel boundaries", func(t *testing.T) {
		cases := []struct {
			raw  string
			kw   string
			want bool
		}{
			{"cohere", "cohere", true},
			{"cohere_v2", "cohere", true},
			{"CohereClient", "cohere", true},
			{"myCohere", "cohere", true},
			{"APICohereAdapter", "cohere", true},
			{"coherence check for cohere", "cohere", true},
			{"coherence", "cohere", false},
			{"CoherenceBus", "cohere", false},
			{"COHERENCE_BUS", "cohere", false},
			{"coherent", "cohere", false},
			{"DeepSeekConfig", "deepseek", true},
			{"MCPDeepSeekClient", "deepseek", true},
			{"deepseek-v4-pro", "deepseek", true},
			{"GLMConfig", "glm", true},
			{"aglmetric", "glm", false},
			{"qwen38:27b", "qwen", true},
			{"FormatQwenToolCall", "qwen", true},
			{"mistral-large", "mistral", true},
			{"FalconModel", "falcon", true},
			{"LlamaConfig", "llama", true},
		}
		for _, tc := range cases {
			if got := containsModelFamilyToken(tc.raw, tc.kw); got != tc.want {
				t.Errorf("containsModelFamilyToken(%q, %q) = %v, want %v", tc.raw, tc.kw, got, tc.want)
			}
		}
	})

	t.Run("dedicated model wire files are accepted while general files still flag coupling", func(t *testing.T) {
		wireOnlyDir := filepath.Join(t.TempDir(), "internal", "gateway")
		if err := os.MkdirAll(wireOnlyDir, 0o755); err != nil {
			t.Fatal(err)
		}
		wireSrc := `package gateway

const DeepSeekPricingSource = "deepseek-v4-pro"
`
		if err := os.WriteFile(filepath.Join(wireOnlyDir, "deepseek_pricing.go"), []byte(wireSrc), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(wireOnlyDir, "qwen_chatml.go"), []byte("package gateway\n\nconst qwenTag = \"qwen\"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		evWireOnly := inspectUnitEvidence(wireOnlyDir, "gateway", nil, nil, nil, nil, nil)
		if evWireOnly.ModelHardcodingCount != 0 || evWireOnly.HasModelHardcoding {
			t.Fatalf("wire-only modules flagged ModelHardcodingCount=%d (%v), want 0", evWireOnly.ModelHardcodingCount, evWireOnly.ModularityIssues)
		}

		if err := os.WriteFile(filepath.Join(wireOnlyDir, "router.go"), []byte("package gateway\n\nconst defaultRoute = \"mistral-large\"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		evMixed := inspectUnitEvidence(wireOnlyDir, "gateway", nil, nil, nil, nil, nil)
		if evMixed.ModelHardcodingCount != 1 || !evMixed.HasModelHardcoding {
			t.Fatalf("general file router.go got ModelHardcodingCount=%d HasModelHardcoding=%v, want 1/true", evMixed.ModelHardcodingCount, evMixed.HasModelHardcoding)
		}
	})
}
