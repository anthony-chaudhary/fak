package model

import "testing"

func TestGLMRetainsMtpHeadWhenRetainMTPSet(t *testing.T) {
	glmCfg := Config{ModelType: "glm_moe_dsa", Architectures: []string{"GlmMoeDsaForCausalLM"}}

	defer func() { RetainMTP = false }()
	RetainMTP = true

	for _, name := range []string{"mtp.0.embed.weight", "mtp.head.weight"} {
		if skipLoadTensor(glmCfg, name) {
			t.Fatalf("RetainMTP=on: skipLoadTensor(%q)=true, want false (MTP retained)", name)
		}
		if got, keep := quantSourceTensorName(glmCfg, name); !keep || got != name {
			t.Fatalf("RetainMTP=on: quantSourceTensorName(%q)=(%q,%v), want kept unchanged", name, got, keep)
		}
	}

	for _, name := range []string{"model.visual.encoder.weight"} {
		if !skipLoadTensor(glmCfg, name) {
			t.Fatalf("RetainMTP=on: skipLoadTensor(%q)=false, want true (vision always dropped)", name)
		}
		if got, keep := quantSourceTensorName(glmCfg, name); keep || got != "" {
			t.Fatalf("RetainMTP=on: quantSourceTensorName(%q)=(%q,%v), want dropped", name, got, keep)
		}
	}

	for _, name := range []string{
		"model.embed_tokens.weight",
		"model.layers.0.self_attn.q_proj.weight",
	} {
		if skipLoadTensor(glmCfg, name) {
			t.Fatalf("RetainMTP=on: skipLoadTensor(%q)=true, want false (kept tensor)", name)
		}
	}

	RetainMTP = false
	if !skipLoadTensor(glmCfg, "mtp.0.embed.weight") {
		t.Fatalf("RetainMTP=off: skipLoadTensor(mtp.*)=false, want true (drop restored)")
	}
	if got, keep := quantSourceTensorName(glmCfg, "mtp.0.embed.weight"); keep || got != "" {
		t.Fatalf("RetainMTP=off: quantSourceTensorName(mtp.*)=(%q,%v), want dropped", got, keep)
	}
}
