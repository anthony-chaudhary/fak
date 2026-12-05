package model

import "testing"

func TestDeepSeek41IsDeepSeekV41(t *testing.T) {
	ds41 := Config{ModelType: "deepseek41"}
	if !ds41.IsDeepSeekV41() {
		t.Fatalf("Config{ModelType: %q}.IsDeepSeekV41() = false, want true — without it kv.go falls through to the GLM-DSA MLA forward and panics on the [512,5120] attn_kv tensor", ds41.ModelType)
	}
	if got := (Config{ModelType: "llama"}).IsDeepSeekV41(); got {
		t.Errorf("Config{ModelType: %q}.IsDeepSeekV41() = true, want false (negative control)", "llama")
	}
}

func TestDeepSeek41DoesNotUseMLAMoELayout(t *testing.T) {
	ds41 := Config{ModelType: "deepseek41"}
	if ds41.usesMLAMoELayout() {
		t.Fatalf("Config{ModelType: %q}.usesMLAMoELayout() = true, want false — V4.1 is a NON-MLA attention (wkv -> head_dim, kv_norm, partial rope); the MLA path would request a 576-wide kv_a_proj_with_mqa from the [512,5120] attn_kv tensor", ds41.ModelType)
	}
	if !(Config{ModelType: "deepseek2"}).usesMLAMoELayout() {
		t.Errorf("Config{ModelType: %q}.usesMLAMoELayout() = false, want true (deepseek2 regression)", "deepseek2")
	}
	if got := (Config{ModelType: "llama"}).usesMLAMoELayout(); got {
		t.Errorf("Config{ModelType: %q}.usesMLAMoELayout() = true, want false (dense-MHA negative control)", "llama")
	}
}

func TestDeepSeek41RefusalKeepsSafetensorsIdentityFailClosed(t *testing.T) {
	if err := refuseDeepSeekV41Native(Config{ModelType: "deepseek_v41"}); err == nil {
		t.Fatal("refuseDeepSeekV41Native(deepseek_v41) = nil, want the typed ErrV41NativeUnsupported (safetensors fail-closed gate)")
	}
	if err := refuseDeepSeekV41Native(Config{ModelType: "deepseek_v41_text"}); err == nil {
		t.Fatal("refuseDeepSeekV41Native(deepseek_v41_text) = nil, want the typed ErrV41NativeUnsupported")
	}
	if err := refuseDeepSeekV41Native(Config{ModelType: "llama"}); err != nil {
		t.Fatalf("refuseDeepSeekV41Native(llama) = %v, want nil", err)
	}
	if err := refuseDeepSeekV41Native(Config{ModelType: "deepseek41"}); err != nil {
		t.Fatalf("refuseDeepSeekV41Native(deepseek41) = %v, want nil — the GGUF identity routes to the native non-MLA forwardV41 path, whose v41ForwardAdmitted ladder is the fail-closed gate; refusing it here would block the staged vcruz GGUF at the load seam", err)
	}
}

func TestDeepSeek41GGUFIdentityAdmittedToNativeLoad(t *testing.T) {
	gguf := Config{ModelType: "deepseek41"}
	if err := refuseDeepSeekV41Native(gguf); err != nil {
		t.Fatalf("refuseDeepSeekV41Native(deepseek41) = %v, want nil — the GGUF identity must be admitted past the load seam (newModel/NewFromF32Tensors) to the native non-MLA forwardV41 path", err)
	}
	if err := refuseDeepSeekV41Native(Config{ModelType: "deepseek_v41"}); err == nil {
		t.Fatal("refuseDeepSeekV41Native(deepseek_v41) = nil at the load seam, want refused — the carve-out must not admit the safetensors identity")
	}
}
