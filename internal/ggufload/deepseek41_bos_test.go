package ggufload

import "testing"

// A deepseek41 GGUF carries its tokenizer's BOS id into the config so a raw
// completion can start with it; an undeclared BOS stays nil.
// fak-test:runtime fast est=10ms
func TestDeepSeek41GGUFCarriesBOSTokenID(t *testing.T) {
	for _, tc := range []struct {
		name       string
		declareBOS bool
		addBOS     *bool
	}{
		{name: "undeclared"},
		{name: "explicit_false", declareBOS: true, addBOS: boolPtr(false)},
		{name: "explicit_true", declareBOS: true, addBOS: boolPtr(true)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &File{Metadata: ds41Meta("deepseek41")}
			if tc.declareBOS {
				f.Metadata["tokenizer.ggml.bos_token_id"] = Value{Type: TypeUint32, Value: uint32(0)}
			}
			if tc.addBOS != nil {
				f.Metadata["tokenizer.ggml.add_bos_token"] = Value{Type: TypeBool, Value: *tc.addBOS}
			}
			cfg, err := f.Config()
			if err != nil {
				t.Fatalf("Config: %v", err)
			}
			if tc.declareBOS && (cfg.BOSTokenID == nil || *cfg.BOSTokenID != 0) {
				t.Fatalf("BOSTokenID = %v, want 0", cfg.BOSTokenID)
			}
			if !tc.declareBOS && cfg.BOSTokenID != nil {
				t.Fatalf("undeclared BOS became %d", *cfg.BOSTokenID)
			}
			if (cfg.AddBOSToken == nil) != (tc.addBOS == nil) || cfg.AddBOSToken != nil && *cfg.AddBOSToken != *tc.addBOS {
				t.Fatalf("AddBOSToken = %v, want %v", cfg.AddBOSToken, tc.addBOS)
			}
		})
	}
}

func boolPtr(v bool) *bool { return &v }
