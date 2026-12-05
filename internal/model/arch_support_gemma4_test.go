package model

import (
	"errors"
	"strings"
	"testing"
)

func TestResidentQuantHeterogeneousGeometryRefusesByName(t *testing.T) {
	cases := []struct {
		name          string
		modelType     string
		wantNoForward bool
	}{
		{"unknown-heterogeneous-arch", "multiregime", true},
		{"gemma4-reaching-the-generic-band", "gemma4", true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Config{
				ModelType:       tc.modelType,
				HeadDim:         256,
				HeadDimPerLayer: []int{128, 256, 128, 256},
				QKNorm:          true,
			}
			s := &Session{M: &Model{Cfg: cfg}, Q4K: true}

			err := s.residentQuantForwardUnsupported()
			if err == nil {
				t.Fatal("resident Q4_K heterogeneous-geometry session must refuse by name, got nil")
			}
			var rqe *ResidentQuantUnsupportedError
			if !errors.As(err, &rqe) {
				t.Fatalf("want *ResidentQuantUnsupportedError, got %T: %v", err, err)
			}
			if rqe.Format != "Q4_K" {
				t.Errorf("Format = %q, want Q4_K", rqe.Format)
			}
			if !strings.Contains(rqe.Arch, tc.modelType) {
				t.Errorf("Arch = %q, want it to name %q", rqe.Arch, tc.modelType)
			}
			if !strings.Contains(rqe.Error(), "#4274") {
				t.Errorf("Error() = %q, want it to cite issue #4274", rqe.Error())
			}
			if tc.wantNoForward && !strings.Contains(rqe.Error(), "No dedicated forward is wired") {
				t.Errorf("Error() = %q, want it to say no dedicated forward is wired for this geometry", rqe.Error())
			}

			func() {
				defer func() {
					r := recover()
					if r == nil {
						t.Fatal("requireResidentQuantForwardSupported must panic for a heterogeneous resident-quant geometry")
					}
					if _, ok := r.(*ResidentQuantUnsupportedError); !ok {
						t.Fatalf("panic value = %T, want *ResidentQuantUnsupportedError", r)
					}
				}()
				s.requireResidentQuantForwardSupported()
			}()
		})
	}
}

func TestGemma4UnwiredSessionModeRefusesByName(t *testing.T) {
	cfg := Config{ModelType: "gemma4", HeadDim: 256, HeadDimPerLayer: []int{128, 256}, QKNorm: true}
	cases := map[string]struct {
		mutate   func(*Session)
		wantMode string
	}{
		"metal":             {func(s *Session) { s.Metal = true }, "Metal prefill"},
		"metal-q4k":         {func(s *Session) { s.MetalQ4K = true }, "Metal Q4_K prefill"},
		"dynamic-precision": {func(s *Session) { s.PrecisionPolicy = &DynamicPrecisionPolicy{} }, "dynamic whole-token precision"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			s := &Session{M: &Model{Cfg: cfg}, Quant: true}
			tc.mutate(s)
			if s.gemma4SessionModeWired() {
				t.Fatalf("%s session must not report the gemma4 bridge as wired", name)
			}
			defer func() {
				r := recover()
				if r == nil {
					t.Fatalf("gemma4 %s session must fail closed, got no panic", name)
				}
				rqe, ok := r.(*ResidentQuantUnsupportedError)
				if !ok {
					t.Fatalf("panic value = %T, want *ResidentQuantUnsupportedError", r)
				}
				if rqe.Mode != tc.wantMode {
					t.Errorf("Mode = %q, want %q", rqe.Mode, tc.wantMode)
				}
				if rqe.Format != "Q8_0" {
					t.Errorf("Format = %q, want Q8_0", rqe.Format)
				}
				if !strings.Contains(rqe.Error(), tc.wantMode) || !strings.Contains(rqe.Error(), "#5495") {
					t.Errorf("Error() = %q, want it to name the mode and cite issue #5495", rqe.Error())
				}
			}()
			s.requireGemma4Session()
		})
	}

	for name, s := range map[string]*Session{
		"f32":  {M: &Model{Cfg: cfg}},
		"q8":   {M: &Model{Cfg: cfg}, Quant: true},
		"q4":   {M: &Model{Cfg: cfg}, Q4: true},
		"q4k":  {M: &Model{Cfg: cfg}, Q4K: true},
		"gptq": {M: &Model{Cfg: cfg}, GPTQ: true},
	} {
		if !s.gemma4SessionModeWired() {
			t.Errorf("host resident gemma4 %s session must be wired", name)
		}
		s.requireGemma4Session() // must not panic
	}
}

func TestResidentQuantUniformGeometryNotRefused(t *testing.T) {
	uniform := Config{ModelType: "qwen2", HeadDim: 128, QKNorm: true}
	for name, s := range map[string]*Session{
		"q4k":  {M: &Model{Cfg: uniform}, Q4K: true},
		"q4":   {M: &Model{Cfg: uniform}, Q4: true},
		"q8":   {M: &Model{Cfg: uniform}, Quant: true},
		"gptq": {M: &Model{Cfg: uniform}, GPTQ: true},
		"f32":  {M: &Model{Cfg: uniform}},
	} {
		if err := s.residentQuantForwardUnsupported(); err != nil {
			t.Errorf("uniform-geometry %s session must not be refused, got %v", name, err)
		}
	}

	homog := Config{ModelType: "qwen2", HeadDim: 128, HeadDimPerLayer: []int{128, 128}, QKNorm: true}
	if err := (&Session{M: &Model{Cfg: homog}, Q4K: true}).residentQuantForwardUnsupported(); err != nil {
		t.Errorf("homogeneous per-layer head_dim must not be refused, got %v", err)
	}

	gemma4f32 := Config{ModelType: "gemma4", HeadDim: 256, HeadDimPerLayer: []int{128, 256}, QKNorm: true}
	if err := (&Session{M: &Model{Cfg: gemma4f32}}).residentQuantForwardUnsupported(); err != nil {
		t.Errorf("f32 gemma4 session must not be refused (dedicated forward), got %v", err)
	}
}

func TestHeterogeneousHeadDim(t *testing.T) {
	cases := []struct {
		name string
		cfg  Config
		want bool
	}{
		{"none", Config{HeadDim: 128}, false},
		{"homogeneous", Config{HeadDim: 128, HeadDimPerLayer: []int{128, 128, 128}}, false},
		{"gemma4-local-global", Config{HeadDim: 256, HeadDimPerLayer: []int{128, 256}}, true},
		{"zero-padded-uniform", Config{HeadDim: 128, HeadDimPerLayer: []int{0, 128}}, false},
	}
	for _, tc := range cases {
		if got := tc.cfg.heterogeneousHeadDim(); got != tc.want {
			t.Errorf("%s: heterogeneousHeadDim() = %v, want %v", tc.name, got, tc.want)
		}
	}
}
