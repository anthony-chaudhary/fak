package ggufload

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestInkling2SlabManifestRoundTripAndValidation(t *testing.T) {
	dir := t.TempDir()
	ggufPath := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(ggufPath, []byte("GGUF-test-payload-12345"), 0o600); err != nil {
		t.Fatal(err)
	}
	sz, mt, sum, err := inkling2GGUFIdentity(ggufPath)
	if err != nil {
		t.Fatal(err)
	}
	m := &Inkling2SlabManifest{
		Version:            Inkling2SlabLayoutVersion,
		GGUFPath:           ggufPath,
		GGUFSize:           sz,
		GGUFMtimeUnixNano:  mt,
		GGUFIdentitySHA256: sum,
		Arch:               "inkling2_loop",
		HP:                 model.Inkling2LoopHParams{Layers: 2, CoreStart: 0, CoreEnd: 1},
		SlabBytes:          2097152,
		Float32ArenaBytes:  []byte{0, 0, 0xc0, 0x3f, 0, 0, 0x20, 0xc0},
		HostVecs:           []Inkling2SlabHostVec{{Role: "tok_norm", Layer: -1, Offset: 0, Len: 2}},
	}
	var buf bytes.Buffer
	if err := m.Encode(&buf); err != nil {
		t.Fatal(err)
	}
	got, err := DecodeInkling2SlabManifest(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if err := ValidateInkling2SlabManifest(got, ggufPath); err != nil {
		t.Fatalf("valid manifest rejected: %v", err)
	}

	got.Version = 999
	if err := ValidateInkling2SlabManifest(got, ggufPath); err == nil {
		t.Fatal("expected layout version mismatch error")
	}
	got.Version = Inkling2SlabLayoutVersion

	if err := os.WriteFile(ggufPath, []byte("GGUF-mutated-payload-99999"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := ValidateInkling2SlabManifest(got, ggufPath); err == nil {
		t.Fatal("expected GGUF identity mismatch error")
	}
}
