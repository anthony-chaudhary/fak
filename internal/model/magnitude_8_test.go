package model

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestMagnitude8CompiledProgramStoreHitAndRecompileOnDamage(t *testing.T) {
	dir := t.TempDir()
	store, err := NewCompiledProgramStore(dir)
	if err != nil {
		t.Fatalf("NewCompiledProgramStore: %v", err)
	}

	compiles := 0
	err = store.RegisterFormer("cuda-nvrtc", func(_ context.Context, key ProgramKey) ([]byte, error) {
		compiles++
		return []byte("compiled:" + key.SourceText), nil
	})
	if err != nil {
		t.Fatalf("RegisterFormer: %v", err)
	}

	key := ProgramKey{
		Toolchain:  "cuda-nvrtc",
		SourceText: "__global__ void k() {}",
		Entries:    []string{"k"},
	}

	art1, hit1, err := store.GetOrCompile(context.Background(), key)
	if err != nil {
		t.Fatalf("first GetOrCompile: %v", err)
	}
	if hit1 || compiles != 1 {
		t.Fatalf("expected cache miss and 1 compile, got hit=%v compiles=%d", hit1, compiles)
	}

	art2, hit2, err := store.GetOrCompile(context.Background(), key)
	if err != nil {
		t.Fatalf("second GetOrCompile: %v", err)
	}
	if !hit2 || compiles != 1 {
		t.Fatalf("expected cache hit and still 1 compile, got hit=%v compiles=%d", hit2, compiles)
	}
	if !bytes.Equal(art1.Binary, art2.Binary) || art1.Digest != art2.Digest {
		t.Fatalf("cached artifact mismatch")
	}

	// Corrupt the persisted artifact on disk; store must reject it and recompile.
	artifactPath := filepath.Join(dir, key.CacheKey()+".json")
	if err := os.WriteFile(artifactPath, []byte(`{"key":"`+key.CacheKey()+`","toolchain":"cuda-nvrtc","digest":"deadbeef","binary":"YmFk"}`), 0o644); err != nil {
		t.Fatalf("corrupt artifact: %v", err)
	}

	art3, hit3, err := store.GetOrCompile(context.Background(), key)
	if err != nil {
		t.Fatalf("third GetOrCompile after damage: %v", err)
	}
	if hit3 || compiles != 2 {
		t.Fatalf("expected recompile on damaged artifact, got hit=%v compiles=%d", hit3, compiles)
	}
	if !bytes.Equal(art3.Binary, art1.Binary) {
		t.Fatalf("recompiled binary mismatch: got %q, want %q", art3.Binary, art1.Binary)
	}
}

func TestMagnitude8OneFormerPerToolchainAndDistinctKeys(t *testing.T) {
	store, err := NewCompiledProgramStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewCompiledProgramStore: %v", err)
	}
	if err := store.RegisterFormer("metal", func(context.Context, ProgramKey) ([]byte, error) { return []byte("a"), nil }); err != nil {
		t.Fatalf("RegisterFormer: %v", err)
	}
	if err := store.RegisterFormer("metal", func(context.Context, ProgramKey) ([]byte, error) { return []byte("b"), nil }); err == nil {
		t.Fatalf("expected duplicate former registration to fail")
	}

	k1 := ProgramKey{Toolchain: "metal", SourceText: "fn", Entries: []string{"e1"}}
	k2 := ProgramKey{Toolchain: "metal", SourceText: "fn", Entries: []string{"e2"}}
	if k1.CacheKey() == k2.CacheKey() {
		t.Fatalf("expected distinct cache keys for distinct entries")
	}
}
