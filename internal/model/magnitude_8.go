package model

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
)

// ProgramKey identifies a compiled program artifact by toolchain, source text, and entry points.
type ProgramKey struct {
	Toolchain  string
	SourceText string
	Entries    []string
}

// CacheKey returns the deterministic SHA-256 hex digest for the program key.
func (k ProgramKey) CacheKey() string {
	h := sha256.New()
	writeLenPrefixed(h, k.Toolchain)
	writeLenPrefixed(h, k.SourceText)
	var countBuf [4]byte
	binary.LittleEndian.PutUint32(countBuf[:], uint32(len(k.Entries)))
	h.Write(countBuf[:])
	for _, entry := range k.Entries {
		writeLenPrefixed(h, entry)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func writeLenPrefixed(h interface{ Write([]byte) (int, error) }, s string) {
	var lenBuf [4]byte
	binary.LittleEndian.PutUint32(lenBuf[:], uint32(len(s)))
	_, _ = h.Write(lenBuf[:])
	_, _ = h.Write([]byte(s))
}

// ProgramFormer compiles a ProgramKey into a binary artifact for a registered toolchain.
type ProgramFormer func(ctx context.Context, key ProgramKey) ([]byte, error)

// CompiledArtifact holds a digest-verified compiled program binary.
type CompiledArtifact struct {
	Key       string
	Toolchain string
	Binary    []byte
	Digest    string
}

type storedArtifactEnvelope struct {
	Key       string `json:"key"`
	Toolchain string `json:"toolchain"`
	Digest    string `json:"digest"`
	Binary    []byte `json:"binary"`
}

// CompiledProgramStore persists compiled program artifacts on disk and verifies their SHA-256 digests before use.
type CompiledProgramStore struct {
	dir     string
	mu      sync.Mutex
	formers map[string]ProgramFormer
}

// NewCompiledProgramStore creates or opens a persistent compiled-program store at dir.
func NewCompiledProgramStore(dir string) (*CompiledProgramStore, error) {
	if dir == "" {
		return nil, errors.New("compiled program store directory must be non-empty")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("create compiled program store dir: %w", err)
	}
	return &CompiledProgramStore{
		dir:     dir,
		formers: make(map[string]ProgramFormer),
	}, nil
}

// RegisterFormer registers a single program former for the given toolchain.
func (s *CompiledProgramStore) RegisterFormer(toolchain string, former ProgramFormer) error {
	if toolchain == "" {
		return errors.New("toolchain must be non-empty")
	}
	if former == nil {
		return errors.New("program former must be non-nil")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, exists := s.formers[toolchain]; exists {
		return fmt.Errorf("former already registered for toolchain %q", toolchain)
	}
	s.formers[toolchain] = former
	return nil
}

// GetOrCompile loads a digest-verified artifact from disk or invokes the toolchain's former and persists it.
// Damaged or digest-mismatched artifacts are never returned and trigger a recompile.
func (s *CompiledProgramStore) GetOrCompile(ctx context.Context, key ProgramKey) (CompiledArtifact, bool, error) {
	if key.Toolchain == "" {
		return CompiledArtifact{}, false, errors.New("program key toolchain must be non-empty")
	}

	s.mu.Lock()
	former, ok := s.formers[key.Toolchain]
	s.mu.Unlock()
	if !ok {
		return CompiledArtifact{}, false, fmt.Errorf("no former registered for toolchain %q", key.Toolchain)
	}

	cacheKey := key.CacheKey()
	artifactPath := filepath.Join(s.dir, cacheKey+".json")

	if art, valid := s.loadVerified(artifactPath, cacheKey, key.Toolchain); valid {
		return art, true, nil
	}

	raw, err := former(ctx, key)
	if err != nil {
		return CompiledArtifact{}, false, fmt.Errorf("compile program for %q: %w", key.Toolchain, err)
	}
	sum := sha256.Sum256(raw)
	digest := hex.EncodeToString(sum[:])

	env := storedArtifactEnvelope{
		Key:       cacheKey,
		Toolchain: key.Toolchain,
		Digest:    digest,
		Binary:    append([]byte(nil), raw...),
	}
	if err := writeEnvelopeAtomic(artifactPath, env); err != nil {
		return CompiledArtifact{}, false, fmt.Errorf("persist compiled program: %w", err)
	}

	return CompiledArtifact{
		Key:       cacheKey,
		Toolchain: key.Toolchain,
		Binary:    append([]byte(nil), raw...),
		Digest:    digest,
	}, false, nil
}

func (s *CompiledProgramStore) loadVerified(path, expectedKey, expectedToolchain string) (CompiledArtifact, bool) {
	data, err := os.ReadFile(path)
	if err != nil {
		return CompiledArtifact{}, false
	}
	var env storedArtifactEnvelope
	if err := json.Unmarshal(data, &env); err != nil {
		return CompiledArtifact{}, false
	}
	if env.Key != expectedKey || env.Toolchain != expectedToolchain {
		return CompiledArtifact{}, false
	}
	sum := sha256.Sum256(env.Binary)
	if hex.EncodeToString(sum[:]) != env.Digest {
		return CompiledArtifact{}, false
	}
	return CompiledArtifact{
		Key:       env.Key,
		Toolchain: env.Toolchain,
		Binary:    env.Binary,
		Digest:    env.Digest,
	}, true
}

func writeEnvelopeAtomic(path string, env storedArtifactEnvelope) error {
	payload, err := json.Marshal(env)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".tmp-program-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(payload); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return os.Rename(tmpName, path)
}
