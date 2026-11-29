package agent

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"
)

var (
	ErrBundleExists         = errors.New("agent: benchmark bundle target already exists; overwrite refused")
	ErrBundleDigestMismatch = errors.New("agent: benchmark bundle entry sha256 mismatch")
)

type UnrealBundleManifest struct {
	GitCommit string            `json:"git_commit"`
	Digests   map[string]string `json:"digests"`
}

// BuildUnrealBundleManifest computes SHA-256 digests for sorted bundle entries
// and refuses to overwrite an existing manifestPath.
func BuildUnrealBundleManifest(manifestPath, gitCommit string, files map[string][]byte) (UnrealBundleManifest, error) {
	if _, err := os.Stat(manifestPath); err == nil {
		return UnrealBundleManifest{}, fmt.Errorf("%w: %s", ErrBundleExists, manifestPath)
	}
	digests := make(map[string]string, len(files))
	names := make([]string, 0, len(files))
	for k := range files {
		names = append(names, k)
	}
	sort.Strings(names)
	for _, name := range names {
		sum := sha256.Sum256(files[name])
		digests[name] = hex.EncodeToString(sum[:])
	}
	m := UnrealBundleManifest{GitCommit: gitCommit, Digests: digests}
	raw, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return UnrealBundleManifest{}, err
	}
	if err := os.WriteFile(manifestPath, raw, 0o600); err != nil {
		return UnrealBundleManifest{}, err
	}
	return m, nil
}

// VerifyUnrealBundleManifest re-hashes every entry and fails on any mismatch.
func VerifyUnrealBundleManifest(m UnrealBundleManifest, files map[string][]byte) error {
	for name, want := range m.Digests {
		data, ok := files[name]
		if !ok {
			return fmt.Errorf("%w: missing %s", ErrBundleDigestMismatch, name)
		}
		sum := sha256.Sum256(data)
		got := hex.EncodeToString(sum[:])
		if got != want {
			return fmt.Errorf("%w: %s got %s want %s", ErrBundleDigestMismatch, name, got, want)
		}
	}
	return nil
}
