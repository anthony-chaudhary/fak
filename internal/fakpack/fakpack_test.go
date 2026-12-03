package fakpack

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/harnesskit"
)

func createTestFixtures(t testing.TB) (dir, lockPath, policyPath, assetsDir, binDir, modelPath string) {
	t.Helper()
	dir = t.TempDir()

	lockPath = filepath.Join(dir, "harness.lock.json")
	lockContent := `{
  "schema": "fak.harness-product-lock/v2",
  "id": "sha256:test-lock-digest-placeholder",
  "platforms": [
    {"os": "linux", "arch": "amd64"},
    {"os": "darwin", "arch": "arm64"}
  ],
  "budget": {
    "context_tokens": 4096,
    "memory_mib": 512,
    "workers": 2
  },
  "components": [
    {
      "id": "my-worker",
      "version": "1.0.0",
      "digest": "sha256:dummyworkerhash",
      "source": "bin/my-worker"
    }
  ],
  "assets": [
    {
      "kind": "asset",
      "id": "prompt-template",
      "source": "assets/prompt.txt"
    },
    {
      "kind": "instruction",
      "id": "sys-prompt",
      "value": "You are a helpful assistant.",
      "source": "local"
    }
  ]
}`
	if err := os.WriteFile(lockPath, []byte(lockContent), 0o644); err != nil {
		t.Fatalf("writing lock: %v", err)
	}

	policyPath = filepath.Join(dir, "policy.json")
	if err := os.WriteFile(policyPath, []byte(`{"version":"v1","allow":["tool:read"]}`), 0o644); err != nil {
		t.Fatalf("writing policy: %v", err)
	}

	assetsDir = filepath.Join(dir, "assets")
	if err := os.MkdirAll(assetsDir, 0o755); err != nil {
		t.Fatalf("mkdir assets: %v", err)
	}
	if err := os.WriteFile(filepath.Join(assetsDir, "prompt.txt"), []byte("Hello airgap harness world!"), 0o644); err != nil {
		t.Fatalf("writing prompt: %v", err)
	}

	binDir = filepath.Join(dir, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatalf("mkdir bin: %v", err)
	}
	if err := os.WriteFile(filepath.Join(binDir, "my-worker"), []byte("#!/bin/sh\necho worker\n"), 0o755); err != nil {
		t.Fatalf("writing bin: %v", err)
	}

	modelPath = filepath.Join(dir, "model.bin")
	if err := os.WriteFile(modelPath, []byte("fake-gguf-weights-data-bytes"), 0o644); err != nil {
		t.Fatalf("writing model: %v", err)
	}

	return dir, lockPath, policyPath, assetsDir, binDir, modelPath
}

// writeBinClosureLock writes a minimal v2 product lock that declares exactly the
// named components (id==file name in the bin dir) and nothing else.
func writeBinClosureLock(t testing.TB, path string, comps ...string) {
	t.Helper()
	var sb strings.Builder
	sb.WriteString(`{"schema":"fak.harness-product-lock/v2","id":"sha256:declared-binary-closure-lock","components":[`)
	for i, id := range comps {
		if i > 0 {
			sb.WriteString(",")
		}
		sb.WriteString(`{"id":"` + id + `","version":"1.0.0","digest":"sha256:declared","source":"bin/` + id + `"}`)
	}
	sb.WriteString(`]}`)
	if err := os.WriteFile(path, []byte(sb.String()), 0o644); err != nil {
		t.Fatalf("writing lock %s: %v", path, err)
	}
}

// binariesLayerDigest returns the manifest-declared digest of the binaries layer.
func binariesLayerDigest(t testing.TB, res *CreateResult) string {
	t.Helper()
	for _, l := range res.Layers {
		if l.MediaType == MediaTypeBinaries {
			return l.Digest
		}
	}
	t.Fatalf("no binaries layer in result: %+v", res.Layers)
	return ""
}

// binariesLayerEntries returns the set of names archived in the bundle's binaries
// layer, including a base-name alias for each entry.
func binariesLayerEntries(t testing.TB, bundlePath string) map[string]bool {
	t.Helper()
	files, err := readArchive(bundlePath)
	if err != nil {
		t.Fatalf("readArchive(%s): %v", bundlePath, err)
	}
	var manifest Manifest
	if err := json.Unmarshal(files["manifest.json"], &manifest); err != nil {
		t.Fatalf("unmarshal manifest: %v", err)
	}
	for _, layer := range manifest.Layers {
		if layer.MediaType != MediaTypeBinaries {
			continue
		}
		hexDigest := strings.TrimPrefix(layer.Digest, "sha256:")
		blob, ok := files["blobs/sha256/"+hexDigest]
		if !ok {
			t.Fatalf("binaries blob %s missing", layer.Digest)
		}
		entries, err := listTarGzFiles(blob)
		if err != nil {
			t.Fatalf("listTarGzFiles(binaries): %v", err)
		}
		return entries
	}
	t.Fatal("no binaries layer in manifest")
	return nil
}

// TestCreateDeclaredBinaryClosure witnesses that the packaged binaries layer is
// exactly the lock-declared component closure: unrelated executables never enter,
// a missing or escaping declared executable fails before publication, and
// identical inputs yield identical content digests.
func TestCreateDeclaredBinaryClosure(t *testing.T) {
	t.Run("declared_only", func(t *testing.T) {
		dir, lockPath, _, _, binDir, _ := createTestFixtures(t)
		if err := os.WriteFile(filepath.Join(binDir, "helper"), []byte("#!/bin/sh\necho helper\n"), 0o755); err != nil {
			t.Fatalf("write helper: %v", err)
		}
		// Unrelated executable that is NOT referenced by the lock.
		if err := os.WriteFile(filepath.Join(binDir, "rogue"), []byte("#!/bin/sh\necho rogue\n"), 0o755); err != nil {
			t.Fatalf("write rogue: %v", err)
		}
		writeBinClosureLock(t, lockPath, "my-worker", "helper")

		outBundle := filepath.Join(dir, "bundle.fakpack")
		if _, err := Create(CreateOptions{LockPath: lockPath, BinDir: binDir, OutPath: outBundle}); err != nil {
			t.Fatalf("Create failed: %v", err)
		}

		entries := binariesLayerEntries(t, outBundle)
		for _, want := range []string{"my-worker", "helper"} {
			if !entries[want] {
				t.Fatalf("declared binary %q absent from binaries layer; got %v", want, entries)
			}
		}
		if entries["rogue"] {
			t.Fatalf("unrelated executable %q leaked into binaries layer; got %v", "rogue", entries)
		}
	})

	t.Run("missing_declared_fails", func(t *testing.T) {
		dir, lockPath, _, _, binDir, _ := createTestFixtures(t)
		writeBinClosureLock(t, lockPath, "ghost")
		outBundle := filepath.Join(dir, "ghost.fakpack")

		_, err := Create(CreateOptions{LockPath: lockPath, BinDir: binDir, OutPath: outBundle})
		if err == nil {
			t.Fatal("expected Create to refuse a missing declared binary")
		}
		if Code(err) != ErrComponentMissing {
			t.Fatalf("expected code %s, got %q (%v)", ErrComponentMissing, Code(err), err)
		}
		if _, statErr := os.Stat(outBundle); !os.IsNotExist(statErr) {
			t.Fatalf("archive must not be published on refusal, stat err=%v", statErr)
		}
	})

	t.Run("escape_refused", func(t *testing.T) {
		dir, lockPath, _, _, binDir, _ := createTestFixtures(t)
		// A file one level above BinDir, reachable only by ../ traversal.
		if err := os.WriteFile(filepath.Join(dir, "outside"), []byte("#!/bin/sh\necho outside\n"), 0o755); err != nil {
			t.Fatalf("write outside: %v", err)
		}
		writeBinClosureLock(t, lockPath, "escapee")
		// Force Source to be the traversal path, not the base name.
		lockTraversal := `{"schema":"fak.harness-product-lock/v2","id":"sha256:escape","components":[{"id":"escapee","version":"1.0.0","digest":"sha256:declared","source":"../outside"}]}`
		if err := os.WriteFile(lockPath, []byte(lockTraversal), 0o644); err != nil {
			t.Fatalf("write traversal lock: %v", err)
		}
		outBundle := filepath.Join(dir, "escape.fakpack")

		_, err := Create(CreateOptions{LockPath: lockPath, BinDir: binDir, OutPath: outBundle})
		if err == nil || Code(err) != ErrComponentMissing {
			t.Fatalf("expected traversal refusal %s, got %v", ErrComponentMissing, err)
		}
		if _, statErr := os.Stat(outBundle); !os.IsNotExist(statErr) {
			t.Fatalf("archive must not be published on traversal refusal, stat err=%v", statErr)
		}

		// Symlink escape, best effort: symlink creation may be unavailable.
		target := filepath.Join(dir, "link-target")
		if err := os.WriteFile(target, []byte("#!/bin/sh\necho link\n"), 0o755); err != nil {
			t.Fatalf("write symlink target: %v", err)
		}
		if err := os.Symlink(target, filepath.Join(binDir, "link-escape")); err != nil {
			t.Logf("symlink unsupported, skipping symlink escape: %v", err)
			return
		}
		if err := os.WriteFile(lockPath, []byte(`{"schema":"fak.harness-product-lock/v2","id":"sha256:link-escape","components":[{"id":"link-escape","version":"1.0.0","digest":"sha256:declared","source":"bin/link-escape"}]}`), 0o644); err != nil {
			t.Fatalf("write symlink lock: %v", err)
		}
		outSymlink := filepath.Join(dir, "symlink-escape.fakpack")
		_, err = Create(CreateOptions{LockPath: lockPath, BinDir: binDir, OutPath: outSymlink})
		if err == nil || Code(err) != ErrComponentMissing {
			t.Fatalf("expected symlink refusal %s, got %v", ErrComponentMissing, err)
		}
	})

	t.Run("deterministic_digest", func(t *testing.T) {
		dir, lockPath, _, _, binDir, _ := createTestFixtures(t)
		if err := os.WriteFile(filepath.Join(binDir, "helper"), []byte("#!/bin/sh\necho helper\n"), 0o755); err != nil {
			t.Fatalf("write helper: %v", err)
		}
		if err := os.WriteFile(filepath.Join(binDir, "rogue"), []byte("#!/bin/sh\necho rogue\n"), 0o755); err != nil {
			t.Fatalf("write rogue: %v", err)
		}
		writeBinClosureLock(t, lockPath, "my-worker", "helper")

		resA, err := Create(CreateOptions{LockPath: lockPath, BinDir: binDir, OutPath: filepath.Join(dir, "a.fakpack")})
		if err != nil {
			t.Fatalf("Create A failed: %v", err)
		}
		resB, err := Create(CreateOptions{LockPath: lockPath, BinDir: binDir, OutPath: filepath.Join(dir, "b.fakpack")})
		if err != nil {
			t.Fatalf("Create B failed: %v", err)
		}
		if digA, digB := binariesLayerDigest(t, resA), binariesLayerDigest(t, resB); digA != digB {
			t.Fatalf("binaries layer digest not deterministic: %s != %s", digA, digB)
		}
	})
}

func TestFakPackRoundtrip(t *testing.T) {
	dir, lockPath, policyPath, assetsDir, binDir, modelPath := createTestFixtures(t)
	outBundle := filepath.Join(dir, "bundle.fakpack")

	createOpts := CreateOptions{
		LockPath:   lockPath,
		PolicyPath: policyPath,
		AssetsDir:  assetsDir,
		BinDir:     binDir,
		ModelPath:  modelPath,
		OutPath:    outBundle,
	}

	res, err := Create(createOpts)
	if err != nil {
		t.Fatalf("Create failed: %v", err)
	}
	if res.BundlePath != outBundle {
		t.Fatalf("unexpected bundle path: got %s, want %s", res.BundlePath, outBundle)
	}
	if !strings.HasPrefix(res.ManifestDigest, "sha256:") {
		t.Fatalf("bad manifest digest: %s", res.ManifestDigest)
	}
	wantAfterLock := []string{MediaTypeFloor, MediaTypeAssets, MediaTypeBinaries, MediaTypeModel}
	if len(res.Layers) != 1+len(wantAfterLock) {
		t.Fatalf("expected %d layers (lock, policy, assets, binaries, model), got %d", 1+len(wantAfterLock), len(res.Layers))
	}
	for i, want := range wantAfterLock {
		if got := res.Layers[1+i].MediaType; got != want {
			t.Fatalf("layer %d media type = %q, want %q", 1+i, got, want)
		}
	}
	if res.TotalSize <= 0 {
		t.Fatalf("expected positive total size, got %d", res.TotalSize)
	}

	verifyRes, err := Verify(VerifyOptions{
		BundlePath:       outBundle,
		ExpectedLockPath: lockPath,
	})
	if err != nil {
		t.Fatalf("Verify failed: %v", err)
	}
	if !verifyRes.AirGapVerified {
		t.Fatal("expected air-gap verified")
	}
	if !verifyRes.LockMatches {
		t.Fatal("expected lock matches")
	}
	if verifyRes.LayersVerified != 5 {
		t.Fatalf("expected 5 layers verified, got %d", verifyRes.LayersVerified)
	}
}

func TestFakPackTamperWitness(t *testing.T) {
	dir, lockPath, policyPath, assetsDir, binDir, modelPath := createTestFixtures(t)
	outBundle := filepath.Join(dir, "original.fakpack")

	_, err := Create(CreateOptions{
		LockPath:   lockPath,
		PolicyPath: policyPath,
		AssetsDir:  assetsDir,
		BinDir:     binDir,
		ModelPath:  modelPath,
		OutPath:    outBundle,
	})
	if err != nil {
		t.Fatalf("Create failed: %v", err)
	}

	data, err := os.ReadFile(outBundle)
	if err != nil {
		t.Fatalf("read bundle: %v", err)
	}

	// Tamper witness: find bytes in the payload of model layer and flip a bit
	needle := []byte("fake-gguf-weights-data-bytes")
	idx := bytes.Index(data, needle)
	if idx < 0 {
		t.Fatalf("could not find payload needle in archive")
	}

	tampered := make([]byte, len(data))
	copy(tampered, data)
	tampered[idx+5] ^= 0x01

	tamperedPath := filepath.Join(dir, "tampered.fakpack")
	if err := os.WriteFile(tamperedPath, tampered, 0o644); err != nil {
		t.Fatalf("write tampered bundle: %v", err)
	}

	_, err = Verify(VerifyOptions{
		BundlePath: tamperedPath,
	})
	if err == nil {
		t.Fatal("expected Verify to fail on tampered payload, got nil")
	}
	if !strings.Contains(err.Error(), ErrBundleDigestMismatch) {
		t.Fatalf("expected error containing %s, got: %v", ErrBundleDigestMismatch, err)
	}
}

func TestFakPackCorruptArchive(t *testing.T) {
	dir, lockPath, policyPath, assetsDir, binDir, modelPath := createTestFixtures(t)
	outBundle := filepath.Join(dir, "original.fakpack")

	_, err := Create(CreateOptions{
		LockPath:   lockPath,
		PolicyPath: policyPath,
		AssetsDir:  assetsDir,
		BinDir:     binDir,
		ModelPath:  modelPath,
		OutPath:    outBundle,
	})
	if err != nil {
		t.Fatalf("Create failed: %v", err)
	}

	data, err := os.ReadFile(outBundle)
	if err != nil {
		t.Fatalf("read bundle: %v", err)
	}

	// Truncate archive to 64 bytes
	corruptPath := filepath.Join(dir, "corrupt.fakpack")
	if err := os.WriteFile(corruptPath, data[:64], 0o644); err != nil {
		t.Fatalf("write corrupt bundle: %v", err)
	}

	_, err = Verify(VerifyOptions{
		BundlePath: corruptPath,
	})
	if err == nil {
		t.Fatal("expected Verify to fail on truncated archive, got nil")
	}
	if !strings.Contains(err.Error(), ErrBundleCorrupt) {
		t.Fatalf("expected error containing %s, got: %v", ErrBundleCorrupt, err)
	}
}

func TestFakPackAirgapValidation(t *testing.T) {
	dir := t.TempDir()

	// 1. Lock with http:// asset reference
	badLockPath1 := filepath.Join(dir, "bad1.lock.json")
	badLock1 := `{
  "schema": "fak.harness-product-lock/v2",
  "id": "bad-lock-1",
  "components": [{"id": "c1", "version": "1.0.0", "digest": "sha256:dummy", "source": "bin/c1"}],
  "assets": [{"kind": "asset", "id": "a1", "source": "http://external.site/prompt.txt"}]
}`
	_ = os.WriteFile(badLockPath1, []byte(badLock1), 0o644)
	out1 := filepath.Join(dir, "out1.fakpack")

	_, err := Create(CreateOptions{
		LockPath: badLockPath1,
		OutPath:  out1,
	})
	if err == nil {
		t.Fatal("expected creation to fail on http:// asset reference")
	}
	if !strings.Contains(err.Error(), ErrAirgapViolation) {
		t.Fatalf("expected error containing %s, got: %v", ErrAirgapViolation, err)
	}

	// 2. Lock with https:// component source
	badLockPath2 := filepath.Join(dir, "bad2.lock.json")
	badLock2 := `{
  "schema": "fak.harness-product-lock/v2",
  "id": "bad-lock-2",
  "components": [{"id": "c2", "version": "1.0.0", "digest": "sha256:dummy", "source": "https://external.site/bin.tar.gz"}],
  "assets": [{"kind": "instruction", "id": "a2", "value": "test", "source": "local"}]
}`
	_ = os.WriteFile(badLockPath2, []byte(badLock2), 0o644)
	out2 := filepath.Join(dir, "out2.fakpack")

	_, err = Create(CreateOptions{
		LockPath: badLockPath2,
		OutPath:  out2,
	})
	if err == nil {
		t.Fatal("expected creation to fail on https:// component reference")
	}
	if !strings.Contains(err.Error(), ErrAirgapViolation) {
		t.Fatalf("expected error containing %s, got: %v", ErrAirgapViolation, err)
	}
}

func TestFakPackInspect(t *testing.T) {
	dir, lockPath, policyPath, assetsDir, binDir, modelPath := createTestFixtures(t)
	outBundle := filepath.Join(dir, "bundle.fakpack")

	createRes, err := Create(CreateOptions{
		LockPath:   lockPath,
		PolicyPath: policyPath,
		AssetsDir:  assetsDir,
		BinDir:     binDir,
		ModelPath:  modelPath,
		OutPath:    outBundle,
	})
	if err != nil {
		t.Fatalf("Create failed: %v", err)
	}

	inspectRes, err := Inspect(outBundle)
	if err != nil {
		t.Fatalf("Inspect failed: %v", err)
	}

	if inspectRes.BundlePath != outBundle {
		t.Fatalf("expected bundle path %s, got %s", outBundle, inspectRes.BundlePath)
	}
	if inspectRes.LockSummary.ID != createRes.LockID {
		t.Fatalf("expected lock ID %s, got %s", createRes.LockID, inspectRes.LockSummary.ID)
	}
	if len(inspectRes.Layers) != len(createRes.Layers) {
		t.Fatalf("expected %d layers, got %d", len(createRes.Layers), len(inspectRes.Layers))
	}
	if inspectRes.TotalSize <= 0 {
		t.Fatalf("expected positive total size, got %d", inspectRes.TotalSize)
	}
	if inspectRes.CreatedTime == "" {
		t.Fatal("expected non-empty created time")
	}
	if len(inspectRes.Platforms) != 2 {
		t.Fatalf("expected 2 platforms, got %d (%v)", len(inspectRes.Platforms), inspectRes.Platforms)
	}
}

func rollupTestManifest() harnesskit.CoordinationManifest {
	return harnesskit.CoordinationManifest{
		SchemaVersion: harnesskit.CoordinationContractVersion,
		Metadata:      harnesskit.ManifestMetadata{Name: "code-factory", Version: "1.0.0", Description: "rollup test"},
		Manager: harnesskit.ManagerSpec{
			MaxConcurrency:  4,
			DefaultStrategy: harnesskit.StrategyFanOutFanIn,
			ReceiptPolicy:   harnesskit.ReceiptPolicy{StrictReceipt: true, QuarantineFailures: true, RequireWitnessPass: true, MaxFoldTokens: 500},
			TokenCap:        1000000,
		},
		Workers: map[string]harnesskit.WorkerSpec{
			"explorer": {
				RoleID: "explorer", Purpose: "explore", AccessMode: harnesskit.AccessModeObserve,
				ToolScope: harnesskit.ToolScope{AllowedTools: []string{"read_file"}},
				Budget:    harnesskit.WorkerBudget{MaxTurns: 5},
			},
			"general": {
				RoleID: "general", Purpose: "implement", AccessMode: harnesskit.AccessModeEffect,
				ToolScope: harnesskit.ToolScope{AllowedTools: []string{"read_file", "edit_file"}, MaxMutations: 5, AllowWorktree: true},
				Budget:    harnesskit.WorkerBudget{MaxTurns: 5},
				Witness:   harnesskit.WitnessRequirements{RequireIndependentWitness: true, WitnessCommand: "go test ./x", RequireZeroExitCode: true},
			},
		},
	}
}

// rollupFixture writes a valid descriptor + coordination manifest beside the
// standard fixtures and returns CreateOptions that bind them.
func rollupFixture(t *testing.T, mutate func(d *harnesskit.RollupDescriptor)) CreateOptions {
	t.Helper()
	dir, lockPath, policyPath, assetsDir, binDir, _ := createTestFixtures(t)
	lock, _, err := loadAndNormalizeLock(lockPath)
	if err != nil {
		t.Fatal(err)
	}
	lockID, err := lock.CanonicalID()
	if err != nil {
		t.Fatal(err)
	}
	coordBytes, err := json.Marshal(rollupTestManifest())
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := harnesskit.ParseCoordinationManifest(coordBytes)
	if err != nil {
		t.Fatalf("manifest fixture: %v", err)
	}
	coordDigest, err := harnesskit.CoordinationDigest(parsed)
	if err != nil {
		t.Fatal(err)
	}
	d := harnesskit.RollupDescriptor{
		Schema: harnesskit.RollupSchema, Release: "2026.12", Profile: "local-trusted",
		ProductLockDigest: lockID, CoordinationDigest: coordDigest,
		TrustDomain: "corp", StateNamespace: "ns-a",
		Limits: harnesskit.RollupLimits{MaxActive: 2, MaxPending: 4},
		Roles: []harnesskit.RollupRole{
			{RoleID: "explorer", ComponentID: "my-worker", Mode: harnesskit.RollupExecInProcess, TrustDomain: "corp", AccessMode: harnesskit.AccessModeObserve},
			{RoleID: "general", ComponentID: "my-worker", Mode: harnesskit.RollupExecChild, TrustDomain: "corp", AccessMode: harnesskit.AccessModeEffect},
		},
	}
	if mutate != nil {
		mutate(&d)
	}
	rb, err := json.Marshal(d)
	if err != nil {
		t.Fatal(err)
	}
	rollupPath := filepath.Join(dir, "rollup.json")
	coordPath := filepath.Join(dir, "coordination.json")
	if err := os.WriteFile(rollupPath, rb, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(coordPath, coordBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	return CreateOptions{
		LockPath: lockPath, PolicyPath: policyPath, AssetsDir: assetsDir, BinDir: binDir,
		OutPath: filepath.Join(dir, "out.fakpack"), RollupPath: rollupPath, CoordinationPath: coordPath,
	}
}

// rewriteLayer replaces one layer's bytes AND re-declares its digest/size, so
// archive-level integrity still passes and only the semantic binding can fail.
func rewriteLayer(t *testing.T, bundlePath, mediaType string, edit func([]byte) []byte) {
	t.Helper()
	files, err := readArchive(bundlePath)
	if err != nil {
		t.Fatal(err)
	}
	var m Manifest
	if err := json.Unmarshal(files["manifest.json"], &m); err != nil {
		t.Fatal(err)
	}
	for i, l := range m.Layers {
		if l.MediaType != mediaType {
			continue
		}
		nb := edit(files["blobs/sha256/"+strings.TrimPrefix(l.Digest, "sha256:")])
		m.Layers[i].Digest, m.Layers[i].Size = Digest(nb), int64(len(nb))
		files["blobs/sha256/"+strings.TrimPrefix(m.Layers[i].Digest, "sha256:")] = nb
	}
	var cfg Config
	cfgHex := strings.TrimPrefix(m.Config.Digest, "sha256:")
	if err := json.Unmarshal(files["blobs/sha256/"+cfgHex], &cfg); err != nil {
		t.Fatal(err)
	}
	cfg.Layers = m.Layers
	cb, _ := json.Marshal(cfg)
	m.Config.Digest, m.Config.Size = Digest(cb), int64(len(cb))
	files["blobs/sha256/"+strings.TrimPrefix(m.Config.Digest, "sha256:")] = cb
	mb, _ := json.Marshal(m)
	files["manifest.json"] = mb
	if err := writeArchive(bundlePath, files); err != nil {
		t.Fatal(err)
	}
}

func TestRollupPackBinding(t *testing.T) {
	t.Run("roundtrip inspect reports identities and dispositions", func(t *testing.T) {
		opts := rollupFixture(t, nil)
		if _, err := Create(opts); err != nil {
			t.Fatalf("create: %v", err)
		}
		vr, err := Verify(VerifyOptions{BundlePath: opts.OutPath})
		if err != nil {
			t.Fatalf("verify: %v", err)
		}
		if vr.RollupID == "" {
			t.Fatal("verify must report the bound rollup id")
		}
		ir, err := Inspect(opts.OutPath)
		if err != nil {
			t.Fatal(err)
		}
		r := ir.Rollup
		if r == nil || r.DescriptorID != vr.RollupID || r.ProductLockDigest == "" || r.CoordinationDigest == "" {
			t.Fatalf("inspect rollup summary incomplete: %+v", r)
		}
		if len(r.Roles) != 2 || r.Roles[0].RoleID != "explorer" || r.Roles[0].Disposition != DispositionEmbedded {
			t.Fatalf("role dispositions: %+v", r.Roles)
		}
		if !rollupContains(r.Embedded, "component:my-worker") || len(r.Referenced) != 0 {
			t.Fatalf("embedded/referenced: %v / %v", r.Embedded, r.Referenced)
		}
	})

	t.Run("component without a packaged binary is referenced", func(t *testing.T) {
		opts := rollupFixture(t, nil)
		opts.BinDir = ""
		if _, err := Create(opts); err != nil {
			t.Fatal(err)
		}
		ir, err := Inspect(opts.OutPath)
		if err != nil {
			t.Fatal(err)
		}
		if ir.Rollup.Roles[0].Disposition != DispositionReferenced || !rollupContains(ir.Rollup.Referenced, "component:my-worker") {
			t.Fatalf("must mark external component referenced: %+v", ir.Rollup)
		}
	})

	t.Run("tampered layers fail verify", func(t *testing.T) {
		for _, mt := range []string{MediaTypeRollup, MediaTypeCoordination, MediaTypeLockV2} {
			opts := rollupFixture(t, nil)
			if _, err := Create(opts); err != nil {
				t.Fatal(err)
			}
			files, _ := readArchive(opts.OutPath)
			var m Manifest
			_ = json.Unmarshal(files["manifest.json"], &m)
			for _, l := range m.Layers {
				if l.MediaType == mt {
					k := "blobs/sha256/" + strings.TrimPrefix(l.Digest, "sha256:")
					files[k] = append(append([]byte(nil), files[k]...), ' ')
				}
			}
			if err := writeArchive(opts.OutPath, files); err != nil {
				t.Fatal(err)
			}
			if _, err := Verify(VerifyOptions{BundlePath: opts.OutPath}); Code(err) != ErrBundleDigestMismatch {
				t.Fatalf("%s raw tamper: want %s, got %v", mt, ErrBundleDigestMismatch, err)
			}
		}
	})

	t.Run("re-digested lock or coordination swap breaks the binding", func(t *testing.T) {
		opts := rollupFixture(t, nil)
		if _, err := Create(opts); err != nil {
			t.Fatal(err)
		}
		rewriteLayer(t, opts.OutPath, MediaTypeCoordination, func(b []byte) []byte {
			return bytes.Replace(b, []byte("code-factory"), []byte("evil-factory"), 1)
		})
		if _, err := Verify(VerifyOptions{BundlePath: opts.OutPath}); Code(err) != ErrRollupMismatch {
			t.Fatalf("coordination swap: want %s, got %v", ErrRollupMismatch, err)
		}
		if _, err := Inspect(opts.OutPath); Code(err) != ErrRollupMismatch {
			t.Fatalf("inspect must not present an unbound descriptor: %v", err)
		}

		opts2 := rollupFixture(t, nil)
		if _, err := Create(opts2); err != nil {
			t.Fatal(err)
		}
		rewriteLayer(t, opts2.OutPath, MediaTypeLockV2, func(b []byte) []byte {
			return bytes.Replace(b, []byte("1.0.0"), []byte("9.9.9"), 1)
		})
		if _, err := Verify(VerifyOptions{BundlePath: opts2.OutPath}); Code(err) != ErrRollupMismatch {
			t.Fatalf("lock swap: want %s, got %v", ErrRollupMismatch, err)
		}
	})

	t.Run("create refuses unresolved role or component and half-supplied inputs", func(t *testing.T) {
		opts := rollupFixture(t, func(d *harnesskit.RollupDescriptor) { d.Roles[0].ComponentID = "ghost" })
		if _, err := Create(opts); Code(err) != ErrRollupMismatch {
			t.Fatalf("unknown component: %v", err)
		}
		opts = rollupFixture(t, func(d *harnesskit.RollupDescriptor) { d.Roles[0].RoleID = "nobody" })
		if _, err := Create(opts); Code(err) != ErrRollupMismatch {
			t.Fatalf("unknown role: %v", err)
		}
		opts = rollupFixture(t, nil)
		opts.CoordinationPath = ""
		if _, err := Create(opts); Code(err) != ErrRollupMismatch {
			t.Fatalf("half-supplied: %v", err)
		}
	})

	t.Run("legacy pack without descriptor is unchanged and excludes undeclared binaries", func(t *testing.T) {
		opts := rollupFixture(t, nil)
		opts.RollupPath, opts.CoordinationPath = "", ""
		if err := os.WriteFile(filepath.Join(opts.BinDir, "undeclared"), []byte("x"), 0o755); err != nil {
			t.Fatal(err)
		}
		res, err := Create(opts)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Verify(VerifyOptions{BundlePath: opts.OutPath}); err != nil {
			t.Fatalf("legacy verify: %v", err)
		}
		ir, err := Inspect(opts.OutPath)
		if err != nil || ir.Rollup != nil {
			t.Fatalf("legacy inspect rollup must be nil: %v %+v", err, ir.Rollup)
		}
		if binariesLayerEntries(t, opts.OutPath)["undeclared"] {
			t.Fatalf("undeclared binary leaked into pack (layer %s)", binariesLayerDigest(t, res))
		}
	})
}

func rollupContains(ss []string, s string) bool {
	for _, x := range ss {
		if x == s {
			return true
		}
	}
	return false
}
