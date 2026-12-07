package agentsindex

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/testenv/repotest"
)

type guidanceSnapshotFile struct {
	Path          string `json:"path"`
	GitObject     string `json:"git_object"`
	ContentSHA256 string `json:"content_sha256"`
	Bytes         int64  `json:"bytes"`
}

type guidanceSnapshotManifest struct {
	Schema string                 `json:"schema"`
	Date   string                 `json:"date"`
	Commit string                 `json:"commit"`
	Files  []guidanceSnapshotFile `json:"files"`
}

func TestGuidanceSnapshotManifest(t *testing.T) {
	root := repotest.Root(t)
	manifestPath := filepath.Join(root, "docs", "agent-guidance", "snapshots", "2026-09-24", "manifest.json")
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatalf("read snapshot manifest %s: %v", manifestPath, err)
	}

	var manifest guidanceSnapshotManifest
	if err := json.Unmarshal(raw, &manifest); err != nil {
		t.Fatalf("unmarshal snapshot manifest: %v", err)
	}

	if manifest.Schema != "fak.agent-guidance-snapshot/1" {
		t.Errorf("manifest schema = %q; want fak.agent-guidance-snapshot/1", manifest.Schema)
	}
	if manifest.Date != "2026-09-24" {
		t.Errorf("manifest date = %q; want 2026-09-24", manifest.Date)
	}
	if len(manifest.Files) == 0 {
		t.Fatal("manifest contains no files")
	}

	// Verify each entry binds path, object, and content hash.
	for _, entry := range manifest.Files {
		if entry.Path == "" {
			t.Error("manifest entry has empty path")
		}
		if len(entry.GitObject) != 40 { //boundarylint:ignore CHANGE_DETECTOR_TEST git object id is a 40-hex SHA-1 width
			t.Errorf("manifest entry %s has invalid git object hash %q", entry.Path, entry.GitObject)
		}
		if len(entry.ContentSHA256) != 64 { //boundarylint:ignore CHANGE_DETECTOR_TEST content digest is a 64-hex sha256 width
			t.Errorf("manifest entry %s has invalid content sha256 %q", entry.Path, entry.ContentSHA256)
		}
		if entry.Bytes <= 0 {
			t.Errorf("manifest entry %s has non-positive byte count %d", entry.Path, entry.Bytes)
		}

		// When git is available, verify git cat-file object matches content hash and length.
		cmd := exec.Command("git", "cat-file", "-p", entry.GitObject)
		cmd.Dir = root
		data, err := cmd.Output()
		if err == nil {
			if int64(len(data)) != entry.Bytes {
				t.Errorf("git object %s length %d != manifest bytes %d", entry.GitObject, len(data), entry.Bytes)
			}
			h := sha256.Sum256(data)
			gotHash := hex.EncodeToString(h[:])
			if gotHash != entry.ContentSHA256 {
				t.Errorf("git object %s sha256 %s != manifest content_sha256 %s", entry.GitObject, gotHash, entry.ContentSHA256)
			}
		}
	}
}
