package gitgate

import (
	"bytes"
	"compress/zlib"
	"crypto/sha1"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func writeCheckpointGitObject(t *testing.T, root, kind string, payload []byte) [sha1.Size]byte {
	t.Helper()
	raw := append([]byte(fmt.Sprintf("%s %d\x00", kind, len(payload))), payload...)
	sum := sha1.Sum(raw)
	hexID := hex.EncodeToString(sum[:])
	objPath := filepath.Join(root, ".git", "objects", hexID[:2], hexID[2:])
	if err := os.MkdirAll(filepath.Dir(objPath), 0o755); err != nil {
		t.Fatalf("mkdir object dir: %v", err)
	}
	var zb bytes.Buffer
	zw := zlib.NewWriter(&zb)
	if _, err := zw.Write(raw); err != nil {
		t.Fatalf("zlib write: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zlib close: %v", err)
	}
	if err := os.WriteFile(objPath, zb.Bytes(), 0o644); err != nil {
		t.Fatalf("write git object %s: %v", kind, err)
	}
	return sum
}

func initCheckpointTestRepo(t *testing.T, root, fileName string, content []byte) {
	t.Helper()
	for _, sub := range []string{"objects/info", "objects/pack", "refs/heads"} {
		if err := os.MkdirAll(filepath.Join(root, ".git", filepath.FromSlash(sub)), 0o755); err != nil {
			t.Fatalf("mkdir .git/%s: %v", sub, err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, ".git", "HEAD"), []byte("ref: refs/heads/main\n"), 0o644); err != nil {
		t.Fatalf("write HEAD: %v", err)
	}
	if err := os.WriteFile(filepath.Join(root, ".git", "config"), []byte("[core]\n\trepositoryformatversion = 0\n\tfilemode = false\n[user]\n\tname = Test User\n\temail = test@example.com\n"), 0o644); err != nil {
		t.Fatalf("write config: %v", err)
	}
	blobSHA := writeCheckpointGitObject(t, root, "blob", content)
	var tree bytes.Buffer
	tree.WriteString("100644 " + fileName)
	tree.WriteByte(0)
	tree.Write(blobSHA[:])
	treeSHA := writeCheckpointGitObject(t, root, "tree", tree.Bytes())
	commitBody := fmt.Sprintf("tree %s\nauthor Test User <test@example.com> 1700000000 +0000\ncommitter Test User <test@example.com> 1700000000 +0000\n\ninitial commit\n", hex.EncodeToString(treeSHA[:]))
	commitSHA := writeCheckpointGitObject(t, root, "commit", []byte(commitBody))
	if err := os.WriteFile(filepath.Join(root, ".git", "refs", "heads", "main"), []byte(hex.EncodeToString(commitSHA[:])+"\n"), 0o644); err != nil {
		t.Fatalf("write refs/heads/main: %v", err)
	}
	var idx bytes.Buffer
	idx.WriteString("DIRC")
	_ = binary.Write(&idx, binary.BigEndian, uint32(2))
	_ = binary.Write(&idx, binary.BigEndian, uint32(1))
	start := idx.Len()
	var fixed [60]byte
	binary.BigEndian.PutUint32(fixed[24:28], 0o100644)
	binary.BigEndian.PutUint32(fixed[36:40], uint32(len(content)))
	copy(fixed[40:60], blobSHA[:])
	idx.Write(fixed[:])
	_ = binary.Write(&idx, binary.BigEndian, uint16(len(fileName)))
	idx.WriteString(fileName)
	idx.WriteByte(0)
	for (idx.Len()-start)%8 != 0 {
		idx.WriteByte(0)
	}
	idxSum := sha1.Sum(idx.Bytes())
	idx.Write(idxSum[:])
	if err := os.WriteFile(filepath.Join(root, ".git", "index"), idx.Bytes(), 0o644); err != nil {
		t.Fatalf("write index: %v", err)
	}
}

func TestGitGateShadowCheckpoint(t *testing.T) {
	tempDir := t.TempDir()
	trackedPath := filepath.Join(tempDir, "tracked.txt")
	if err := os.WriteFile(trackedPath, []byte("v1"), 0o644); err != nil {
		t.Fatalf("write tracked: %v", err)
	}
	initCheckpointTestRepo(t, tempDir, "tracked.txt", []byte("v1"))

	// Make modifications and add untracked file
	if err := os.WriteFile(trackedPath, []byte("v2-checkpoint"), 0o644); err != nil {
		t.Fatalf("update tracked: %v", err)
	}
	untrackedPath := filepath.Join(tempDir, "untracked.txt")
	if err := os.WriteFile(untrackedPath, []byte("untracked-v1"), 0o644); err != nil {
		t.Fatalf("write untracked: %v", err)
	}

	ref, err := CreateShadowCheckpoint(tempDir)
	if err != nil {
		t.Fatalf("CreateShadowCheckpoint: %v", err)
	}
	if ref == "" {
		t.Fatal("expected non-empty shadow checkpoint ref")
	}

	// Change working tree further
	if err := os.WriteFile(trackedPath, []byte("v3-dirty"), 0o644); err != nil {
		t.Fatalf("write tracked dirty: %v", err)
	}
	if err := os.Remove(untrackedPath); err != nil {
		t.Fatalf("delete untracked: %v", err)
	}

	// Restore checkpoint
	if err := RestoreShadowCheckpoint(tempDir, ref); err != nil {
		t.Fatalf("RestoreShadowCheckpoint: %v", err)
	}

	trackedBytes, err := os.ReadFile(trackedPath)
	if err != nil || string(trackedBytes) != "v2-checkpoint" {
		t.Fatalf("expected tracked content 'v2-checkpoint', got %q (err=%v)", string(trackedBytes), err)
	}

	untrackedBytes, err := os.ReadFile(untrackedPath)
	if err != nil || string(untrackedBytes) != "untracked-v1" {
		t.Fatalf("expected untracked content 'untracked-v1', got %q (err=%v)", string(untrackedBytes), err)
	}
}
