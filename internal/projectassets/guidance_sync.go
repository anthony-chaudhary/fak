package projectassets

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/fsatomic"
)

const (
	GuidanceGeneratorID         = "fak projectassets guidance-sync/1"
	GuidanceSnapshotSchema      = "fak-guidance-snapshot/1"
	GuidanceSnapshotDir         = ".claude/project-assets-snapshots/guidance"
	DefaultMaxGuidanceSnapshots = 8
)

var guidanceSnapshotSeq atomic.Uint64

type GuidanceSnapshot struct {
	Schema      string `json:"schema"`
	ID          string `json:"id"`
	Timestamp   string `json:"timestamp"`
	Host        string `json:"host"`
	SourcePath  string `json:"source_path"`
	PriorDigest string `json:"prior_digest"`
	Generator   string `json:"generator"`
	Action      string `json:"action"`
	Bytes       int    `json:"bytes"`
}

type GuidanceSyncOptions struct {
	Adopt        bool
	MaxSnapshots int
	Now          func() time.Time
}

type GuidanceSyncResult struct {
	Changed   bool               `json:"changed"`
	Snapshots []GuidanceSnapshot `json:"snapshots,omitempty"`
}

type GuidanceRestoreResult struct {
	Snapshot           GuidanceSnapshot  `json:"snapshot"`
	PreRestoreSnapshot *GuidanceSnapshot `json:"pre_restore_snapshot,omitempty"`
	RestoredPath       string            `json:"restored_path"`
	Digest             string            `json:"digest"`
}

// SyncGuidanceWithOptions atomically syncs declared guidance adapters, storing content-addressed pre-images.
func SyncGuidanceWithOptions(root string, opts GuidanceSyncOptions) (GuidanceSyncResult, error) {
	if opts.MaxSnapshots < 0 {
		return GuidanceSyncResult{}, fmt.Errorf("invalid max snapshots %d", opts.MaxSnapshots)
	}
	maxKeep := opts.MaxSnapshots
	if maxKeep == 0 {
		maxKeep = DefaultMaxGuidanceSnapshots
	}
	nowFn := opts.Now
	if nowFn == nil {
		nowFn = time.Now
	}

	p, err := LoadGuidance(root)
	if err != nil {
		return GuidanceSyncResult{}, err
	}
	rs, err := ParityGuidance(root)
	if err != nil {
		return GuidanceSyncResult{}, err
	}
	sort.Slice(rs, func(i, j int) bool {
		return rs[i].Host < rs[j].Host
	})

	type plannedSync struct {
		receipt GuidanceReceipt
		target  string
		want    []byte
		prior   []byte
		existed bool
	}
	var plans []plannedSync
	for _, r := range rs {
		if r.Status == "ok" {
			continue
		}
		target, err := resolveGuidanceTarget(root, r.Path)
		if err != nil {
			return GuidanceSyncResult{}, err
		}
		prior, existed, err := readGuidanceExisting(target)
		if err != nil {
			return GuidanceSyncResult{}, err
		}
		if existed && !bytes.HasPrefix(prior, []byte(GuidanceMarker)) && !opts.Adopt {
			return GuidanceSyncResult{}, fmt.Errorf("%s exists without the generated marker; refusing to overwrite", r.Path)
		}
		want, _, err := guidanceExpected(root, p, r.Host)
		if err != nil {
			return GuidanceSyncResult{}, err
		}
		plans = append(plans, plannedSync{
			receipt: r,
			target:  target,
			want:    want,
			prior:   prior,
			existed: existed,
		})
	}

	if len(plans) == 0 {
		return GuidanceSyncResult{Changed: false}, nil
	}

	var res GuidanceSyncResult
	for _, pl := range plans {
		if pl.existed {
			action := "replace"
			if !bytes.HasPrefix(pl.prior, []byte(GuidanceMarker)) {
				action = "adopt"
			}
			snap, err := storeGuidanceSnapshot(root, pl.receipt.Host, pl.receipt.Path, action, pl.prior, nowFn())
			if err != nil {
				return res, err
			}
			res.Snapshots = append(res.Snapshots, snap)
			if err := fsatomic.WriteFileAtomic(pl.target, pl.want, 0o644); err != nil {
				return res, err
			}
		} else {
			if err := fsatomic.WriteFileAtomic(pl.target, pl.want, 0o644); err != nil {
				return res, err
			}
			snap, err := storeGuidanceSnapshot(root, pl.receipt.Host, pl.receipt.Path, "init", pl.want, nowFn())
			if err != nil {
				return res, err
			}
			res.Snapshots = append(res.Snapshots, snap)
		}
		res.Changed = true
	}

	if _, err := ReapGuidanceSnapshots(root, maxKeep); err != nil {
		return res, err
	}
	return res, nil
}

func ListGuidanceSnapshots(root string) ([]GuidanceSnapshot, error) {
	dir := filepath.Join(guidanceStoreDir(root), "manifests")
	entries, err := os.ReadDir(dir)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []GuidanceSnapshot
	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			return nil, err
		}
		var snap GuidanceSnapshot
		if err := json.Unmarshal(b, &snap); err != nil {
			return nil, fmt.Errorf("decode guidance snapshot %s: %w", entry.Name(), err)
		}
		if snap.Schema != GuidanceSnapshotSchema {
			return nil, fmt.Errorf("unsupported guidance snapshot schema %q in %s", snap.Schema, entry.Name())
		}
		out = append(out, snap)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Timestamp != out[j].Timestamp {
			return out[i].Timestamp > out[j].Timestamp
		}
		return out[i].ID > out[j].ID
	})
	return out, nil
}

func RestoreGuidance(root, snapshotID string) (GuidanceRestoreResult, error) {
	return RestoreGuidanceWithNow(root, snapshotID, time.Now)
}

func RestoreGuidanceWithNow(root, snapshotID string, nowFn func() time.Time) (GuidanceRestoreResult, error) {
	if nowFn == nil {
		nowFn = time.Now
	}
	if !isSafeSnapshotID(snapshotID) {
		return GuidanceRestoreResult{}, fmt.Errorf("invalid guidance snapshot id %q", snapshotID)
	}
	manifestPath := filepath.Join(guidanceStoreDir(root), "manifests", snapshotID+".json")
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return GuidanceRestoreResult{}, err
	}
	var snap GuidanceSnapshot
	if err := json.Unmarshal(raw, &snap); err != nil {
		return GuidanceRestoreResult{}, fmt.Errorf("decode guidance snapshot %s: %w", snapshotID, err)
	}
	if snap.Schema != GuidanceSnapshotSchema {
		return GuidanceRestoreResult{}, fmt.Errorf("unsupported guidance snapshot schema %q", snap.Schema)
	}
	if !isValidSHA256Hex(snap.PriorDigest) {
		return GuidanceRestoreResult{}, fmt.Errorf("invalid guidance snapshot digest %q", snap.PriorDigest)
	}
	target, err := resolveGuidanceTarget(root, snap.SourcePath)
	if err != nil {
		return GuidanceRestoreResult{}, err
	}

	blobPath := filepath.Join(guidanceStoreDir(root), "objects", snap.PriorDigest)
	blob, err := os.ReadFile(blobPath)
	if err != nil {
		return GuidanceRestoreResult{}, fmt.Errorf("read guidance snapshot pre-image %s: %w", snap.PriorDigest, err)
	}
	if actual := sha256Hex(blob); actual != snap.PriorDigest {
		return GuidanceRestoreResult{}, fmt.Errorf("guidance snapshot %s digest mismatch: got %s want %s", snapshotID, actual, snap.PriorDigest)
	}

	var preRestore *GuidanceSnapshot
	cur, existed, err := readGuidanceExisting(target)
	if err != nil {
		return GuidanceRestoreResult{}, err
	}
	if existed {
		pre, err := storeGuidanceSnapshot(root, snap.Host, snap.SourcePath, "pre-restore", cur, nowFn())
		if err != nil {
			return GuidanceRestoreResult{}, err
		}
		preRestore = &pre
	}

	if err := fsatomic.WriteFileAtomic(target, blob, 0o644); err != nil {
		return GuidanceRestoreResult{}, err
	}
	if _, err := ReapGuidanceSnapshots(root, DefaultMaxGuidanceSnapshots); err != nil {
		return GuidanceRestoreResult{}, err
	}
	return GuidanceRestoreResult{
		Snapshot:           snap,
		PreRestoreSnapshot: preRestore,
		RestoredPath:       snap.SourcePath,
		Digest:             snap.PriorDigest,
	}, nil
}

func ReapGuidanceSnapshots(root string, maxKeep int) (int, error) {
	if maxKeep < 0 {
		return 0, fmt.Errorf("invalid max snapshots %d", maxKeep)
	}
	if maxKeep == 0 {
		maxKeep = DefaultMaxGuidanceSnapshots
	}
	snaps, err := ListGuidanceSnapshots(root)
	if err != nil {
		return 0, err
	}
	if len(snaps) == 0 {
		return 0, nil
	}

	bySource := make(map[string][]GuidanceSnapshot)
	for _, s := range snaps {
		bySource[s.SourcePath] = append(bySource[s.SourcePath], s)
	}
	referenced := make(map[string]bool)
	removed := 0
	for _, group := range bySource {
		for i, s := range group {
			if i < maxKeep {
				referenced[s.PriorDigest] = true
				continue
			}
			p := filepath.Join(guidanceStoreDir(root), "manifests", s.ID+".json")
			if err := os.Remove(p); err != nil && !errors.Is(err, os.ErrNotExist) {
				return removed, err
			}
			removed++
		}
	}

	objDir := filepath.Join(guidanceStoreDir(root), "objects")
	objEntries, err := os.ReadDir(objDir)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return removed, err
	}
	for _, entry := range objEntries {
		if entry.IsDir() || referenced[entry.Name()] {
			continue
		}
		if err := os.Remove(filepath.Join(objDir, entry.Name())); err != nil && !errors.Is(err, os.ErrNotExist) {
			return removed, err
		}
	}
	return removed, nil
}

func storeGuidanceSnapshot(root, host, sourcePath, action string, content []byte, now time.Time) (GuidanceSnapshot, error) {
	digest := sha256Hex(content)
	storeDir := guidanceStoreDir(root)
	objPath := filepath.Join(storeDir, "objects", digest)
	if existing, err := os.ReadFile(objPath); err == nil {
		if actual := sha256Hex(existing); actual != digest {
			return GuidanceSnapshot{}, fmt.Errorf("existing guidance object %s is corrupted (got %s)", digest, actual)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return GuidanceSnapshot{}, err
	} else {
		if err := fsatomic.WriteFileAtomic(objPath, content, 0o644); err != nil {
			return GuidanceSnapshot{}, err
		}
	}

	utc := now.UTC()
	seq := guidanceSnapshotSeq.Add(1)
	id := fmt.Sprintf("%s-%06d-%s", utc.Format("20060102T150405.000000000Z"), seq, digest[:12])
	snap := GuidanceSnapshot{
		Schema:      GuidanceSnapshotSchema,
		ID:          id,
		Timestamp:   utc.Format(time.RFC3339Nano),
		Host:        host,
		SourcePath:  filepath.ToSlash(sourcePath),
		PriorDigest: digest,
		Generator:   GuidanceGeneratorID,
		Action:      action,
		Bytes:       len(content),
	}
	encoded, err := json.MarshalIndent(snap, "", "  ")
	if err != nil {
		return GuidanceSnapshot{}, err
	}
	encoded = append(encoded, '\n')
	manifestPath := filepath.Join(storeDir, "manifests", id+".json")
	if err := fsatomic.WriteFileAtomic(manifestPath, encoded, 0o644); err != nil {
		return GuidanceSnapshot{}, err
	}
	return snap, nil
}

func guidanceStoreDir(root string) string {
	return filepath.Join(root, filepath.FromSlash(GuidanceSnapshotDir))
}

func resolveGuidanceTarget(root, rel string) (string, error) {
	if strings.TrimSpace(rel) == "" || filepath.IsAbs(rel) {
		return "", fmt.Errorf("invalid guidance target path %q", rel)
	}
	cleanRoot := filepath.Clean(root)
	target := filepath.Clean(filepath.Join(cleanRoot, filepath.FromSlash(rel)))
	relOut, err := filepath.Rel(cleanRoot, target)
	if err != nil || relOut == "." || relOut == ".." || strings.HasPrefix(relOut, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("guidance target %q escapes workspace root", rel)
	}
	info, err := os.Lstat(target)
	if err == nil {
		if info.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("guidance target %q is a symlink; refusing to overwrite", rel)
		}
		if info.IsDir() {
			return "", fmt.Errorf("guidance target %q is a directory; refusing to overwrite", rel)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	return target, nil
}

func readGuidanceExisting(target string) ([]byte, bool, error) {
	b, err := os.ReadFile(target)
	if errors.Is(err, os.ErrNotExist) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	return b, true, nil
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func isSafeSnapshotID(id string) bool {
	if id == "" || strings.ContainsAny(id, `/\`) || strings.Contains(id, "..") {
		return false
	}
	return filepath.Base(id) == id
}

func isValidSHA256Hex(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}
