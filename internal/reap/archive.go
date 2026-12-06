package reap

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

func ArchiveTargets(opts ArchiveOptions, targets []string) (ArchiveManifest, error) {
	root := resolveRoot(opts.Root)
	reason := strings.TrimSpace(opts.Reason)
	if reason == "" {
		return ArchiveManifest{}, errors.New("archive: reason is required")
	}
	if len(targets) == 0 {
		return ArchiveManifest{}, errors.New("archive: at least one target is required")
	}

	checks, err := CheckTargets(CheckOptions{Root: root, PeerRoot: opts.PeerRoot}, targets)
	if err != nil {
		return ArchiveManifest{}, err
	}
	for _, c := range checks {
		if c.Verdict == VerdictBlocked {
			return ArchiveManifest{}, fmt.Errorf("archive: target %s is BLOCKED (%s)", c.Target, c.Reason)
		}
		if hasLiveGoImporters(c) && strings.TrimSpace(opts.ForceReason) == "" {
			return ArchiveManifest{}, fmt.Errorf("archive: target %s has live .go importers (%s); provide ForceReason to override", c.Target, c.Reason)
		}
	}

	files, err := collectTargetFiles(root, targets)
	if err != nil {
		return ArchiveManifest{}, err
	}
	if len(files) == 0 {
		return ArchiveManifest{}, errors.New("archive: no files found for targets")
	}

	now := opts.Now
	if now.IsZero() {
		now = time.Now().UTC()
	}
	id := sanitizeID(opts.ID)
	if id == "" {
		id = fmt.Sprintf("%s-%04d", now.UTC().Format("150405"), now.UTC().UnixNano()%10000)
	}

	archiveDirRel := resolveArchiveDirRel(opts.ArchiveDir)
	bundleRel := filepath.ToSlash(filepath.Join(archiveDirRel, fmt.Sprintf("%s-%s", now.UTC().Format("2006-01-02"), id)))
	bundleAbs := resolvePathUnderRoot(root, bundleRel)

	manifest := ArchiveManifest{
		Schema:      SchemaArchive,
		ID:          id,
		CreatedAt:   now.UTC().Format(time.RFC3339),
		Reason:      reason,
		ForceReason: strings.TrimSpace(opts.ForceReason),
		Files:       make([]ArchivedFile, 0, len(files)),
	}

	for _, rel := range files {
		srcAbs := filepath.Join(root, filepath.FromSlash(rel))
		data, err := os.ReadFile(srcAbs)
		if err != nil {
			return ArchiveManifest{}, err
		}
		info, err := os.Stat(srcAbs)
		if err != nil {
			return ArchiveManifest{}, err
		}

		dstRel := filepath.ToSlash(filepath.Join(bundleRel, rel))
		dstAbs := filepath.Join(bundleAbs, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(dstAbs), 0o755); err != nil {
			return ArchiveManifest{}, err
		}
		if err := os.WriteFile(dstAbs, data, info.Mode().Perm()); err != nil {
			return ArchiveManifest{}, err
		}
		if err := os.Remove(srcAbs); err != nil {
			return ArchiveManifest{}, err
		}

		tombstone := false
		if opts.LeaveTombstone && strings.EqualFold(filepath.Ext(rel), ".md") {
			stub := fmt.Sprintf("# Archived: %s\nMoved to `%s` on %s (%s).\nRestore: `fak reap restore %s`\n",
				rel, dstRel, now.UTC().Format("2006-01-02"), reason, id)
			if err := os.WriteFile(srcAbs, []byte(stub), 0o644); err != nil {
				return ArchiveManifest{}, err
			}
			tombstone = true
		}

		manifest.Files = append(manifest.Files, ArchivedFile{
			OriginalPath: rel,
			ArchivedPath: dstRel,
			SHA256:       sha256Hex(data),
			Size:         int64(len(data)),
			Tombstone:    tombstone,
		})
	}

	pruneEmptyDirs(root, files)

	manifestRel := filepath.ToSlash(filepath.Join(bundleRel, "MANIFEST.json"))
	manifestAbs := filepath.Join(bundleAbs, "MANIFEST.json")
	if err := writeJSONFile(manifestAbs, manifest); err != nil {
		return ArchiveManifest{}, err
	}

	idxAbs := filepath.Join(resolvePathUnderRoot(root, archiveDirRel), "INDEX.json")
	idx, err := loadArchiveIndex(idxAbs)
	if err != nil {
		return ArchiveManifest{}, err
	}
	idx.Entries = append(idx.Entries, ArchiveIndexEntry{
		ID:           id,
		CreatedAt:    manifest.CreatedAt,
		Reason:       reason,
		ManifestPath: manifestRel,
		FileCount:    len(manifest.Files),
	})
	if err := writeJSONFile(idxAbs, idx); err != nil {
		return ArchiveManifest{}, err
	}

	if opts.LeaveTombstone {
		for _, t := range targets {
			normTarget := strings.TrimSuffix(normalizeRelPath(root, t), "/")
			if normTarget == "" {
				continue
			}
			fileCount := 0
			for _, f := range manifest.Files {
				if f.OriginalPath == normTarget || strings.HasPrefix(f.OriginalPath, normTarget+"/") {
					fileCount++
				}
			}
			if fileCount == 0 {
				fileCount = len(manifest.Files)
			}
			if _, err := RecordTombstone(TombstoneOptions{
				Root:          root,
				Registry:      opts.TombstoneRegistry,
				Target:        normTarget,
				Summary:       "Archived " + normTarget,
				Reason:        reason,
				Replacement:   bundleRel,
				ReusableValue: "Full byte-identical copy preserved in " + bundleRel,
				RestoreCmd:    "fak reap restore " + id,
				FilesCount:    fileCount,
				Now:           now,
			}); err != nil {
				return ArchiveManifest{}, err
			}
		}
	}

	return manifest, nil
}

func RestoreArchive(opts RestoreOptions, id string) (RestoreResult, error) {
	root := resolveRoot(opts.Root)
	id = strings.TrimSpace(id)
	if id == "" {
		return RestoreResult{}, errors.New("restore: archive id is required")
	}

	archiveDirRel := resolveArchiveDirRel(opts.ArchiveDir)
	idxAbs := filepath.Join(resolvePathUnderRoot(root, archiveDirRel), "INDEX.json")
	idx, err := loadArchiveIndex(idxAbs)
	if err != nil {
		return RestoreResult{}, err
	}

	entryIdx := -1
	for i := range idx.Entries {
		if idx.Entries[i].ID == id {
			entryIdx = i
			break
		}
	}
	if entryIdx < 0 {
		return RestoreResult{}, fmt.Errorf("restore: archive %q not found", id)
	}

	manifestAbs := resolvePathUnderRoot(root, idx.Entries[entryIdx].ManifestPath)
	rawManifest, err := os.ReadFile(manifestAbs)
	if err != nil {
		return RestoreResult{}, fmt.Errorf("restore: read manifest: %w", err)
	}
	var manifest ArchiveManifest
	if err := json.Unmarshal(rawManifest, &manifest); err != nil {
		return RestoreResult{}, fmt.Errorf("restore: parse manifest: %w", err)
	}

	payloads := make(map[string][]byte, len(manifest.Files))
	for _, f := range manifest.Files {
		archAbs := resolvePathUnderRoot(root, f.ArchivedPath)
		data, err := os.ReadFile(archAbs)
		if err != nil {
			return RestoreResult{}, fmt.Errorf("restore: read archived file %s: %w", f.ArchivedPath, err)
		}
		if got := sha256Hex(data); got != f.SHA256 {
			return RestoreResult{}, fmt.Errorf("restore: sha256 mismatch for %s (got %s, want %s)", f.ArchivedPath, got, f.SHA256)
		}
		origAbs := resolvePathUnderRoot(root, f.OriginalPath)
		if !opts.Overwrite {
			if _, err := os.Stat(origAbs); err == nil {
				return RestoreResult{}, fmt.Errorf("restore: destination %s already exists (use Overwrite=true)", f.OriginalPath)
			}
		}
		payloads[f.OriginalPath] = data
	}

	restoredFiles := make([]string, 0, len(manifest.Files))
	for _, f := range manifest.Files {
		origAbs := resolvePathUnderRoot(root, f.OriginalPath)
		if err := os.MkdirAll(filepath.Dir(origAbs), 0o755); err != nil {
			return RestoreResult{}, err
		}
		if err := os.WriteFile(origAbs, payloads[f.OriginalPath], 0o644); err != nil {
			return RestoreResult{}, err
		}
		restoredFiles = append(restoredFiles, f.OriginalPath)
	}

	now := opts.Now
	if now.IsZero() {
		now = time.Now().UTC()
	}
	restoredAt := now.UTC().Format(time.RFC3339)

	manifest.Restored = true
	manifest.RestoredAt = restoredAt
	if err := writeJSONFile(manifestAbs, manifest); err != nil {
		return RestoreResult{}, err
	}

	idx.Entries[entryIdx].Restored = true
	idx.Entries[entryIdx].RestoredAt = restoredAt
	if err := writeJSONFile(idxAbs, idx); err != nil {
		return RestoreResult{}, err
	}

	return RestoreResult{
		ID:            id,
		RestoredFiles: restoredFiles,
		RestoredAt:    restoredAt,
	}, nil
}

func ListArchives(root, archiveDir string) (ArchiveIndex, error) {
	r := resolveRoot(root)
	idxAbs := filepath.Join(resolvePathUnderRoot(r, resolveArchiveDirRel(archiveDir)), "INDEX.json")
	return loadArchiveIndex(idxAbs)
}

func hasLiveGoImporters(c CheckResult) bool {
	for _, r := range c.Refs {
		if r.Kind == "go_import" || strings.HasSuffix(strings.ToLower(r.File), ".go") {
			return true
		}
	}
	return false
}

func resolveArchiveDirRel(archiveDir string) string {
	if strings.TrimSpace(archiveDir) == "" {
		return ".archive"
	}
	return filepath.ToSlash(filepath.Clean(archiveDir))
}

func resolvePathUnderRoot(root, relOrAbs string) string {
	if filepath.IsAbs(relOrAbs) {
		return filepath.Clean(relOrAbs)
	}
	return filepath.Join(root, filepath.FromSlash(relOrAbs))
}

func loadArchiveIndex(path string) (ArchiveIndex, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return ArchiveIndex{Schema: SchemaArchiveIndex, Entries: []ArchiveIndexEntry{}}, nil
		}
		return ArchiveIndex{}, err
	}
	var idx ArchiveIndex
	if err := json.Unmarshal(data, &idx); err != nil {
		return ArchiveIndex{}, fmt.Errorf("parse archive index %s: %w", filepath.ToSlash(path), err)
	}
	if idx.Schema == "" {
		idx.Schema = SchemaArchiveIndex
	}
	if idx.Entries == nil {
		idx.Entries = []ArchiveIndexEntry{}
	}
	return idx, nil
}

func sanitizeID(id string) string {
	s := strings.TrimSpace(id)
	if s == "" {
		return ""
	}
	s = strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			return r
		}
		return '-'
	}, s)
	return strings.Trim(s, "-")
}

func collectTargetFiles(root string, targets []string) ([]string, error) {
	seen := make(map[string]struct{})
	for _, t := range targets {
		norm := normalizeRelPath(root, t)
		abs := resolvePathUnderRoot(root, norm)
		info, err := os.Stat(abs)
		if err != nil {
			return nil, err
		}
		if !info.IsDir() {
			seen[norm] = struct{}{}
			continue
		}
		err = filepath.WalkDir(abs, func(p string, d os.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if d.IsDir() {
				return nil
			}
			rel := normalizeRelPath(root, p)
			seen[rel] = struct{}{}
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	out := make([]string, 0, len(seen))
	for k := range seen {
		out = append(out, k)
	}
	sort.Strings(out)
	return out, nil
}

func pruneEmptyDirs(root string, removedFiles []string) {
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return
	}
	dirs := make(map[string]struct{})
	for _, rel := range removedFiles {
		dir := filepath.Dir(filepath.Join(absRoot, filepath.FromSlash(rel)))
		for dir != absRoot && strings.HasPrefix(dir, absRoot) {
			dirs[dir] = struct{}{}
			parent := filepath.Dir(dir)
			if parent == dir {
				break
			}
			dir = parent
		}
	}
	sorted := make([]string, 0, len(dirs))
	for d := range dirs {
		sorted = append(sorted, d)
	}
	sort.Slice(sorted, func(i, j int) bool {
		return len(sorted[i]) > len(sorted[j])
	})
	for _, d := range sorted {
		entries, err := os.ReadDir(d)
		if err == nil && len(entries) == 0 {
			_ = os.Remove(d)
		}
	}
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
