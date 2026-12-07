package workerworktree

import (
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

const highFileCountSpawnThreshold = 5000

type SpawnStats struct {
	FilesMaterialized int      `json:"files_materialized"`
	DiskBytes         int64    `json:"disk_bytes"`
	DurationMS        int64    `json:"duration_ms"`
	SparseMode        string   `json:"sparse_mode,omitempty"`
	Filesystem        string   `json:"filesystem,omitempty"`
	OnOneDrive        bool     `json:"on_onedrive,omitempty"`
	SupportsCoW       bool     `json:"supports_cow,omitempty"`
	Risks             []string `json:"risks,omitempty"`
}

func detectOnOneDrivePath(path string) bool {
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		return false
	}
	normalized := strings.ReplaceAll(trimmed, "\\", "/")
	for _, seg := range strings.Split(normalized, "/") {
		lower := strings.ToLower(strings.TrimSpace(seg))
		if lower == "onedrive" || strings.HasPrefix(lower, "onedrive - ") || strings.HasPrefix(lower, "onedrive-") {
			return true
		}
	}
	cleanPath := filepath.Clean(trimmed)
	if abs, err := filepath.Abs(cleanPath); err == nil {
		cleanPath = abs
	}
	for _, envKey := range []string{"OneDrive", "OneDriveCommercial", "OneDriveConsumer"} {
		if root := strings.TrimSpace(os.Getenv(envKey)); root != "" {
			cleanRoot := filepath.Clean(root)
			if absRoot, err := filepath.Abs(cleanRoot); err == nil {
				cleanRoot = absRoot
			}
			if isSameOrSubpath(cleanPath, cleanRoot) {
				return true
			}
		}
	}
	return false
}

func isSameOrSubpath(path, root string) bool {
	if runtime.GOOS == "windows" {
		path = strings.ToLower(path)
		root = strings.ToLower(root)
	}
	rel, err := filepath.Rel(root, path)
	if err != nil {
		return false
	}
	if rel == "." {
		return true
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func EvaluateSpawnRisks(fs string, onOneDrive bool, files int, sparseMode string) []string {
	var risks []string
	if strings.EqualFold(strings.TrimSpace(fs), "NTFS") {
		risks = append(risks, "NTFS_NO_COW")
	}
	if onOneDrive {
		risks = append(risks, "ONEDRIVE_SYNC_CONTENTION")
	}
	if files >= highFileCountSpawnThreshold {
		risks = append(risks, "HIGH_FILE_COUNT_SPAWN")
	}
	mode := strings.ToLower(strings.TrimSpace(sparseMode))
	if mode == "full" || mode == "none" || mode == "off" {
		risks = append(risks, "FULL_NON_SPARSE_SPAWN")
	}
	return risks
}

func MeasureSpawnStats(wtPath string, elapsed time.Duration, sparseMode string) *SpawnStats {
	var files int
	var diskBytes int64
	_ = filepath.WalkDir(wtPath, func(_ string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		name := d.Name()
		if name == ".git" || name == ".gocache" || name == ".gotmp" {
			if d.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		if d.IsDir() {
			return nil
		}
		if info, statErr := d.Info(); statErr == nil && info.Mode().IsRegular() {
			files++
			diskBytes += info.Size()
		}
		return nil
	})

	filesystem := detectVolumeFilesystem(wtPath)
	onOneDrive := detectOnOneDrivePath(wtPath)
	supportsCoW := strings.EqualFold(filesystem, "ReFS")
	durationMS := elapsed.Milliseconds()
	if durationMS < 0 {
		durationMS = 0
	}
	return &SpawnStats{
		FilesMaterialized: files,
		DiskBytes:         diskBytes,
		DurationMS:        durationMS,
		SparseMode:        sparseMode,
		Filesystem:        filesystem,
		OnOneDrive:        onOneDrive,
		SupportsCoW:       supportsCoW,
		Risks:             EvaluateSpawnRisks(filesystem, onOneDrive, files, sparseMode),
	}
}
