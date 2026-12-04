package workerworktree

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const (
	maxPreserveReceiptBytes = 16 << 20
	maxPreserveReceiptFiles = 500
)

var preserveSimpleSubdirs = []string{
	"receipts",
	"handoff",
	"test-executions",
}

var preserveRunsSkipDirs = map[string]bool{
	"scratch":  true,
	"gocache":  true,
	".gocache": true,
	"gotmp":    true,
	".gotmp":   true,
	"go-build": true,
}

var preserveRunsExts = map[string]bool{
	".json":  true,
	".jsonl": true,
	".md":    true,
}

type ReceiptPreservationResult struct {
	Moved            int      `json:"moved"`
	SkippedIdentical int      `json:"skipped_identical"`
	Errors           []string `json:"errors,omitempty"`
}

func PreserveWorktreeReceipts(root, worktreePath string) (ReceiptPreservationResult, error) {
	var res ReceiptPreservationResult
	if strings.TrimSpace(root) == "" || strings.TrimSpace(worktreePath) == "" {
		return res, nil
	}
	cleanRoot := filepath.Clean(root)
	cleanWT := filepath.Clean(worktreePath)
	if cleanRoot == cleanWT {
		return res, nil
	}
	wtFak := filepath.Join(cleanWT, ".fak")
	info, err := os.Lstat(wtFak)
	if err != nil || info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return res, nil
	}

	wtTag := sanitizePreserveTag(filepath.Base(cleanWT))
	rootFak := filepath.Join(cleanRoot, ".fak")
	processed := 0

	for _, sub := range preserveSimpleSubdirs {
		if processed >= maxPreserveReceiptFiles {
			break
		}
		srcDir := filepath.Join(wtFak, sub)
		dstDir := filepath.Join(rootFak, sub)
		preserveWalkDir(srcDir, dstDir, wtTag, false, &processed, &res)
	}

	if processed < maxPreserveReceiptFiles {
		preserveWalkDir(filepath.Join(wtFak, "runs"), filepath.Join(rootFak, "runs"), wtTag, true, &processed, &res)
	}

	return res, nil
}

func preserveWalkDir(srcDir, dstDir, wtTag string, runsMode bool, processed *int, res *ReceiptPreservationResult) {
	if *processed >= maxPreserveReceiptFiles {
		return
	}
	info, err := os.Lstat(srcDir)
	if err != nil || info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return
	}
	entries, err := os.ReadDir(srcDir)
	if err != nil {
		res.Errors = append(res.Errors, fmt.Sprintf("read dir %s: %v", srcDir, err))
		return
	}
	for _, entry := range entries {
		if *processed >= maxPreserveReceiptFiles {
			return
		}
		name := entry.Name()
		srcPath := filepath.Join(srcDir, name)
		dstPath := filepath.Join(dstDir, name)
		linfo, lerr := os.Lstat(srcPath)
		if lerr != nil || linfo.Mode()&os.ModeSymlink != 0 {
			continue
		}
		if linfo.IsDir() {
			if runsMode && preserveRunsSkipDirs[strings.ToLower(name)] {
				continue
			}
			preserveWalkDir(srcPath, dstPath, wtTag, runsMode, processed, res)
			continue
		}
		if !linfo.Mode().IsRegular() || linfo.Size() > maxPreserveReceiptBytes {
			continue
		}
		if runsMode && !preserveRunsExts[strings.ToLower(filepath.Ext(name))] {
			continue
		}
		*processed++
		relocateReceiptFile(srcPath, dstPath, wtTag, linfo, res)
	}
}

func relocateReceiptFile(srcPath, dstPath, wtTag string, srcInfo os.FileInfo, res *ReceiptPreservationResult) {
	srcBytes, err := os.ReadFile(srcPath)
	if err != nil {
		res.Errors = append(res.Errors, fmt.Sprintf("read %s: %v", srcPath, err))
		return
	}
	target := resolvePreserveTarget(dstPath, srcBytes, wtTag, res)
	if target == "" {
		_ = os.Remove(srcPath)
		return
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		res.Errors = append(res.Errors, fmt.Sprintf("mkdir %s: %v", filepath.Dir(target), err))
		return
	}
	tmp := fmt.Sprintf("%s.tmp.%d", target, os.Getpid())
	if err := os.WriteFile(tmp, srcBytes, srcInfo.Mode().Perm()); err != nil {
		res.Errors = append(res.Errors, fmt.Sprintf("write %s: %v", tmp, err))
		return
	}
	_ = os.Chtimes(tmp, srcInfo.ModTime(), srcInfo.ModTime())
	if err := os.Rename(tmp, target); err != nil {
		_ = os.Remove(tmp)
		res.Errors = append(res.Errors, fmt.Sprintf("rename %s -> %s: %v", tmp, target, err))
		return
	}
	_ = os.Remove(srcPath)
	res.Moved++
}

func resolvePreserveTarget(dstPath string, srcBytes []byte, wtTag string, res *ReceiptPreservationResult) string {
	existing, err := os.ReadFile(dstPath)
	if os.IsNotExist(err) {
		return dstPath
	}
	if err != nil {
		return ""
	}
	if bytes.Equal(existing, srcBytes) {
		res.SkippedIdentical++
		return ""
	}
	ext := filepath.Ext(dstPath)
	stem := strings.TrimSuffix(dstPath, ext)
	alt := fmt.Sprintf("%s.from-%s%s", stem, wtTag, ext)
	altBytes, altErr := os.ReadFile(alt)
	if os.IsNotExist(altErr) {
		return alt
	}
	if altErr == nil && bytes.Equal(altBytes, srcBytes) {
		res.SkippedIdentical++
		return ""
	}
	return ""
}

func sanitizePreserveTag(name string) string {
	var b strings.Builder
	for _, r := range name {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			b.WriteRune(r)
		} else {
			b.WriteByte('-')
		}
	}
	out := strings.Trim(b.String(), "-")
	if out == "" {
		return "worktree"
	}
	return out
}
