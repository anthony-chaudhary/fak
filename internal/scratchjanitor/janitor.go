package scratchjanitor

import (
	"bytes"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	DefaultMaxAge    = 168 * time.Hour
	sniffHeaderBytes = 512
)

type Config struct {
	Root       string
	MaxAge     time.Duration
	Now        func() time.Time
	Referenced map[string]bool
	Apply      bool
}

type KindCensus struct {
	Notes       int `json:"notes"`
	Scripts     int `json:"scripts"`
	Transcripts int `json:"transcripts"`
	Binaries    int `json:"binaries"`
	Other       int `json:"other"`
}

type Candidate struct {
	Project        string     `json:"project"`
	Session        string     `json:"session"`
	Path           string     `json:"path"`
	ScratchpadPath string     `json:"scratchpad_path"`
	AgeSeconds     int64      `json:"age_seconds"`
	Files          int        `json:"files"`
	Bytes          int64      `json:"bytes"`
	Kinds          KindCensus `json:"kinds"`
}

type Action struct {
	Action string `json:"action"`
	Path   string `json:"path"`
}

type Result struct {
	Mode       string      `json:"mode"`
	Candidates []Candidate `json:"candidates"`
	Actions    []Action    `json:"actions"`
}

func Scan(cfg Config) (Result, error) {
	result := Result{
		Mode:       "dry-run",
		Candidates: []Candidate{},
		Actions:    []Action{},
	}
	if cfg.Apply {
		result.Mode = "apply"
	}
	if strings.TrimSpace(cfg.Root) == "" {
		return result, fmt.Errorf("root is required")
	}
	if cfg.MaxAge < 0 {
		return result, fmt.Errorf("max age must not be negative")
	}

	root, err := canonicalPath(cfg.Root)
	if err != nil {
		return result, fmt.Errorf("canonicalize root: %w", err)
	}
	referenced, err := canonicalReferences(cfg.Referenced)
	if err != nil {
		return result, err
	}
	now := time.Now
	if cfg.Now != nil {
		now = cfg.Now
	}
	currentTime := now()
	cutoff := currentTime.Add(-cfg.MaxAge)

	projects, err := os.ReadDir(root)
	if err != nil {
		return result, fmt.Errorf("read root %q: %w", root, err)
	}
	for _, projectEntry := range projects {
		if !projectEntry.IsDir() {
			continue
		}
		project := projectEntry.Name()
		projectPath := filepath.Join(root, project)
		sessions, err := os.ReadDir(projectPath)
		if err != nil {
			return result, fmt.Errorf("read project %q: %w", projectPath, err)
		}
		for _, sessionDir := range sessions {
			if !sessionDir.IsDir() {
				continue
			}
			session := sessionDir.Name()
			sessionPath, err := canonicalPath(filepath.Join(projectPath, session))
			if err != nil {
				return result, fmt.Errorf("canonicalize session %q: %w", session, err)
			}
			info, err := sessionDir.Info()
			if err != nil {
				return result, fmt.Errorf("stat session %q: %w", sessionPath, err)
			}
			if !info.ModTime().Before(cutoff) || referenced[sessionPath] {
				continue
			}
			age := currentTime.Sub(info.ModTime())
			candidate := Candidate{
				Project:        project,
				Session:        session,
				Path:           sessionPath,
				ScratchpadPath: sessionPath,
				AgeSeconds:     int64(age / time.Second),
			}
			if !cfg.Apply {
				files, totalBytes, kinds, err := summarizeCandidateDir(sessionPath)
				if err != nil {
					return result, fmt.Errorf("summarize session %q: %w", sessionPath, err)
				}
				candidate.Files = files
				candidate.Bytes = totalBytes
				candidate.Kinds = kinds
			}
			result.Candidates = append(result.Candidates, candidate)
		}
	}

	if !cfg.Apply {
		return result, nil
	}
	for _, candidate := range result.Candidates {
		if err := verifyTwoLevelsBelow(root, candidate.Path); err != nil {
			return result, err
		}
		if err := os.RemoveAll(candidate.Path); err != nil {
			return result, fmt.Errorf("remove %q: %w", candidate.Path, err)
		}
		result.Actions = append(result.Actions, Action{
			Action: "removed",
			Path:   candidate.Path,
		})
	}
	return result, nil
}

func canonicalReferences(paths map[string]bool) (map[string]bool, error) {
	result := make(map[string]bool, len(paths))
	for path, isReferenced := range paths {
		if !isReferenced {
			continue
		}
		canonical, err := canonicalPath(path)
		if err != nil {
			return nil, fmt.Errorf("canonicalize reference %q: %w", path, err)
		}
		result[canonical] = true
	}
	return result, nil
}

func canonicalPath(path string) (string, error) {
	absolute, err := filepath.Abs(filepath.Clean(path))
	if err != nil {
		return "", err
	}
	return filepath.Clean(absolute), nil
}

func verifyTwoLevelsBelow(root, path string) error {
	relative, err := filepath.Rel(root, path)
	if err != nil {
		return fmt.Errorf("verify removal path %q: %w", path, err)
	}
	if relative == "." || filepath.IsAbs(relative) {
		return fmt.Errorf("refuse removal outside root/project/session: %q", path)
	}
	parts := strings.FieldsFunc(relative, func(r rune) bool {
		return r == '/' || r == '\\'
	})
	if len(parts) != 2 || parts[0] == ".." || parts[1] == ".." {
		return fmt.Errorf("refuse removal outside root/project/session: %q", path)
	}
	return nil
}

func summarizeCandidateDir(dir string) (int, int64, KindCensus, error) {
	var (
		files      int
		totalBytes int64
		kinds      KindCensus
	)
	err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() || !d.Type().IsRegular() {
			return nil
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		head, err := readFileHead(path, sniffHeaderBytes)
		if err != nil {
			return err
		}
		files++
		totalBytes += info.Size()
		switch classifyFile(path, head) {
		case "notes":
			kinds.Notes++
		case "scripts":
			kinds.Scripts++
		case "transcripts":
			kinds.Transcripts++
		case "binaries":
			kinds.Binaries++
		default:
			kinds.Other++
		}
		return nil
	})
	if err != nil {
		return 0, 0, KindCensus{}, err
	}
	return files, totalBytes, kinds, nil
}

func readFileHead(path string, maxBytes int) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	buf := make([]byte, maxBytes)
	n, err := f.Read(buf)
	if err != nil && err != io.EOF {
		return nil, err
	}
	return buf[:n], nil
}

func classifyFile(path string, head []byte) string {
	baseLower := strings.ToLower(filepath.Base(path))
	ext := strings.ToLower(filepath.Ext(baseLower))

	if isBinaryMagic(head) || isBinaryExt(ext) {
		return "binaries"
	}
	if bytes.HasPrefix(head, []byte("#!")) || isScriptExt(ext) {
		return "scripts"
	}
	if isTranscriptFile(baseLower, ext) {
		return "transcripts"
	}
	if isNoteExt(ext) {
		return "notes"
	}
	return "other"
}

func isBinaryMagic(head []byte) bool {
	if len(head) == 0 {
		return false
	}
	if bytes.IndexByte(head, 0) >= 0 {
		return true
	}
	prefixes := [][]byte{
		{0x7f, 'E', 'L', 'F'},             // ELF
		{0xfe, 0xed, 0xfa, 0xce},          // Mach-O 32-bit
		{0xfe, 0xed, 0xfa, 0xcf},          // Mach-O 64-bit
		{0xce, 0xfa, 0xed, 0xfe},          // Mach-O 32-bit LE
		{0xcf, 0xfa, 0xed, 0xfe},          // Mach-O 64-bit LE
		{0xca, 0xfe, 0xba, 0xbe},          // Mach-O universal / Java class
		[]byte("%PDF-"),                   // PDF
		{0x89, 'P', 'N', 'G', '\r', '\n'}, // PNG
		{0xff, 0xd8, 0xff},                // JPEG
		[]byte("GIF87a"),                  // GIF87a
		[]byte("GIF89a"),                  // GIF89a
		{'P', 'K', 0x03, 0x04},            // ZIP
		{'P', 'K', 0x05, 0x06},            // ZIP empty
		{0x1f, 0x8b},                      // GZIP
		{0x28, 0xb5, 0x2f, 0xfd},          // ZSTD
		[]byte("SQLite format 3"),         // SQLite
	}
	for _, prefix := range prefixes {
		if bytes.HasPrefix(head, prefix) {
			return true
		}
	}
	return false
}

func isBinaryExt(ext string) bool {
	switch ext {
	case ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".obj", ".lib",
		".wasm", ".pyc", ".class", ".jar",
		".zip", ".gz", ".tgz", ".tar", ".xz", ".zst", ".bz2", ".7z",
		".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf",
		".db", ".sqlite", ".sqlite3", ".parquet", ".safetensors", ".gguf", ".pt", ".pth", ".onnx":
		return true
	default:
		return false
	}
}

func isScriptExt(ext string) bool {
	switch ext {
	case ".sh", ".bash", ".zsh", ".fish", ".ps1", ".psm1", ".bat", ".cmd",
		".py", ".rb", ".pl", ".js", ".mjs", ".cjs", ".ts", ".mts", ".cts",
		".go", ".awk", ".lua":
		return true
	default:
		return false
	}
}

func isTranscriptFile(baseLower, ext string) bool {
	switch ext {
	case ".jsonl", ".ndjson", ".log", ".transcript", ".cast":
		return true
	case ".json":
		return strings.Contains(baseLower, "transcript")
	default:
		return false
	}
}

func isNoteExt(ext string) bool {
	switch ext {
	case ".md", ".markdown", ".txt", ".rst", ".adoc", ".org", ".note", ".notes":
		return true
	default:
		return false
	}
}
