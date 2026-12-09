package injectionhunt

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

const defaultMaxFileBytes int64 = 2 * 1024 * 1024

var defaultExcludeDirs = map[string]bool{
	".git":         true,
	".worktrees":   true,
	".fak":         true,
	"node_modules": true,
	"vendor":       true,
	"_scratch":     true,
}

func ScanBytes(path string, data []byte, opts Options) ([]Finding, error) {
	if isBinaryBytes(data) {
		return nil, nil
	}
	downgraded := classifyPath(path) != ""
	catFilter := makeCategorySet(opts.Categories)
	minRank := opts.MinSeverity.Rank()

	var out []Finding
	for _, rule := range builtinRules {
		if len(catFilter) > 0 && !catFilter[rule.Category] {
			continue
		}
		if minRank > 0 && rule.Severity.Rank() < minRank {
			continue
		}
		if rule.PathCheck != nil && !rule.PathCheck(path) {
			continue
		}
		var matched []Finding
		if rule.RuneCheck != nil {
			matched = scanRuneRule(rule, path, data, downgraded, opts)
		} else if rule.Regex != nil {
			matched = scanRegexRule(rule, path, data, downgraded, opts)
		}
		out = append(out, matched...)
		if opts.MaxFindings > 0 && len(out) >= opts.MaxFindings {
			out = out[:opts.MaxFindings]
			break
		}
	}

	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Line != out[j].Line {
			return out[i].Line < out[j].Line
		}
		if out[i].ByteOffset != out[j].ByteOffset {
			return out[i].ByteOffset < out[j].ByteOffset
		}
		return out[i].RuleID < out[j].RuleID
	})
	return out, nil
}

func ScanDir(root string, opts Options) (*Report, error) {
	start := time.Now()
	info, err := os.Stat(root)
	if err != nil {
		return nil, err
	}
	report := newReport(root)
	maxBytes := opts.MaxFileBytes
	if maxBytes <= 0 {
		maxBytes = defaultMaxFileBytes
	}
	excluded := makeExcludeSet(opts.ExcludeDirs)

	if !info.IsDir() {
		if err := scanSingleFile(root, filepath.Base(root), maxBytes, opts, report); err != nil {
			return nil, err
		}
		report.DurationMS = time.Since(start).Milliseconds()
		return report, nil
	}

	err = filepath.WalkDir(root, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			if p == root {
				return walkErr
			}
			return nil
		}
		name := d.Name()
		if d.IsDir() {
			if p != root && excluded[strings.ToLower(name)] {
				return filepath.SkipDir
			}
			return nil
		}
		if !d.Type().IsRegular() {
			return nil
		}
		rel, err := filepath.Rel(root, p)
		if err != nil {
			rel = p
		}
		rel = filepath.ToSlash(rel)
		_ = scanSingleFile(p, rel, maxBytes, opts, report)
		if opts.MaxFindings > 0 && len(report.Findings) >= opts.MaxFindings {
			return fs.SkipAll
		}
		return nil
	})
	if err != nil && !errors.Is(err, fs.SkipAll) {
		return nil, err
	}
	report.DurationMS = time.Since(start).Milliseconds()
	return report, nil
}

func scanSingleFile(absPath, displayPath string, maxBytes int64, opts Options, report *Report) error {
	fi, err := os.Stat(absPath)
	if err != nil {
		return err
	}
	if fi.Size() > maxBytes {
		return nil
	}
	data, err := os.ReadFile(absPath)
	if err != nil {
		return err
	}
	if isBinaryBytes(data) {
		return nil
	}
	report.ScannedFiles++
	findings, err := ScanBytes(displayPath, data, opts)
	if err != nil {
		return err
	}
	appendReportFindings(report, findings, opts)
	return nil
}

func ScanTranscript(path string, opts Options) (*Report, error) {
	start := time.Now()
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	report := newReport(path)
	report.ScannedTranscripts = 1

	reader := bufio.NewReaderSize(f, 64*1024)
	lineNum := 0
	for {
		lineBytes, err := reader.ReadBytes('\n')
		if len(lineBytes) > 0 {
			lineNum++
			trimmed := bytes.TrimSpace(lineBytes)
			if len(trimmed) > 0 {
				text := extractTranscriptText(trimmed)
				if text != "" {
					findings, scanErr := ScanBytes(filepath.Base(path), []byte(text), opts)
					if scanErr != nil {
						return nil, scanErr
					}
					for i := range findings {
						findings[i].File = path
						findings[i].Line = lineNum
					}
					appendReportFindings(report, findings, opts)
					if opts.MaxFindings > 0 && len(report.Findings) >= opts.MaxFindings {
						break
					}
				}
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return nil, err
		}
	}
	report.DurationMS = time.Since(start).Milliseconds()
	return report, nil
}

func ScanGitCommits(root string, lastN int, opts Options) (*Report, error) {
	start := time.Now()
	if lastN <= 0 {
		lastN = 10
	}
	cmd := exec.Command("git", "-C", root, "log", "-n", strconv.Itoa(lastN), "-p", "--no-color")
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg == "" {
			msg = err.Error()
		}
		return nil, fmt.Errorf("git log failed: %s", msg)
	}

	report := newReport(root)
	var currentCommit string
	var currentFile string
	var buf strings.Builder

	flush := func() error {
		if currentFile == "" || buf.Len() == 0 {
			buf.Reset()
			return nil
		}
		findings, err := ScanBytes(currentFile, []byte(buf.String()), opts)
		buf.Reset()
		if err != nil {
			return err
		}
		for i := range findings {
			if currentCommit != "" {
				findings[i].File = currentCommit + ":" + currentFile
			}
		}
		appendReportFindings(report, findings, opts)
		return nil
	}

	scanner := bufio.NewScanner(&stdout)
	scanner.Buffer(make([]byte, 64*1024), 8*1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "commit ") {
			if err := flush(); err != nil {
				return nil, err
			}
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				currentCommit = fields[1]
				if len(currentCommit) > 12 {
					currentCommit = currentCommit[:12]
				}
			}
			currentFile = ""
			report.ScannedCommits++
			continue
		}
		if strings.HasPrefix(line, "+++ b/") {
			if err := flush(); err != nil {
				return nil, err
			}
			currentFile = strings.TrimPrefix(line, "+++ b/")
			continue
		}
		if strings.HasPrefix(line, "+++ /dev/null") {
			if err := flush(); err != nil {
				return nil, err
			}
			currentFile = ""
			continue
		}
		if strings.HasPrefix(line, "+") && !strings.HasPrefix(line, "+++") {
			buf.WriteString(line[1:])
			buf.WriteByte('\n')
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if err := flush(); err != nil {
		return nil, err
	}
	report.DurationMS = time.Since(start).Milliseconds()
	return report, nil
}

func MergeReports(root string, reports ...*Report) *Report {
	out := newReport(root)
	for _, r := range reports {
		if r == nil {
			continue
		}
		out.ScannedFiles += r.ScannedFiles
		out.ScannedCommits += r.ScannedCommits
		out.ScannedTranscripts += r.ScannedTranscripts
		out.DurationMS += r.DurationMS
		for _, f := range r.Findings {
			out.Findings = append(out.Findings, f)
			if f.Blocking {
				out.BlockingFindings++
			}
			out.BySeverity[f.Severity]++
			out.ByCategory[f.Category]++
		}
	}
	return out
}

func newReport(root string) *Report {
	return &Report{
		Root:       root,
		Findings:   []Finding{},
		BySeverity: make(map[Severity]int),
		ByCategory: make(map[Category]int),
	}
}

func appendReportFindings(report *Report, findings []Finding, opts Options) {
	for _, f := range findings {
		if f.Downgraded && !opts.IncludeDowngraded && !opts.Strict {
			continue
		}
		if opts.MaxFindings > 0 && len(report.Findings) >= opts.MaxFindings {
			return
		}
		report.Findings = append(report.Findings, f)
		if f.Blocking {
			report.BlockingFindings++
		}
		report.BySeverity[f.Severity]++
		report.ByCategory[f.Category]++
	}
}

func extractTranscriptText(raw []byte) string {
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return string(raw)
	}
	var parts []string
	collectStrings(v, &parts)
	return strings.Join(parts, "\n")
}

func collectStrings(v any, out *[]string) {
	switch val := v.(type) {
	case string:
		if val != "" {
			*out = append(*out, val)
		}
	case []any:
		for _, item := range val {
			collectStrings(item, out)
		}
	case map[string]any:
		keys := make([]string, 0, len(val))
		for k := range val {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			collectStrings(val[k], out)
		}
	}
}

func classifyPath(path string) string {
	if path == "" {
		return ""
	}
	norm := "/" + strings.TrimPrefix(filepath.ToSlash(strings.ToLower(path)), "./")
	base := filepath.Base(norm)

	if strings.HasSuffix(base, "_test.go") ||
		strings.Contains(base, ".test.") ||
		strings.Contains(base, ".spec.") ||
		strings.Contains(norm, "/testdata/") ||
		strings.Contains(norm, "/fixtures/") ||
		strings.Contains(norm, "/tests/") ||
		strings.Contains(norm, "/test/") {
		return "test_fixture"
	}

	if strings.Contains(norm, "/injectionhunt/") ||
		strings.Contains(norm, "/rules/") ||
		base == "rules.go" {
		return "scanner_rule"
	}

	if strings.Contains(norm, "/docs/") ||
		strings.Contains(norm, "/examples/") {
		return "docs_example"
	}
	return ""
}

func isBinaryBytes(data []byte) bool {
	limit := len(data)
	if limit > 8192 {
		limit = 8192
	}
	return bytes.IndexByte(data[:limit], 0) >= 0
}

func makeCategorySet(cats []Category) map[Category]bool {
	if len(cats) == 0 {
		return nil
	}
	m := make(map[Category]bool, len(cats))
	for _, c := range cats {
		m[c] = true
	}
	return m
}

func makeExcludeSet(extra []string) map[string]bool {
	m := make(map[string]bool, len(defaultExcludeDirs)+len(extra))
	for k, v := range defaultExcludeDirs {
		m[k] = v
	}
	for _, d := range extra {
		d = strings.ToLower(strings.TrimSpace(d))
		if d != "" {
			m[d] = true
		}
	}
	return m
}

func lineColAt(data []byte, offset int) (int, int) {
	if offset < 0 {
		offset = 0
	}
	if offset > len(data) {
		offset = len(data)
	}
	prefix := data[:offset]
	line := bytes.Count(prefix, []byte{'\n'}) + 1
	lastNL := bytes.LastIndexByte(prefix, '\n')
	lineStart := 0
	if lastNL >= 0 {
		lineStart = lastNL + 1
	}
	col := utf8.RuneCount(data[lineStart:offset]) + 1
	return line, col
}

func contextSnippet(data []byte, start, end int) string {
	lineStart := bytes.LastIndexByte(data[:start], '\n')
	if lineStart < 0 {
		lineStart = 0
	} else {
		lineStart++
	}
	lineEnd := bytes.IndexByte(data[end:], '\n')
	if lineEnd < 0 {
		lineEnd = len(data)
	} else {
		lineEnd = end + lineEnd
	}
	s := strings.TrimSpace(string(data[lineStart:lineEnd]))
	if len(s) > 200 {
		s = s[:197] + "..."
	}
	return s
}
