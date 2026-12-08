package hooks

import (
	"context"
	"fmt"
	"os"
	"path"
	"sort"
	"strconv"
	"strings"
)

const (
	deletedPathRefGate        = "DELETED_PATH_REF"
	deletedPathRefMaxFindings = 20
	deletedPathRefMaxRefs     = 5
	deletedPathRefMinBase     = 8
	deletedPathRefMaxRemoved  = 256
)

type deletedPathRefNeedle struct {
	text  string
	owner string
	full  bool
}

type deletedPathRefRef struct {
	path string
	line int
	text string
}

func CheckDeletedPathRef(d *StagedDiff) ([]Finding, error) {
	if d == nil {
		return nil, nil
	}
	removed := deletedPathRefRemoved(d)
	if len(removed) > deletedPathRefMaxRemoved {
		d.NoteCandidates(deletedPathRefGate, 0, fmt.Sprintf("deleted or renamed path(s): %d removed, above the %d-path cap, not searched",
			len(removed), deletedPathRefMaxRemoved))
		return nil, nil
	}
	d.NoteCandidates(deletedPathRefGate, len(removed), "deleted or renamed tracked path(s)")
	if len(removed) == 0 {
		return nil, nil
	}
	if d.run == nil || len(d.IndexPaths) == 0 {
		return nil, ErrCouldNotRun
	}
	hits, err := deletedPathRefSearch(d, removed, deletedPathRefNeedles(d, removed))
	if err != nil {
		return nil, ErrCouldNotRun
	}
	return deletedPathRefFindings(removed, hits), nil
}

func deletedPathRefRemoved(d *StagedDiff) []string {
	surviving := make(map[string]bool, len(d.IndexPaths))
	for _, p := range d.IndexPaths {
		surviving[normalizeSlashPath(p)] = true
	}
	seen := map[string]bool{}
	var out []string
	gone := append(append([]string(nil), d.DeletedPaths...), d.RenamedFromPaths...)
	for _, raw := range gone {
		p := normalizeSlashPath(raw)
		if p == "" || surviving[p] || seen[p] {
			continue
		}
		seen[p] = true
		out = append(out, p)
	}
	sort.Strings(out)
	return out
}

func deletedPathRefNeedles(d *StagedDiff, removed []string) []deletedPathRefNeedle {
	indexBase := make(map[string]bool, len(d.IndexPaths))
	for _, p := range d.IndexPaths {
		indexBase[path.Base(normalizeSlashPath(p))] = true
	}
	removedBase := map[string]int{}
	for _, p := range removed {
		removedBase[path.Base(p)]++
	}
	var out []deletedPathRefNeedle
	for _, p := range removed {
		out = append(out, deletedPathRefNeedle{text: p, owner: p, full: true})
		if strings.Contains(p, "/") {
			out = append(out, deletedPathRefNeedle{text: strings.ReplaceAll(p, "/", `\`), owner: p, full: true})
		}
		b := path.Base(p)
		if len(b) >= deletedPathRefMinBase && len(path.Ext(b)) > 1 && !indexBase[b] && removedBase[b] == 1 {
			out = append(out, deletedPathRefNeedle{text: b, owner: p})
		}
	}
	return out
}

func deletedPathRefSearch(d *StagedDiff, removed []string, needles []deletedPathRefNeedle) (map[string][]deletedPathRefRef, error) {
	ctx := d.gateContext()
	texts := make([]string, 0, len(needles))
	uniq := map[string]bool{}
	for _, n := range needles {
		if !uniq[n.text] {
			uniq[n.text] = true
			texts = append(texts, n.text)
		}
	}
	pat, err := os.CreateTemp("", "fak-dpr-*.txt")
	if err != nil {
		return nil, err
	}
	defer os.Remove(pat.Name())
	if _, err := pat.WriteString(strings.Join(texts, "\n") + "\n"); err != nil {
		pat.Close()
		return nil, err
	}
	if err := pat.Close(); err != nil {
		return nil, err
	}

	staged := d.Treeish == ":" || d.Treeish == ""
	tree := strings.TrimSuffix(d.Treeish, ":")
	args := []string{"grep"}
	if staged {
		args = append(args, "--cached")
	}
	args = append(args, "-z", "-n", "-I", "-F", "-f", pat.Name())
	if !staged {
		args = append(args, tree)
	}
	args = append(args, "--")
	out, code, err := d.run(ctx, d.Root, args...)
	if err != nil {
		return nil, err
	}
	if code == 1 {
		return map[string][]deletedPathRefRef{}, nil
	}
	if code != 0 {
		return nil, fmt.Errorf("git grep exited %d", code)
	}

	removedSet := make(map[string]bool, len(removed))
	for _, p := range removed {
		removedSet[p] = true
	}
	hits := map[string][]deletedPathRefRef{}
	seen := map[string]bool{}
	for _, rec := range strings.Split(out, "\n") {
		name, lineNo, text, ok := splitGrepZRecord(rec)
		if !ok {
			continue
		}
		rel := normalizeSlashPath(name)
		if !staged {
			rel = normalizeSlashPath(strings.TrimPrefix(name, tree+":"))
		}
		if rel == "" || removedSet[rel] || deletedPathRefExcluded(rel) || deletedPathRefCommentOnly(text) {
			continue
		}
		for _, n := range needles {
			if !deletedPathRefBounded(text, n.text, n.full) {
				continue
			}
			key := n.owner + "\x00" + rel + "\x00" + strconv.Itoa(lineNo)
			if seen[key] {
				continue
			}
			seen[key] = true
			hits[n.owner] = append(hits[n.owner], deletedPathRefRef{path: rel, line: lineNo, text: strings.TrimSpace(text)})
		}
	}
	return hits, nil
}

func splitGrepZRecord(rec string) (name string, lineNo int, text string, ok bool) {
	i := strings.IndexByte(rec, 0)
	if i <= 0 {
		return "", 0, "", false
	}
	rest := rec[i+1:]
	j := strings.IndexByte(rest, 0)
	if j < 0 {
		return "", 0, "", false
	}
	n, err := strconv.Atoi(rest[:j])
	if err != nil {
		return "", 0, "", false
	}
	return rec[:i], n, rest[j+1:], true
}

func deletedPathRefFindings(removed []string, hits map[string][]deletedPathRefRef) []Finding {
	var findings []Finding
	omitted := 0
	for _, p := range removed {
		refs := hits[p]
		if len(refs) == 0 {
			continue
		}
		if len(findings) == deletedPathRefMaxFindings {
			omitted++
			continue
		}
		sort.Slice(refs, func(i, j int) bool {
			if refs[i].path != refs[j].path {
				return refs[i].path < refs[j].path
			}
			return refs[i].line < refs[j].line
		})
		findings = append(findings, Finding{
			Gate:   deletedPathRefGate,
			File:   p,
			Detail: deletedPathRefDetail(p, refs),
		})
	}
	if omitted > 0 {
		findings = append(findings, Finding{
			Gate:   deletedPathRefGate,
			Detail: fmt.Sprintf("%d more deleted or renamed path(s) with live references not listed (cap %d)", omitted, deletedPathRefMaxFindings),
		})
	}
	return findings
}

func deletedPathRefDetail(p string, refs []deletedPathRefRef) string {
	shown := make([]string, 0, deletedPathRefMaxRefs)
	for i, r := range refs {
		if i == deletedPathRefMaxRefs {
			break
		}
		shown = append(shown, r.path+":"+strconv.Itoa(r.line))
	}
	more := ""
	if len(refs) > deletedPathRefMaxRefs {
		more = fmt.Sprintf(" (+%d more)", len(refs)-deletedPathRefMaxRefs)
	}
	return fmt.Sprintf(
		"commit removes %s but surviving files still reference it: %s%s; update or remove those references in this commit (ALLOW_DELETED_PATH_REF=1 skips once)",
		p, strings.Join(shown, ", "), more,
	)
}

func deletedPathRefExcluded(p string) bool {
	ext := strings.ToLower(path.Ext(p))
	base := path.Base(p)
	switch ext {
	case ".md", ".markdown", ".rst", ".jsonl", ".tsv", ".csv":
		return true
	}
	if strings.HasPrefix(p, "docs/") || strings.HasPrefix(p, "experiments/") {
		return true
	}
	if strings.HasPrefix(base, "CHANGELOG") || (strings.HasPrefix(base, "llms") && ext == ".txt") {
		return true
	}
	for _, seg := range strings.Split(path.Dir(p), "/") {
		if strings.HasSuffix(seg, ".data") {
			return true
		}
	}
	return false
}

func deletedPathRefCommentOnly(text string) bool {
	t := strings.TrimSpace(text)
	if strings.HasPrefix(t, "//go:") {
		return false
	}
	if t == "*" || strings.HasPrefix(t, "* ") {
		return true
	}
	for _, prefix := range []string{"//", "#", "/*", "<!--", ";"} {
		if strings.HasPrefix(t, prefix) {
			return true
		}
	}
	return false
}

func deletedPathRefBounded(text, needle string, full bool) bool {
	for from := 0; from < len(text); {
		j := strings.Index(text[from:], needle)
		if j < 0 {
			return false
		}
		s := from + j
		e := s + len(needle)
		if !deletedPathRefNameContinues(text, e) && deletedPathRefLeadOK(text, s, full) {
			return true
		}
		from = s + 1
	}
	return false
}

func deletedPathRefLeadOK(text string, s int, full bool) bool {
	if !full {
		return s == 0 || !deletedPathRefLeadByte(text[s-1])
	}
	i := s
	for i > 0 && deletedPathRefPathByte(text[i-1]) {
		i--
	}
	return strings.Trim(text[i:s], "./\\") == ""
}

func deletedPathRefLeadByte(b byte) bool {
	return isASCIIAlnum(b) || b == '_' || b == '.' || b == '-'
}

func deletedPathRefPathByte(b byte) bool {
	return deletedPathRefLeadByte(b) || b == '/' || b == '\\'
}

func deletedPathRefNameContinues(text string, e int) bool {
	if e >= len(text) {
		return false
	}
	if deletedPathRefTrailByte(text[e]) {
		return true
	}
	return text[e] == '.' && e+1 < len(text) && deletedPathRefTrailByte(text[e+1])
}

func deletedPathRefTrailByte(b byte) bool {
	return isASCIIAlnum(b) || b == '_' || b == '-'
}

func isASCIIAlnum(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

func (d *StagedDiff) gateContext() context.Context {
	if d.ctx == nil {
		return context.Background()
	}
	return d.ctx
}
