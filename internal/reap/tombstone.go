package reap

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const (
	DefaultTombstoneRegistryRel = "docs/reap-tombstones.json"
	DefaultTombstoneMarkdownRel = "docs/REAP-TOMBSTONES.md"
)

func RecordTombstone(opts TombstoneOptions) (TombstoneEntry, error) {
	root := resolveRoot(opts.Root)
	targetRaw := strings.TrimSpace(opts.Target)
	if targetRaw == "" {
		return TombstoneEntry{}, errors.New("tombstone: target is required")
	}
	target := strings.TrimSuffix(normalizeRelPath(root, targetRaw), "/")
	if target == "" || target == "." {
		return TombstoneEntry{}, errors.New("tombstone: target is required")
	}

	summary := strings.TrimSpace(opts.Summary)
	if summary == "" {
		return TombstoneEntry{}, errors.New("tombstone: summary is required")
	}
	reason := strings.TrimSpace(opts.Reason)
	if reason == "" {
		return TombstoneEntry{}, errors.New("tombstone: reason is required")
	}

	now := opts.Now
	if now.IsZero() {
		now = time.Now().UTC()
	}
	dateStr := strings.TrimSpace(opts.Date)
	if dateStr == "" {
		dateStr = now.UTC().Format("2006-01-02")
	} else if _, err := parseDateYYYYMMDD(dateStr); err != nil {
		return TombstoneEntry{}, fmt.Errorf("tombstone: invalid date %q: %w", opts.Date, err)
	}

	kind := strings.TrimSpace(opts.Kind)
	if kind == "" {
		kind = inferTombstoneKind(target)
	}

	commit := strings.TrimSpace(opts.Commit)
	parentCommit := strings.TrimSpace(opts.ParentCommit)

	id := sanitizeID(opts.ID)
	if id == "" {
		id = sanitizeID(dateStr + "-" + target)
	}
	if id == "" {
		return TombstoneEntry{}, errors.New("tombstone: unable to derive id")
	}

	restoreCmd := strings.TrimSpace(opts.RestoreCmd)
	if restoreCmd == "" {
		restoreCmd = defaultTombstoneRestoreCmd(target, commit, parentCommit)
	}

	entry := TombstoneEntry{
		ID:            id,
		Target:        target,
		Kind:          kind,
		Date:          dateStr,
		Commit:        commit,
		ParentCommit:  parentCommit,
		Summary:       summary,
		Reason:        reason,
		Replacement:   strings.TrimSpace(opts.Replacement),
		References:    cleanTombstoneRefs(opts.References),
		ReusableValue: strings.TrimSpace(opts.ReusableValue),
		RestoreCmd:    restoreCmd,
		FilesCount:    opts.FilesCount,
		LinesRemoved:  opts.LinesRemoved,
	}

	regPath := resolveTombstoneRegistryPath(root, opts.Registry)
	reg, err := LoadTombstoneRegistry(regPath)
	if err != nil {
		return TombstoneEntry{}, err
	}

	replaced := false
	for i := range reg.Entries {
		cur := reg.Entries[i]
		if (cur.Target == entry.Target && cur.Commit == entry.Commit) || cur.ID == entry.ID {
			reg.Entries[i] = entry
			replaced = true
			break
		}
	}
	if !replaced {
		reg.Entries = append(reg.Entries, entry)
	}

	sortTombstoneEntries(reg.Entries)

	if err := writeJSONFile(regPath, reg); err != nil {
		return TombstoneEntry{}, err
	}

	if !opts.NoRenderMarkdown {
		mdPath := resolveTombstoneMarkdownPath(root, opts.MarkdownOut)
		if err := os.MkdirAll(filepath.Dir(mdPath), 0o755); err != nil {
			return TombstoneEntry{}, err
		}
		if err := os.WriteFile(mdPath, []byte(RenderTombstoneMarkdown(reg)), 0o644); err != nil {
			return TombstoneEntry{}, err
		}
	}

	return entry, nil
}

func ListTombstones(root, registry, query string) ([]TombstoneEntry, error) {
	r := resolveRoot(root)
	regPath := resolveTombstoneRegistryPath(r, registry)
	if _, err := os.Stat(regPath); errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	reg, err := LoadTombstoneRegistry(regPath)
	if err != nil {
		return nil, err
	}
	q := strings.ToLower(strings.TrimSpace(query))
	if q == "" {
		out := append([]TombstoneEntry(nil), reg.Entries...)
		sortTombstoneEntries(out)
		return out, nil
	}
	var out []TombstoneEntry
	for _, e := range reg.Entries {
		if tombstoneMatchesQuery(e, q) {
			out = append(out, e)
		}
	}
	sortTombstoneEntries(out)
	return out, nil
}

func LoadTombstoneRegistry(path string) (TombstoneRegistry, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return TombstoneRegistry{Schema: SchemaTombstones, Entries: []TombstoneEntry{}}, nil
		}
		return TombstoneRegistry{}, err
	}
	var reg TombstoneRegistry
	if err := json.Unmarshal(data, &reg); err != nil {
		return TombstoneRegistry{}, fmt.Errorf("parse tombstone registry %s: %w", filepath.ToSlash(path), err)
	}
	if reg.Schema == "" {
		reg.Schema = SchemaTombstones
	}
	if reg.Entries == nil {
		reg.Entries = []TombstoneEntry{}
	}
	return reg, nil
}

func RenderTombstoneMarkdown(reg TombstoneRegistry) string {
	entries := append([]TombstoneEntry(nil), reg.Entries...)
	sortTombstoneEntries(entries)

	var b strings.Builder
	b.WriteString("# Reaped Surface Tombstone Ledger\n\n")
	b.WriteString("> Generated from `docs/reap-tombstones.json` by `fak reap tombstone`. Do not hand-edit; update via `fak reap tombstone` or `fak reap apply --tombstone`.\n")
	b.WriteString("> Search: `fak reap tombstone --list --query <term>`.\n\n")

	if len(entries) == 0 {
		b.WriteString("No reaped targets recorded.\n")
		return b.String()
	}

	b.WriteString("| Date | Target | Kind | Why Reaped | Replacement / Refs | Restore |\n")
	b.WriteString("| --- | --- | --- | --- | --- | --- |\n")
	for _, e := range entries {
		replRefs := e.Replacement
		if replRefs == "" {
			replRefs = "—"
		}
		if len(e.References) > 0 {
			if replRefs == "—" {
				replRefs = strings.Join(e.References, ", ")
			} else {
				replRefs += "; refs: " + strings.Join(e.References, ", ")
			}
		}
		fmt.Fprintf(&b, "| %s | `%s` | `%s` | %s | %s | `%s` |\n",
			escapeMarkdownCell(e.Date),
			escapeMarkdownCell(e.Target),
			escapeMarkdownCell(e.Kind),
			escapeMarkdownCell(e.Reason),
			escapeMarkdownCell(replRefs),
			escapeMarkdownCell(e.RestoreCmd),
		)
	}

	b.WriteString("\n## Entries\n")
	for _, e := range entries {
		fmt.Fprintf(&b, "\n### `%s` (%s)\n\n", e.Target, e.Date)
		fmt.Fprintf(&b, "- **ID:** `%s` · **Kind:** `%s`", e.ID, e.Kind)
		if e.FilesCount > 0 || e.LinesRemoved > 0 {
			fmt.Fprintf(&b, " · **Size:** %d file(s), %d line(s)", e.FilesCount, e.LinesRemoved)
		}
		b.WriteByte('\n')
		if e.Commit != "" || e.ParentCommit != "" {
			b.WriteString("- **History:**")
			if e.Commit != "" {
				fmt.Fprintf(&b, " reaped in `%s`", e.Commit)
			}
			if e.ParentCommit != "" {
				fmt.Fprintf(&b, " (parent `%s`)", e.ParentCommit)
			}
			b.WriteByte('\n')
		}
		fmt.Fprintf(&b, "- **What it did:** %s\n", e.Summary)
		fmt.Fprintf(&b, "- **Why reaped:** %s\n", e.Reason)
		if e.Replacement != "" {
			fmt.Fprintf(&b, "- **Replacement:** %s\n", e.Replacement)
		}
		if e.ReusableValue != "" {
			fmt.Fprintf(&b, "- **Reusable value / when to resurrect:** %s\n", e.ReusableValue)
		}
		if len(e.References) > 0 {
			quoted := make([]string, len(e.References))
			for i, ref := range e.References {
				quoted[i] = "`" + ref + "`"
			}
			fmt.Fprintf(&b, "- **References:** %s\n", strings.Join(quoted, ", "))
		}
		fmt.Fprintf(&b, "- **Restore:** `%s`\n", e.RestoreCmd)
	}
	return b.String()
}

func inferTombstoneKind(target string) string {
	switch {
	case strings.HasPrefix(target, "cmd/"):
		return "cmd"
	case strings.HasPrefix(target, "docs/") || strings.HasSuffix(strings.ToLower(target), ".md"):
		return "doc"
	case (strings.HasPrefix(target, "internal/") || strings.HasPrefix(target, "pkg/") || strings.HasPrefix(target, "platform/")) && filepath.Ext(target) == "":
		return "package"
	default:
		return "file"
	}
}

func defaultTombstoneRestoreCmd(target, commit, parentCommit string) string {
	switch {
	case parentCommit != "":
		return fmt.Sprintf("git checkout %s -- %s", parentCommit, target)
	case commit != "":
		return fmt.Sprintf("git checkout %s^ -- %s", commit, target)
	default:
		return fmt.Sprintf("git checkout HEAD -- %s", target)
	}
}

func cleanTombstoneRefs(refs []string) []string {
	if len(refs) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(refs))
	var out []string
	for _, r := range refs {
		trimmed := strings.TrimSpace(r)
		if trimmed == "" {
			continue
		}
		if _, ok := seen[trimmed]; ok {
			continue
		}
		seen[trimmed] = struct{}{}
		out = append(out, trimmed)
	}
	return out
}

func sortTombstoneEntries(entries []TombstoneEntry) {
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].Date != entries[j].Date {
			return entries[i].Date > entries[j].Date
		}
		if entries[i].Target != entries[j].Target {
			return entries[i].Target < entries[j].Target
		}
		return entries[i].ID < entries[j].ID
	})
}

func tombstoneMatchesQuery(e TombstoneEntry, q string) bool {
	fields := []string{
		e.ID,
		e.Target,
		e.Kind,
		e.Date,
		e.Commit,
		e.ParentCommit,
		e.Summary,
		e.Reason,
		e.Replacement,
		e.ReusableValue,
		e.RestoreCmd,
	}
	for _, f := range fields {
		if strings.Contains(strings.ToLower(f), q) {
			return true
		}
	}
	for _, r := range e.References {
		if strings.Contains(strings.ToLower(r), q) {
			return true
		}
	}
	return false
}

func resolveTombstoneRegistryPath(root, registry string) string {
	if strings.TrimSpace(registry) == "" {
		return filepath.Join(root, filepath.FromSlash(DefaultTombstoneRegistryRel))
	}
	if filepath.IsAbs(registry) {
		return registry
	}
	return filepath.Join(root, filepath.FromSlash(registry))
}

func resolveTombstoneMarkdownPath(root, mdOut string) string {
	if strings.TrimSpace(mdOut) == "" {
		return filepath.Join(root, filepath.FromSlash(DefaultTombstoneMarkdownRel))
	}
	if filepath.IsAbs(mdOut) {
		return mdOut
	}
	return filepath.Join(root, filepath.FromSlash(mdOut))
}

func escapeMarkdownCell(s string) string {
	s = strings.ReplaceAll(s, "\r\n", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, "|", "\\|")
	return s
}
