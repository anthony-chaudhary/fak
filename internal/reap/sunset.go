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

func SunsetTarget(opts SunsetOptions) (SunsetEntry, error) {
	root := resolveRoot(opts.Root)
	owner := strings.TrimSpace(opts.Owner)
	if owner == "" {
		return SunsetEntry{}, errors.New("sunset: owner is required")
	}
	targetRaw := strings.TrimSpace(opts.Target)
	if targetRaw == "" {
		return SunsetEntry{}, errors.New("sunset: target is required")
	}
	untilStr := strings.TrimSpace(opts.Until)
	if _, err := parseDateYYYYMMDD(untilStr); err != nil {
		return SunsetEntry{}, fmt.Errorf("sunset: invalid until date %q: %w", opts.Until, err)
	}

	normTarget := normalizeRelPath(root, targetRaw)
	regPath := resolveRegistryPath(root, opts.Registry)

	reg, err := loadSunsetRegistry(regPath)
	if err != nil {
		return SunsetEntry{}, err
	}

	entry := SunsetEntry{
		Target:      normTarget,
		Owner:       owner,
		Until:       untilStr,
		Replacement: strings.TrimSpace(opts.Replacement),
		Reason:      strings.TrimSpace(opts.Reason),
	}

	if opts.Stamp {
		absTarget := filepath.Join(root, filepath.FromSlash(normTarget))
		stamped, err := stampSunsetFile(absTarget, entry)
		if err != nil {
			return SunsetEntry{}, err
		}
		entry.Stamped = stamped
	}

	replaced := false
	for i := range reg.Entries {
		if filepath.ToSlash(reg.Entries[i].Target) == normTarget {
			reg.Entries[i] = entry
			replaced = true
			break
		}
	}
	if !replaced {
		reg.Entries = append(reg.Entries, entry)
	}

	sort.Slice(reg.Entries, func(i, j int) bool {
		if reg.Entries[i].Target != reg.Entries[j].Target {
			return reg.Entries[i].Target < reg.Entries[j].Target
		}
		return reg.Entries[i].Until < reg.Entries[j].Until
	})

	if err := writeJSONFile(regPath, reg); err != nil {
		return SunsetEntry{}, err
	}
	return entry, nil
}

func ListSunsets(root, registry string, now time.Time, expiredOnly bool) ([]SunsetEntry, error) {
	r := resolveRoot(root)
	regPath := resolveRegistryPath(r, registry)
	if _, err := os.Stat(regPath); errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	reg, err := loadSunsetRegistry(regPath)
	if err != nil {
		return nil, err
	}
	if now.IsZero() {
		now = time.Now().UTC()
	}
	nowDay := time.Date(now.UTC().Year(), now.UTC().Month(), now.UTC().Day(), 0, 0, 0, 0, time.UTC)

	var out []SunsetEntry
	for _, e := range reg.Entries {
		if expiredOnly {
			d, err := parseDateYYYYMMDD(e.Until)
			if err != nil || !d.Before(nowDay) {
				continue
			}
		}
		out = append(out, e)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Target < out[j].Target
	})
	return out, nil
}

func parseDateYYYYMMDD(s string) (time.Time, error) {
	t, err := time.Parse("2006-01-02", s)
	if err != nil {
		return time.Time{}, err
	}
	if t.Format("2006-01-02") != s {
		return time.Time{}, fmt.Errorf("expected YYYY-MM-DD, got %q", s)
	}
	return t, nil
}

func resolveRegistryPath(root, registry string) string {
	if strings.TrimSpace(registry) == "" {
		return filepath.Join(root, ".fak", "sunsets.json")
	}
	if filepath.IsAbs(registry) {
		return registry
	}
	return filepath.Join(root, filepath.FromSlash(registry))
}

func loadSunsetRegistry(path string) (SunsetRegistry, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return SunsetRegistry{Schema: SchemaSunset, Entries: []SunsetEntry{}}, nil
		}
		return SunsetRegistry{}, err
	}
	var reg SunsetRegistry
	if err := json.Unmarshal(data, &reg); err != nil {
		return SunsetRegistry{}, fmt.Errorf("parse sunset registry %s: %w", filepath.ToSlash(path), err)
	}
	if reg.Schema == "" {
		reg.Schema = SchemaSunset
	}
	if reg.Entries == nil {
		reg.Entries = []SunsetEntry{}
	}
	return reg, nil
}

func stampSunsetFile(absPath string, entry SunsetEntry) (bool, error) {
	info, err := os.Stat(absPath)
	if err != nil {
		return false, err
	}
	if info.IsDir() {
		return false, fmt.Errorf("cannot stamp directory %s", filepath.ToSlash(absPath))
	}
	ref := entry.Replacement
	if ref == "" {
		ref = "none"
	}
	ext := strings.ToLower(filepath.Ext(absPath))
	var prefix, stampLine string
	switch ext {
	case ".go":
		prefix = "// fak:sunset "
		stampLine = fmt.Sprintf("// fak:sunset owner=%s until=%s replacement=%s", entry.Owner, entry.Until, ref)
	case ".md":
		prefix = "> **Sunset:** "
		stampLine = fmt.Sprintf("> **Sunset:** owner=%s until=%s replacement=%s", entry.Owner, entry.Until, ref)
	default:
		return false, nil
	}

	raw, err := os.ReadFile(absPath)
	if err != nil {
		return false, err
	}
	content := strings.ReplaceAll(string(raw), "\r\n", "\n")
	lines := strings.Split(content, "\n")

	for i, line := range lines {
		if strings.HasPrefix(line, prefix) {
			lines[i] = stampLine
			return true, os.WriteFile(absPath, []byte(strings.Join(lines, "\n")), info.Mode().Perm())
		}
	}

	var updated []string
	inserted := false
	if ext == ".go" {
		for _, line := range lines {
			if !inserted && strings.HasPrefix(line, "package ") {
				updated = append(updated, stampLine)
				inserted = true
			}
			updated = append(updated, line)
		}
	} else {
		for _, line := range lines {
			updated = append(updated, line)
			if !inserted && strings.HasPrefix(line, "# ") {
				updated = append(updated, "", stampLine)
				inserted = true
			}
		}
	}
	if !inserted {
		updated = append([]string{stampLine}, lines...)
	}
	return true, os.WriteFile(absPath, []byte(strings.Join(updated, "\n")), info.Mode().Perm())
}

func normalizeRelPath(root, target string) string {
	cleaned := filepath.Clean(target)
	if filepath.IsAbs(cleaned) {
		absRoot, err := filepath.Abs(root)
		if err == nil {
			if rel, err := filepath.Rel(absRoot, cleaned); err == nil && !strings.HasPrefix(rel, "..") {
				return filepath.ToSlash(rel)
			}
		}
	}
	return filepath.ToSlash(cleaned)
}

func writeJSONFile(path string, v any) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return os.WriteFile(path, data, 0o644)
}
