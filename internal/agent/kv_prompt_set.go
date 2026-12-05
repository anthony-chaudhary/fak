package agent

import (
	"bufio"
	"bytes"
	"context"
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

const defaultKVPromptTenant = "serve-local"

type KVPromptSet struct {
	Version    int                `json:"version"`
	SourcePath string             `json:"source_path,omitempty"`
	Signature  string             `json:"signature"`
	Entries    []KVPromptSetEntry `json:"entries"`
}

type KVPromptSetEntry struct {
	ID                  string    `json:"id"`
	Tenant              string    `json:"tenant,omitempty"`
	Agent               string    `json:"agent,omitempty"`
	Instructions        string    `json:"instructions,omitempty"`
	InstructionsFile    string    `json:"instructions_file,omitempty"`
	SystemBlocks        []string  `json:"system_blocks,omitempty"`
	IncludeDefaultTools bool      `json:"include_default_tools,omitempty"`
	Tools               []ToolDef `json:"tools,omitempty"`
	Priority            int       `json:"priority,omitempty"`
	Fresh               bool      `json:"fresh,omitempty"`
}

type KVPromptSetEntryReport struct {
	ID              string        `json:"id"`
	Tenant          string        `json:"tenant,omitempty"`
	Agent           string        `json:"agent,omitempty"`
	Identity        string        `json:"identity,omitempty"`
	Status          string        `json:"status"`
	Reason          string        `json:"reason,omitempty"`
	RestoredTokens  int           `json:"restored_tokens,omitempty"`
	PrefilledTokens int           `json:"prefilled_tokens,omitempty"`
	SourceTier      string        `json:"source_tier,omitempty"`
	DiskOutcome     string        `json:"disk_outcome,omitempty"`
	Duration        time.Duration `json:"duration_ns,omitempty"`
}

type KVPromptSetReport struct {
	Signature        string                   `json:"signature"`
	Total            int                      `json:"total"`
	Warmed           int                      `json:"warmed"`
	RestoredFromDisk int                      `json:"restored_from_disk"`
	PrefilledFresh   int                      `json:"prefilled_fresh"`
	Unchanged        int                      `json:"unchanged"`
	Failed           int                      `json:"failed"`
	Duration         time.Duration            `json:"duration_ns"`
	Entries          []KVPromptSetEntryReport `json:"entries,omitempty"`
}

type WarmPromptSetWarmer interface {
	DeriveWarmPrefix(tenant, agent string, in WarmPrefixInputs) (WarmPrefixSpec, error)
	SetWarmPrefixInputs(in WarmPrefixInputs)
	WarmPrefix(ctx context.Context, spec WarmPrefixSpec) (WarmReceipt, error)
}

func LoadKVPromptSet(path string) (KVPromptSet, error) {
	cleanPath := strings.TrimSpace(path)
	if cleanPath == "" {
		return KVPromptSet{}, errors.New("kv prompt set: empty path")
	}
	info, err := os.Stat(cleanPath)
	if err != nil {
		return KVPromptSet{}, fmt.Errorf("kv prompt set: stat %s: %w", cleanPath, err)
	}

	version := 1
	var entries []KVPromptSetEntry

	if info.IsDir() {
		entries, err = loadKVPromptSetDir(cleanPath)
		if err != nil {
			return KVPromptSet{}, err
		}
	} else {
		ext := strings.ToLower(filepath.Ext(cleanPath))
		baseDir := filepath.Dir(cleanPath)
		switch ext {
		case ".md", ".txt":
			raw, readErr := os.ReadFile(cleanPath)
			if readErr != nil {
				return KVPromptSet{}, fmt.Errorf("kv prompt set: read %s: %w", cleanPath, readErr)
			}
			entries = []KVPromptSetEntry{{
				ID:                  filepath.Base(cleanPath),
				Instructions:        string(raw),
				IncludeDefaultTools: true,
			}}
		case ".jsonl":
			entries, err = loadKVPromptSetJSONL(cleanPath, baseDir)
			if err != nil {
				return KVPromptSet{}, err
			}
		default:
			raw, readErr := os.ReadFile(cleanPath)
			if readErr != nil {
				return KVPromptSet{}, fmt.Errorf("kv prompt set: read %s: %w", cleanPath, readErr)
			}
			var loadedVersion int
			loadedVersion, entries, err = parseKVPromptSetJSON(raw, baseDir)
			if err != nil {
				return KVPromptSet{}, fmt.Errorf("kv prompt set: parse %s: %w", cleanPath, err)
			}
			if loadedVersion > 0 {
				version = loadedVersion
			}
		}
	}

	set, err := ComputeKVPromptSetSignature(entries)
	if err != nil {
		return KVPromptSet{}, err
	}
	set.Version = version
	set.SourcePath = cleanPath
	return set, nil
}

func ComputeKVPromptSetSignature(entries []KVPromptSetEntry) (KVPromptSet, error) {
	if len(entries) == 0 {
		return KVPromptSet{}, errors.New("kv prompt set: entries must not be empty")
	}
	normalized := make([]KVPromptSetEntry, len(entries))
	for i, entry := range entries {
		entry.ID = strings.TrimSpace(entry.ID)
		if entry.ID == "" {
			entry.ID = fmt.Sprintf("entry-%d", i)
		}
		entry.Tenant = strings.TrimSpace(entry.Tenant)
		if entry.Tenant == "" {
			entry.Tenant = defaultKVPromptTenant
		}
		entry.Agent = strings.TrimSpace(entry.Agent)
		if !hasNonEmptyPromptContent(entry) {
			return KVPromptSet{}, fmt.Errorf("kv prompt set: entry %q has empty instructions and system_blocks", entry.ID)
		}
		if len(entry.SystemBlocks) > 0 {
			entry.SystemBlocks = append([]string(nil), entry.SystemBlocks...)
		}
		if len(entry.Tools) > 0 {
			entry.Tools = append([]ToolDef(nil), entry.Tools...)
		}
		normalized[i] = entry
	}

	payload, err := json.Marshal(normalized)
	if err != nil {
		return KVPromptSet{}, fmt.Errorf("kv prompt set: marshal signature: %w", err)
	}
	sum := sha256.Sum256(payload)
	return KVPromptSet{
		Version:   1,
		Signature: digestPrefix + hex.EncodeToString(sum[:]),
		Entries:   normalized,
	}, nil
}

func WarmPromptSet(ctx context.Context, warmer WarmPromptSetWarmer, set KVPromptSet, prevIdentities map[string]string) (KVPromptSetReport, map[string]string, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if warmer == nil {
		return KVPromptSetReport{}, nil, errors.New("kv prompt set: nil warmer")
	}

	ordered := append([]KVPromptSetEntry(nil), set.Entries...)
	sort.SliceStable(ordered, func(i, j int) bool {
		if ordered[i].Priority != ordered[j].Priority {
			return ordered[i].Priority > ordered[j].Priority
		}
		return ordered[i].ID < ordered[j].ID
	})

	started := time.Now()
	report := KVPromptSetReport{
		Signature: set.Signature,
		Total:     len(ordered),
		Entries:   make([]KVPromptSetEntryReport, 0, len(ordered)),
	}
	identities := make(map[string]string, len(ordered))

	for _, entry := range ordered {
		if err := ctx.Err(); err != nil {
			report.Duration = time.Since(started)
			return report, identities, err
		}
		entryStart := time.Now()
		tenant := strings.TrimSpace(entry.Tenant)
		if tenant == "" {
			tenant = defaultKVPromptTenant
		}
		agent := strings.TrimSpace(entry.Agent)
		inputs := buildWarmPrefixInputs(entry)

		spec, err := warmer.DeriveWarmPrefix(tenant, agent, inputs)
		if err != nil {
			report.Failed++
			report.Entries = append(report.Entries, KVPromptSetEntryReport{
				ID:       entry.ID,
				Tenant:   tenant,
				Agent:    agent,
				Status:   "failed",
				Reason:   err.Error(),
				Duration: time.Since(entryStart),
			})
			continue
		}

		if !entry.Fresh && prevIdentities != nil && prevIdentities[entry.ID] == spec.Identity {
			report.Unchanged++
			identities[entry.ID] = spec.Identity
			report.Entries = append(report.Entries, KVPromptSetEntryReport{
				ID:       entry.ID,
				Tenant:   tenant,
				Agent:    agent,
				Identity: spec.Identity,
				Status:   "unchanged",
				Duration: time.Since(entryStart),
			})
			continue
		}

		warmer.SetWarmPrefixInputs(inputs)
		receipt, err := warmer.WarmPrefix(WithPrefixCacheIdentity(ctx, tenant, agent), spec)

		entryReport := KVPromptSetEntryReport{
			ID:              entry.ID,
			Tenant:          tenant,
			Agent:           agent,
			Identity:        spec.Identity,
			RestoredTokens:  receipt.RestoredTokens,
			PrefilledTokens: receipt.PrefilledTokens,
			SourceTier:      string(receipt.SourceTier),
			Duration:        time.Since(entryStart),
		}
		if receipt.Disk != nil {
			entryReport.DiskOutcome = string(receipt.Disk.Outcome)
		}

		switch {
		case receipt.Status == WarmStatusUnsupported:
			entryReport.Status = "unsupported"
			entryReport.Reason = kvPromptFirstNonEmpty(receipt.Reason, kvPromptErrString(err))
		case err != nil || !receipt.Ready:
			report.Failed++
			entryReport.Status = "failed"
			entryReport.Reason = kvPromptFirstNonEmpty(receipt.Reason, kvPromptErrString(err))
		case receipt.PrefilledTokens == 0 && receipt.RestoredTokens > 0:
			report.Warmed++
			report.RestoredFromDisk++
			entryReport.Status = "restored"
			identities[entry.ID] = spec.Identity
		default:
			report.Warmed++
			report.PrefilledFresh++
			entryReport.Status = "warmed"
			identities[entry.ID] = spec.Identity
		}
		report.Entries = append(report.Entries, entryReport)
	}

	report.Duration = time.Since(started)
	return report, identities, nil
}

func loadKVPromptSetDir(dir string) ([]KVPromptSetEntry, error) {
	dirEntries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("kv prompt set: read dir %s: %w", dir, err)
	}
	names := make([]string, 0, len(dirEntries))
	for _, de := range dirEntries {
		if de.IsDir() {
			continue
		}
		ext := strings.ToLower(filepath.Ext(de.Name()))
		if ext == ".md" || ext == ".txt" || ext == ".json" {
			names = append(names, de.Name())
		}
	}
	sort.Strings(names)

	var out []KVPromptSetEntry
	for _, name := range names {
		full := filepath.Join(dir, name)
		raw, readErr := os.ReadFile(full)
		if readErr != nil {
			return nil, fmt.Errorf("kv prompt set: read %s: %w", full, readErr)
		}
		ext := strings.ToLower(filepath.Ext(name))
		if ext == ".md" || ext == ".txt" {
			out = append(out, KVPromptSetEntry{
				ID:                  name,
				Instructions:        string(raw),
				IncludeDefaultTools: true,
			})
			continue
		}
		_, parsed, parseErr := parseKVPromptSetJSONOrEntry(raw, dir)
		if parseErr != nil {
			return nil, fmt.Errorf("kv prompt set: parse %s: %w", full, parseErr)
		}
		out = append(out, parsed...)
	}
	return out, nil
}

func loadKVPromptSetJSONL(path, baseDir string) ([]KVPromptSetEntry, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("kv prompt set: read %s: %w", path, err)
	}
	scanner := bufio.NewScanner(bytes.NewReader(raw))
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	var entries []KVPromptSetEntry
	lineNum := 0
	for scanner.Scan() {
		lineNum++
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		var entry KVPromptSetEntry
		if err := json.Unmarshal(line, &entry); err != nil {
			return nil, fmt.Errorf("kv prompt set: %s line %d: %w", path, lineNum, err)
		}
		if err := resolveKVPromptEntryFiles(&entry, baseDir); err != nil {
			return nil, err
		}
		entries = append(entries, entry)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("kv prompt set: scan %s: %w", path, err)
	}
	return entries, nil
}

func parseKVPromptSetJSON(raw []byte, baseDir string) (int, []KVPromptSetEntry, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return 0, nil, errors.New("empty json")
	}
	if trimmed[0] == '[' {
		var entries []KVPromptSetEntry
		if err := json.Unmarshal(trimmed, &entries); err != nil {
			return 0, nil, err
		}
		for i := range entries {
			if err := resolveKVPromptEntryFiles(&entries[i], baseDir); err != nil {
				return 0, nil, err
			}
		}
		return 1, entries, nil
	}
	var obj KVPromptSet
	if err := json.Unmarshal(trimmed, &obj); err != nil {
		return 0, nil, err
	}
	for i := range obj.Entries {
		if err := resolveKVPromptEntryFiles(&obj.Entries[i], baseDir); err != nil {
			return 0, nil, err
		}
	}
	return obj.Version, obj.Entries, nil
}

func parseKVPromptSetJSONOrEntry(raw []byte, baseDir string) (int, []KVPromptSetEntry, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return 0, nil, errors.New("empty json")
	}
	if trimmed[0] == '[' {
		return parseKVPromptSetJSON(trimmed, baseDir)
	}
	var probe struct {
		Entries json.RawMessage `json:"entries"`
	}
	if err := json.Unmarshal(trimmed, &probe); err != nil {
		return 0, nil, err
	}
	if len(bytes.TrimSpace(probe.Entries)) > 0 {
		return parseKVPromptSetJSON(trimmed, baseDir)
	}
	var entry KVPromptSetEntry
	if err := json.Unmarshal(trimmed, &entry); err != nil {
		return 0, nil, err
	}
	if err := resolveKVPromptEntryFiles(&entry, baseDir); err != nil {
		return 0, nil, err
	}
	return 1, []KVPromptSetEntry{entry}, nil
}

func resolveKVPromptEntryFiles(entry *KVPromptSetEntry, baseDir string) error {
	fileRef := strings.TrimSpace(entry.InstructionsFile)
	if fileRef == "" {
		return nil
	}
	target := fileRef
	if !filepath.IsAbs(target) {
		target = filepath.Join(baseDir, target)
	}
	raw, err := os.ReadFile(target)
	if err != nil {
		return fmt.Errorf("kv prompt set: read instructions_file %s: %w", target, err)
	}
	if entry.Instructions == "" {
		entry.Instructions = string(raw)
	} else {
		entry.Instructions = entry.Instructions + "\n" + string(raw)
	}
	return nil
}

func hasNonEmptyPromptContent(entry KVPromptSetEntry) bool {
	if strings.TrimSpace(entry.Instructions) != "" {
		return true
	}
	for _, b := range entry.SystemBlocks {
		if strings.TrimSpace(b) != "" {
			return true
		}
	}
	return false
}

func buildWarmPrefixInputs(entry KVPromptSetEntry) WarmPrefixInputs {
	var blocks [][]byte
	if len(entry.SystemBlocks) > 0 {
		blocks = make([][]byte, 0, len(entry.SystemBlocks))
		for _, b := range entry.SystemBlocks {
			if b != "" {
				blocks = append(blocks, []byte(b))
			}
		}
	}
	var tools []ToolDef
	if entry.IncludeDefaultTools {
		tools = append(tools, ToolCatalog()...)
	}
	if len(entry.Tools) > 0 {
		tools = append(tools, entry.Tools...)
	}
	return WarmPrefixInputs{
		Instructions: []byte(entry.Instructions),
		SystemBlocks: blocks,
		Tools:        tools,
	}
}

func kvPromptFirstNonEmpty(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

func kvPromptErrString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}
