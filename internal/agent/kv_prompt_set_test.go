package agent

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/radixkv"
)

var _ WarmPromptSetWarmer = (*InKernelPlanner)(nil)

type fakeWarmPromptSetWarmer struct {
	deriveFn func(tenant, agent string, in WarmPrefixInputs) (WarmPrefixSpec, error)
	warmFn   func(ctx context.Context, spec WarmPrefixSpec) (WarmReceipt, error)

	lastInputs WarmPrefixInputs
	warmCalls  []string
	deriveArgs []WarmPrefixInputs
}

func (f *fakeWarmPromptSetWarmer) DeriveWarmPrefix(tenant, agent string, in WarmPrefixInputs) (WarmPrefixSpec, error) {
	f.deriveArgs = append(f.deriveArgs, in)
	if f.deriveFn != nil {
		return f.deriveFn(tenant, agent, in)
	}
	return WarmPrefixSpec{
		StableTokens:      16,
		StableTokenDigest: "sha256:tok-" + tenant + "-" + agent,
		InstructionDigest: "sha256:ins-" + string(in.Instructions),
		Scope:             radixkv.CacheIdentity{Tenant: tenant, Agent: agent},
		AdapterID:         "default",
		Identity:          "sha256:id-" + tenant + "-" + agent + "-" + string(in.Instructions),
	}, nil
}

func (f *fakeWarmPromptSetWarmer) SetWarmPrefixInputs(in WarmPrefixInputs) {
	f.lastInputs = in
}

func (f *fakeWarmPromptSetWarmer) WarmPrefix(ctx context.Context, spec WarmPrefixSpec) (WarmReceipt, error) {
	f.warmCalls = append(f.warmCalls, spec.Identity)
	if f.warmFn != nil {
		return f.warmFn(ctx, spec)
	}
	return WarmReceipt{
		Ready:           true,
		Status:          WarmStatusReady,
		Identity:        spec.Identity,
		Scope:           spec.Scope,
		RequestedTokens: spec.StableTokens,
		AdmittedTokens:  spec.StableTokens,
		RestoredTokens:  spec.StableTokens,
		PrefilledTokens: spec.StableTokens,
		ZeroGenerated:   true,
	}, nil
}

func TestKVPromptSetLoadFormats(t *testing.T) {
	t.Run("json_object_and_instructions_file", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "sys.md"), []byte("be concise"), 0o600); err != nil {
			t.Fatal(err)
		}
		manifest := `{
			"version": 1,
			"entries": [
				{"id": "a", "tenant": "acme", "agent": "planner", "instructions_file": "sys.md"},
				{"system_blocks": ["block-only"]}
			]
		}`
		manifestPath := filepath.Join(dir, "prompts.json")
		if err := os.WriteFile(manifestPath, []byte(manifest), 0o600); err != nil {
			t.Fatal(err)
		}

		set1, err := LoadKVPromptSet(manifestPath)
		if err != nil {
			t.Fatalf("LoadKVPromptSet failed: %v", err)
		}
		set2, err := LoadKVPromptSet(manifestPath)
		if err != nil {
			t.Fatalf("LoadKVPromptSet second call failed: %v", err)
		}
		if set1.Signature != set2.Signature || !strings.HasPrefix(set1.Signature, "sha256:") {
			t.Fatalf("unexpected signature: %q vs %q", set1.Signature, set2.Signature)
		}
		if len(set1.Entries) != 2 {
			t.Fatalf("got %d entries, want 2", len(set1.Entries))
		}
		if set1.Entries[0].Instructions != "be concise" {
			t.Fatalf("got instructions %q, want %q", set1.Entries[0].Instructions, "be concise")
		}
		if set1.Entries[1].ID != "entry-1" || set1.Entries[1].Tenant != "serve-local" {
			t.Fatalf("unexpected defaults: id=%q tenant=%q", set1.Entries[1].ID, set1.Entries[1].Tenant)
		}
	})

	t.Run("bare_json_array", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "arr.json")
		if err := os.WriteFile(p, []byte(`[{"id":"x","instructions":"hello"}]`), 0o600); err != nil {
			t.Fatal(err)
		}
		set, err := LoadKVPromptSet(p)
		if err != nil {
			t.Fatalf("LoadKVPromptSet array failed: %v", err)
		}
		if len(set.Entries) != 1 || set.Entries[0].Tenant != "serve-local" {
			t.Fatalf("unexpected array entries: %+v", set.Entries)
		}
	})

	t.Run("jsonl", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "prompts.jsonl")
		content := "{\"id\":\"one\",\"instructions\":\"first\"}\n\n{\"id\":\"two\",\"system_blocks\":[\"second\"]}\n"
		if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
		set, err := LoadKVPromptSet(p)
		if err != nil {
			t.Fatalf("LoadKVPromptSet jsonl failed: %v", err)
		}
		if len(set.Entries) != 2 || set.Entries[0].ID != "one" || set.Entries[1].ID != "two" {
			t.Fatalf("unexpected jsonl entries: %+v", set.Entries)
		}
	})

	t.Run("single_md_and_txt", func(t *testing.T) {
		dir := t.TempDir()
		mdPath := filepath.Join(dir, "agent.md")
		if err := os.WriteFile(mdPath, []byte("markdown prompt"), 0o600); err != nil {
			t.Fatal(err)
		}
		set, err := LoadKVPromptSet(mdPath)
		if err != nil {
			t.Fatalf("LoadKVPromptSet md failed: %v", err)
		}
		if len(set.Entries) != 1 || set.Entries[0].ID != "agent.md" || !set.Entries[0].IncludeDefaultTools {
			t.Fatalf("unexpected md entry: %+v", set.Entries)
		}
	})

	t.Run("directory", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "01.txt"), []byte("txt prompt"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "02.json"), []byte(`{"id":"single","instructions":"json single"}`), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "03.json"), []byte(`{"version":1,"entries":[{"id":"nested","instructions":"from set"}]}`), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "ignore.bin"), []byte("ignored"), 0o600); err != nil {
			t.Fatal(err)
		}
		set, err := LoadKVPromptSet(dir)
		if err != nil {
			t.Fatalf("LoadKVPromptSet dir failed: %v", err)
		}
		if len(set.Entries) != 3 {
			t.Fatalf("got %d entries, want 3", len(set.Entries))
		}
		if set.Entries[0].ID != "01.txt" || set.Entries[1].ID != "single" || set.Entries[2].ID != "nested" {
			t.Fatalf("unexpected order/ids: %+v", set.Entries)
		}
	})
}

func TestKVPromptSetValidationErrors(t *testing.T) {
	t.Run("empty_entries", func(t *testing.T) {
		if _, err := ComputeKVPromptSetSignature(nil); err == nil {
			t.Fatal("expected error for empty entries")
		}
		dir := t.TempDir()
		p := filepath.Join(dir, "empty.json")
		if err := os.WriteFile(p, []byte(`{"version":1,"entries":[]}`), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadKVPromptSet(p); err == nil {
			t.Fatal("expected error for empty manifest entries")
		}
	})

	t.Run("empty_content", func(t *testing.T) {
		if _, err := ComputeKVPromptSetSignature([]KVPromptSetEntry{{ID: "bad"}}); err == nil {
			t.Fatal("expected error for empty instructions and system_blocks")
		}
	})

	t.Run("missing_instructions_file", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "bad.json")
		if err := os.WriteFile(p, []byte(`{"version":1,"entries":[{"id":"a","instructions_file":"missing.md"}]}`), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadKVPromptSet(p); err == nil {
			t.Fatal("expected error for missing instructions_file")
		}
	})
}

func TestWarmPromptSet(t *testing.T) {
	t.Run("order_tools_identity_and_statuses", func(t *testing.T) {
		customTool := ToolDef{
			Type: "function",
			Function: ToolDefFunction{
				Name:        "custom_ping",
				Description: "ping",
				Parameters:  json.RawMessage(`{"type":"object"}`),
			},
		}
		set, err := ComputeKVPromptSetSignature([]KVPromptSetEntry{
			{ID: "low-b", Instructions: "b", Priority: 1},
			{ID: "high", Instructions: "h", Priority: 10, IncludeDefaultTools: true, Tools: []ToolDef{customTool}},
			{ID: "low-a", Instructions: "a", Priority: 1, Tenant: "t1", Agent: "a1"},
			{ID: "unchanged-id", Instructions: "u", Priority: 5},
			{ID: "fresh-id", Instructions: "f", Priority: 4, Fresh: true},
			{ID: "unsupported-id", Instructions: "unsup", Priority: 3},
			{ID: "fail-id", Instructions: "fail", Priority: 2},
		})
		if err != nil {
			t.Fatal(err)
		}

		warmer := &fakeWarmPromptSetWarmer{
			warmFn: func(ctx context.Context, spec WarmPrefixSpec) (WarmReceipt, error) {
				id, ok := prefixCacheIdentityFromContext(ctx)
				if !ok || id.Tenant != spec.Scope.Tenant || id.Agent != spec.Scope.Agent {
					t.Fatalf("missing or mismatched cache identity in ctx: %+v vs %+v", id, spec.Scope)
				}
				switch {
				case strings.Contains(spec.Identity, "-unsup"):
					return WarmReceipt{Status: WarmStatusUnsupported, Reason: "no_tree"}, ErrWarmPrefixUnsupported
				case strings.Contains(spec.Identity, "-fail"):
					return WarmReceipt{Status: WarmStatusCold, Reason: "prime_failed"}, errors.New("boom")
				case strings.Contains(spec.Identity, "-b"):
					return WarmReceipt{
						Ready:           true,
						Status:          WarmStatusReady,
						RestoredTokens:  16,
						PrefilledTokens: 0,
						SourceTier:      radixkv.SnapshotTierLocalL3,
						Disk:            &WarmDiskReceipt{Outcome: WarmDiskOutcomeRestored},
					}, nil
				default:
					return WarmReceipt{
						Ready:           true,
						Status:          WarmStatusReady,
						RestoredTokens:  16,
						PrefilledTokens: 16,
						SourceTier:      radixkv.SnapshotTierDeviceL1,
					}, nil
				}
			},
		}

		prev := map[string]string{
			"unchanged-id": "sha256:id-serve-local--u",
			"fresh-id":     "sha256:id-serve-local--f",
		}
		report, nextIDs, err := WarmPromptSet(context.Background(), warmer, set, prev)
		if err != nil {
			t.Fatalf("WarmPromptSet failed: %v", err)
		}

		if report.Total != 7 || report.Warmed != 4 || report.RestoredFromDisk != 1 || report.PrefilledFresh != 3 || report.Unchanged != 1 || report.Failed != 1 {
			t.Fatalf("unexpected report counts: %+v", report)
		}
		gotOrder := make([]string, len(report.Entries))
		for i, e := range report.Entries {
			gotOrder[i] = e.ID
		}
		wantOrder := []string{"high", "unchanged-id", "fresh-id", "unsupported-id", "fail-id", "low-a", "low-b"}
		if strings.Join(gotOrder, ",") != strings.Join(wantOrder, ",") {
			t.Fatalf("got order %v, want %v", gotOrder, wantOrder)
		}
		if len(warmer.deriveArgs[0].Tools) != len(ToolCatalog())+1 {
			t.Fatalf("got %d tools for high entry, want %d", len(warmer.deriveArgs[0].Tools), len(ToolCatalog())+1)
		}
		if report.Entries[1].Status != "unchanged" || report.Entries[2].Status != "warmed" || report.Entries[3].Status != "unsupported" || report.Entries[4].Status != "failed" || report.Entries[6].Status != "restored" {
			t.Fatalf("unexpected entry statuses: %+v", report.Entries)
		}
		if report.Entries[6].DiskOutcome != string(WarmDiskOutcomeRestored) || report.Entries[6].SourceTier != string(radixkv.SnapshotTierLocalL3) {
			t.Fatalf("unexpected disk/tier attribution: %+v", report.Entries[6])
		}
		if nextIDs["unchanged-id"] == "" || nextIDs["high"] == "" || nextIDs["fail-id"] != "" {
			t.Fatalf("unexpected nextIDs: %+v", nextIDs)
		}
	})

	t.Run("context_cancelled", func(t *testing.T) {
		set, err := ComputeKVPromptSetSignature([]KVPromptSetEntry{{ID: "a", Instructions: "hello"}})
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, _, err = WarmPromptSet(ctx, &fakeWarmPromptSetWarmer{}, set, nil)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("got err %v, want context.Canceled", err)
		}
	})
}
