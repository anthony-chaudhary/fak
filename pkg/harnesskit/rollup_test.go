package harnesskit

import (
	"encoding/json"
	"strings"
	"testing"
)

func rollupFixtures(t *testing.T) (ProductLock, CoordinationManifest, RollupDescriptor) {
	t.Helper()
	lock := ProductLock{
		Schema:     ProductLockSchema,
		ID:         "rollup-lock",
		Components: []LockedComponent{{ID: "agent-core", Version: "1.0.0", Digest: "sha256:core", Source: "registry/core"}, {ID: "agent-edge", Version: "1.0.0", Digest: "sha256:edge", Source: "registry/edge"}},
		Assets: []LockedAsset{
			{Kind: "job", ID: "nightly", Source: "company"},
			{Kind: "instruction", ID: "explore-instr", Value: "look", Source: "company"},
			{Kind: "tool", ID: "grep-tool", Source: "company"},
		},
	}
	manifest := sampleValidManifest()
	lockID, err := lock.CanonicalID()
	if err != nil {
		t.Fatal(err)
	}
	coord, err := CoordinationDigest(manifest)
	if err != nil {
		t.Fatal(err)
	}
	d := RollupDescriptor{
		Schema: RollupSchema, Release: "2026.12", Profile: "local-trusted",
		ProductLockDigest: lockID, CoordinationDigest: coord,
		TrustDomain: "corp", StateNamespace: "ns-a",
		Limits: RollupLimits{MaxActive: 2, MaxPending: 8},
		Roles: []RollupRole{
			{RoleID: "explorer", ComponentID: "agent-core", Mode: RollupExecInProcess, TrustDomain: "corp", AccessMode: AccessModeObserve},
			{RoleID: "general", ComponentID: "agent-core", Mode: RollupExecChild, TrustDomain: "corp", AccessMode: AccessModeEffect},
		},
		Loops:     []RollupLoop{{ID: "night", JobAssetID: "nightly", StateNamespace: "ns-a"}},
		Templates: []RollupTemplate{{ID: "t1", InstructionAssetID: "explore-instr", ToolAssetIDs: []string{"grep-tool"}}},
	}
	return lock, manifest, d
}

func TestRollupDescriptor(t *testing.T) {
	lock, manifest, local := rollupFixtures(t)
	if err := local.Validate(lock, manifest); err != nil {
		t.Fatalf("local profile: %v", err)
	}

	split := local
	split.Profile = "split-endpoint"
	split.Roles = []RollupRole{
		{RoleID: "explorer", ComponentID: "agent-edge", Mode: RollupExecEndpoint, TrustDomain: "partner", AccessMode: AccessModeObserve},
		{RoleID: "general", ComponentID: "agent-core", Mode: RollupExecChild, TrustDomain: "corp", AccessMode: AccessModeEffect},
	}
	if err := split.Validate(lock, manifest); err != nil {
		t.Fatalf("split profile: %v", err)
	}

	// stable identity, independent of role order; parse round-trip.
	id1, _ := local.ID()
	rev := local
	rev.Roles = []RollupRole{local.Roles[1], local.Roles[0]}
	id2, _ := rev.ID()
	raw, _ := json.Marshal(local)
	parsed, err := ParseRollupDescriptor(raw)
	if err != nil {
		t.Fatal(err)
	}
	id3, _ := parsed.ID()
	if id1 != id2 || id1 != id3 || !strings.HasPrefix(id1, "sha256:") {
		t.Fatalf("unstable identity: %s %s %s", id1, id2, id3)
	}
	if sid, _ := split.ID(); sid == id1 {
		t.Fatal("different profiles share an identity")
	}

	cases := map[string]func(d *RollupDescriptor){
		"schema":        func(d *RollupDescriptor) { d.Schema = "fak.agent-rollup/v2" },
		"dangling role": func(d *RollupDescriptor) { d.Roles[0].RoleID = "ghost" },
		"dangling comp": func(d *RollupDescriptor) { d.Roles[0].ComponentID = "nope" },
		"duplicate":     func(d *RollupDescriptor) { d.Roles[1] = d.Roles[0] },
		"zero active":   func(d *RollupDescriptor) { d.Limits.MaxActive = 0 },
		"neg pending":   func(d *RollupDescriptor) { d.Limits.MaxPending = -1 },
		"cross trust":   func(d *RollupDescriptor) { d.Roles[0].TrustDomain = "partner" },
		"widening":      func(d *RollupDescriptor) { d.Roles[0].AccessMode = AccessModeEffect },
		"lock digest":   func(d *RollupDescriptor) { d.ProductLockDigest = "sha256:bad" },
		"coord digest":  func(d *RollupDescriptor) { d.CoordinationDigest = "sha256:bad" },
		"loop asset":    func(d *RollupDescriptor) { d.Loops[0].JobAssetID = "missing" },
		"loop ns":       func(d *RollupDescriptor) { d.Loops[0].StateNamespace = "other" },
		"template":      func(d *RollupDescriptor) { d.Templates[0].ToolAssetIDs = []string{"missing"} },
	}
	for name, mutate := range cases {
		d := local
		d.Roles = append([]RollupRole(nil), local.Roles...)
		d.Loops = append([]RollupLoop(nil), local.Loops...)
		d.Templates = []RollupTemplate{{ID: "t1", InstructionAssetID: "explore-instr", ToolAssetIDs: []string{"grep-tool"}}}
		mutate(&d)
		e1, e2 := d.Validate(lock, manifest), d.Validate(lock, manifest)
		if e1 == nil || e2 == nil || e1.Error() != e2.Error() {
			t.Errorf("%s: want deterministic failure, got %v / %v", name, e1, e2)
		}
	}

	if _, err := ParseRollupDescriptor([]byte(`{"schema":"fak.agent-rollup/v1","bogus":1}`)); err == nil {
		t.Error("unknown field accepted")
	}
	if _, err := ParseRollupDescriptor([]byte(`{"schema":"fak.agent-rollup/v0"}`)); err == nil {
		t.Error("unknown schema accepted")
	}
}
