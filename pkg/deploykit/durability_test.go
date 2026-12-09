package deploykit

import (
	"encoding/json"
	"errors"
	"testing"
)

func TestDurabilityEnumsFailClosed(t *testing.T) {
	if got := DurabilityClasses(); len(got) != 6 {
		t.Fatalf("DurabilityClasses len=%d, want 6", len(got))
	}
	for i, c := range DurabilityClasses() {
		if c.Rank() != i {
			t.Fatalf("%s.Rank()=%d, want %d", c, c.Rank(), i)
		}
		parsed, err := ParseDurabilityClass(string(c))
		if err != nil || parsed != c || !c.Valid() {
			t.Fatalf("ParseDurabilityClass(%q) = %q, %v", c, parsed, err)
		}
	}
	if _, err := ParseDurabilityClass("durable"); !errors.Is(err, ErrUnknownDurabilityClass) {
		t.Fatalf("expected ErrUnknownDurabilityClass, got %v", err)
	}
	if _, err := ParseProcessPersistence("daemon"); !errors.Is(err, ErrUnknownProcessPersistence) {
		t.Fatalf("expected ErrUnknownProcessPersistence, got %v", err)
	}
	if _, err := ParseUpgradeStrategy("yolo"); !errors.Is(err, ErrUnknownUpgradeStrategy) {
		t.Fatalf("expected ErrUnknownUpgradeStrategy, got %v", err)
	}

	var bad DurabilityClass
	if err := json.Unmarshal([]byte(`"unknown"`), &bad); err == nil {
		t.Fatal("expected UnmarshalText error for unknown durability class")
	}
	if _, err := DurabilityClass("invalid").MarshalText(); err == nil {
		t.Fatal("expected MarshalText error for invalid durability class")
	}
}

func TestDurabilityHelpers(t *testing.T) {
	if !DurabilityEphemeral.AllowsDestructiveReplace() || !DurabilityDerivedRebuildable.AllowsDestructiveReplace() {
		t.Fatal("ephemeral and derived-rebuildable must allow destructive replace")
	}
	if DurabilityDeclarativeConfig.AllowsDestructiveReplace() || DurabilityStatefulDurable.AllowsDestructiveReplace() {
		t.Fatal("declarative-config and stateful-durable must not allow destructive replace")
	}
	if !DurabilitySoftStateful.RequiresPreserveAcrossReplace() || !DurabilityIdentityPreserved.RequiresPreserveAcrossReplace() || !DurabilityStatefulDurable.RequiresPreserveAcrossReplace() {
		t.Fatal("soft-stateful, identity-preserved, and stateful-durable must require preservation")
	}
	if got := (DurabilitySpec{Class: DurabilityStatefulDurable}).EffectiveUpgradeStrategy(); got != UpgradeStatefulMigrate {
		t.Fatalf("EffectiveUpgradeStrategy = %q, want %q", got, UpgradeStatefulMigrate)
	}
}

func TestDurabilitySpecValidate(t *testing.T) {
	valid := DurabilitySpec{
		Class:       DurabilityIdentityPreserved,
		Persistence: PersistenceSupervisedResident,
		StateSurfaces: []StateSurface{
			{Name: "in-flight", Class: DurabilityEphemeral},
			{Name: "keys", Class: DurabilityIdentityPreserved},
		},
	}
	if err := valid.Validate(); err != nil {
		t.Fatalf("valid spec rejected: %v", err)
	}
	if valid.RequiresStatefulMigration() {
		t.Fatal("identity-preserved without migration_required should not require stateful migration")
	}

	cases := map[string]DurabilitySpec{
		"empty-class":          {},
		"bad-persistence":      {Class: DurabilityEphemeral, Persistence: "forever"},
		"bad-strategy":         {Class: DurabilityEphemeral, UpgradeStrategy: "nuke"},
		"stateful-not-migrate": {Class: DurabilityStatefulDurable, UpgradeStrategy: UpgradeDrainAndSwap},
		"identity-recreate":    {Class: DurabilityIdentityPreserved, UpgradeStrategy: UpgradeRecreate},
		"soft-recreate":        {Class: DurabilitySoftStateful, UpgradeStrategy: UpgradeRecreate},
		"ephemeral-migrate":    {Class: DurabilityEphemeral, MigrationRequired: true},
		"ephemeral-strategy":   {Class: DurabilityEphemeral, UpgradeStrategy: UpgradeStatefulMigrate},
		"empty-surface-name":   {Class: DurabilitySoftStateful, StateSurfaces: []StateSurface{{Name: " ", Class: DurabilityEphemeral}}},
		"dup-surface":          {Class: DurabilitySoftStateful, StateSurfaces: []StateSurface{{Name: "a", Class: DurabilityEphemeral}, {Name: "a", Class: DurabilityEphemeral}}},
		"ceiling-violated":     {Class: DurabilityDeclarativeConfig, StateSurfaces: []StateSurface{{Name: "ledger", Class: DurabilityStatefulDurable}}},
	}
	for name, spec := range cases {
		t.Run(name, func(t *testing.T) {
			if err := spec.Validate(); !errors.Is(err, ErrInvalidDurabilitySpec) {
				t.Fatalf("expected ErrInvalidDurabilitySpec, got %v", err)
			}
		})
	}
}
