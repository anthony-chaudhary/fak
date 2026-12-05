package enginekit_test

import (
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func TestPinComponentDuringUpgradeAndSpecDigest(t *testing.T) {
	base := validBaseBuilder().
		WithCapabilities("cap.kv.paged").
		WithComponent(enginekit.Component{
			ID:       "kv-radix",
			Plane:    enginekit.PlaneKVMMU,
			Requires: []enginekit.Capability{"cap.kv.paged"},
			Provides: []enginekit.Capability{"cap.kv.reuse"},
			Provenance: enginekit.Provenance{
				Source:  "github.com/anthony-chaudhary/fak",
				Version: "v0.43.0",
			},
		}).
		WithComponent(enginekit.Component{
			ID:       "sched-cb",
			Plane:    enginekit.PlaneScheduler,
			Requires: []enginekit.Capability{"cap.kv.reuse"},
			Provenance: enginekit.Provenance{
				Source:  "github.com/anthony-chaudhary/fak",
				Version: "v0.43.0",
			},
		})

	eng1, err := base.Build()
	if err != nil {
		t.Fatalf("Build() v1: %v", err)
	}

	lock := enginekit.Lockfile{
		Schema:          enginekit.LockSchema,
		Generator:       "fak engine init/v1",
		FAKModule:       "github.com/anthony-chaudhary/fak",
		FAKVersion:      "v0.43.0",
		ContractVersion: enginekit.ContractVersion,
		SpecDigest:      eng1.SpecDigest(),
		Components:      eng1.Spec().ResolveComponents("v0.43.0"),
		Ownership:       map[string]string{"engine.lock.json": "generated"},
	}

	if err := lock.PinComponent("kv-radix", enginekit.PinSemver, "v0.42.5"); err != nil {
		t.Fatalf("PinComponent(kv-radix): %v", err)
	}

	lock.ResolveComponents("v0.44.0")

	if lock.FAKVersion != "v0.44.0" {
		t.Fatalf("FAKVersion = %q, want v0.44.0", lock.FAKVersion)
	}

	byID := make(map[string]enginekit.ComponentLock, len(lock.Components))
	for _, c := range lock.Components {
		byID[c.ID] = c
	}

	if got := byID["kv-radix"].ResolvedVersion; got != "v0.42.5" {
		t.Fatalf("kv-radix ResolvedVersion = %q, want v0.42.5", got)
	}
	if got := byID["kv-radix"].PinMode; got != enginekit.PinSemver {
		t.Fatalf("kv-radix PinMode = %q, want %q", got, enginekit.PinSemver)
	}
	if got := byID["sched-cb"].ResolvedVersion; got != "v0.44.0" {
		t.Fatalf("sched-cb ResolvedVersion = %q, want v0.44.0", got)
	}
	if got := byID["sched-cb"].PinMode; got != enginekit.PinFollowRoot {
		t.Fatalf("sched-cb PinMode = %q, want %q", got, enginekit.PinFollowRoot)
	}

	specPinned := eng1.Spec().ApplyComponentLocks(lock.Components)
	digestPinned1, err := specPinned.Digest()
	if err != nil {
		t.Fatalf("specPinned.Digest(): %v", err)
	}
	digestPinned2, err := eng1.Spec().ApplyComponentLocks(lock.Components).Digest()
	if err != nil {
		t.Fatalf("specPinned.Digest() repeat: %v", err)
	}
	if digestPinned1 != digestPinned2 {
		t.Fatalf("SpecDigest not deterministic: %q != %q", digestPinned1, digestPinned2)
	}
	if digestPinned1 == eng1.SpecDigest() {
		t.Fatalf("expected SpecDigest to change after pinning and upgrading components")
	}

	if err := lock.UnpinComponent("kv-radix"); err != nil {
		t.Fatalf("UnpinComponent(kv-radix): %v", err)
	}
	if lock.Components[0].ResolvedVersion != "v0.44.0" || lock.Components[0].PinMode != enginekit.PinFollowRoot {
		t.Fatalf("kv-radix after unpin = %+v, want follow-root v0.44.0", lock.Components[0])
	}

	digestUnpinned, err := eng1.Spec().ApplyComponentLocks(lock.Components).Digest()
	if err != nil {
		t.Fatalf("specUnpinned.Digest(): %v", err)
	}
	if digestUnpinned == digestPinned1 {
		t.Fatalf("expected SpecDigest to change after unpinning kv-radix")
	}
}

func TestLockfilePinModesAndErrors(t *testing.T) {
	lock := enginekit.Lockfile{
		FAKVersion: "v0.43.0",
		Components: []enginekit.ComponentLock{
			{ID: "kv-radix", Plane: enginekit.PlaneKVMMU},
		},
	}

	if err := lock.PinComponent("kv-radix", enginekit.PinSHA, "deadbeef1234"); err != nil {
		t.Fatalf("PinSHA: %v", err)
	}
	if lock.Components[0].ResolvedVersion != "deadbeef1234" || lock.Components[0].Pin != "deadbeef1234" {
		t.Fatalf("unexpected SHA pin state: %+v", lock.Components[0])
	}

	if err := lock.PinComponent("kv-radix", enginekit.PinLocal, "../local-kvmmu"); err != nil {
		t.Fatalf("PinLocal: %v", err)
	}
	if lock.Components[0].ResolvedVersion != "../local-kvmmu" || lock.Components[0].Override != "../local-kvmmu" {
		t.Fatalf("unexpected local override state: %+v", lock.Components[0])
	}

	if err := lock.PinComponent("missing", enginekit.PinSemver, "v1.0.0"); err == nil {
		t.Fatalf("expected error for missing component")
	}
	if err := lock.PinComponent("kv-radix", enginekit.PinMode("bogus"), "v1.0.0"); err == nil {
		t.Fatalf("expected error for unsupported pin mode")
	}
	if err := lock.PinComponent("kv-radix", enginekit.PinSemver, ""); err == nil {
		t.Fatalf("expected error for empty pin value")
	}
}
