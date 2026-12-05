package gateway

import (
	"strings"
	"testing"
	"time"
)

func TestCacheTTLUpgradeMetrics(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	m.observeCacheTTLUpgrade("")                     // an actual upgrade
	m.observeCacheTTLUpgrade("")                     // second turn re-upgrades
	m.observeCacheTTLUpgrade("no_stable_breakpoint") // bail
	m.observeCacheTTLUpgrade("volatile_head")        // bail

	var b strings.Builder
	m.writeCompactionMetrics(&b)
	got := b.String()
	for _, want := range []string{
		`fak_gateway_cache_ttl_upgrade_total{outcome="upgraded"} 2`,
		`fak_gateway_cache_ttl_upgrade_total{outcome="no_stable_breakpoint"} 1`,
		`fak_gateway_cache_ttl_upgrade_total{outcome="volatile_head"} 1`,
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("compaction metrics missing %q:\n%s", want, got)
		}
	}
}

func TestCacheTTLUpgradeMetricsZero(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	var b strings.Builder
	m.writeCompactionMetrics(&b)
	got := b.String()
	if !strings.Contains(got, `fak_gateway_cache_ttl_upgrade_total{outcome="upgraded"} 0`) {
		t.Fatalf("zero-state upgraded row missing:\n%s", got)
	}
	if strings.Count(got, "fak_gateway_cache_ttl_upgrade_total{") != 1 {
		t.Fatalf("unexpected extra ttl-upgrade rows in zero state:\n%s", got)
	}
}

func TestCacheTTLUpgradeFoldsIntoAdjudicationSummary(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	m.observeCacheTTLUpgrade("")
	m.observeCacheTTLUpgrade("")
	m.observeCacheTTLUpgrade("no_stable_breakpoint")
	m.observeCacheTTLUpgrade("volatile_head")
	m.observeCacheTTLUpgrade("volatile_head")

	sum := m.adjudicationSummary()
	if sum.CacheTTLUpgraded != 2 {
		t.Fatalf("CacheTTLUpgraded = %d, want 2", sum.CacheTTLUpgraded)
	}
	if got := sum.CacheTTLUpgradeReasons["no_stable_breakpoint"]; got != 1 {
		t.Fatalf("CacheTTLUpgradeReasons[no_stable_breakpoint] = %d, want 1", got)
	}
	if got := sum.CacheTTLUpgradeReasons["volatile_head"]; got != 2 {
		t.Fatalf("CacheTTLUpgradeReasons[volatile_head] = %d, want 2", got)
	}
	if _, present := sum.CacheTTLUpgradeReasons["upgraded"]; present {
		t.Fatalf("upgraded leaked into the refusal-reason map: %v", sum.CacheTTLUpgradeReasons)
	}
}

func TestCacheTTLUpgradePlacedAndUpgradedCountsAsAuthored(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	m.observeCacheTTLUpgrade("")                               // an existing breakpoint upgraded
	m.observeCacheTTLUpgrade(cacheTTLUpgradePlacedAndUpgraded) // composed place-then-upgrade fire
	m.observeCacheTTLUpgrade(cacheTTLUpgradePlacedAndUpgraded) // a second composed fire
	m.observeCacheTTLUpgrade("volatile_head")                  // a genuine refusal

	sum := m.adjudicationSummary()
	if sum.CacheTTLUpgraded != 3 { // 1 upgraded + 2 placed_and_upgraded
		t.Fatalf("CacheTTLUpgraded = %d, want 3 (upgraded + placed_and_upgraded authored)", sum.CacheTTLUpgraded)
	}
	if _, present := sum.CacheTTLUpgradeReasons[cacheTTLUpgradePlacedAndUpgraded]; present {
		t.Fatalf("placed_and_upgraded leaked into the refusal-reason map: %v", sum.CacheTTLUpgradeReasons)
	}
	if got := sum.CacheTTLUpgradeReasons["volatile_head"]; got != 1 {
		t.Fatalf("CacheTTLUpgradeReasons[volatile_head] = %d, want 1", got)
	}
}

func TestUpgradeNeverFiredWatchdog(t *testing.T) {
	m := newGatewayMetrics(time.Now())

	m.observeCacheTTLUpgrade("volatile_head")
	m.observeCacheTTLUpgrade("no_stable_breakpoint")
	if sum := m.adjudicationSummary(); sum.UpgradeNeverFired() {
		t.Fatalf("watchdog fired below the attempt floor: attempts=%d", sum.TTLUpgradeAttempts())
	}

	m.observeCacheTTLUpgrade("volatile_head")
	sum := m.adjudicationSummary()
	if got := sum.TTLUpgradeAttempts(); got != 3 {
		t.Fatalf("TTLUpgradeAttempts = %d, want 3", got)
	}
	if !sum.UpgradeNeverFired() {
		t.Fatalf("watchdog silent at %d refused attempts with 0 upgrades", sum.TTLUpgradeAttempts())
	}

	m.observeCacheTTLUpgrade("")
	m.observeCacheTTLUpgrade("volatile_head")
	sum = m.adjudicationSummary()
	if sum.UpgradeNeverFired() {
		t.Fatalf("watchdog still raised after an upgraded outcome: upgraded=%d attempts=%d",
			sum.CacheTTLUpgraded, sum.TTLUpgradeAttempts())
	}
}

func TestUpgradeNeverFiredQuietWhenCold(t *testing.T) {
	if sum := newGatewayMetrics(time.Now()).adjudicationSummary(); sum.UpgradeNeverFired() {
		t.Fatal("watchdog fired on a cold session with no upgrade outcomes")
	}
}

func TestCacheTTLUpgradeSummaryZeroStateAbsent(t *testing.T) {
	sum := newGatewayMetrics(time.Now()).adjudicationSummary()
	if sum.CacheTTLUpgraded != 0 {
		t.Fatalf("CacheTTLUpgraded = %d, want 0", sum.CacheTTLUpgraded)
	}
	if sum.CacheTTLUpgradeReasons != nil {
		t.Fatalf("CacheTTLUpgradeReasons = %v, want nil (absent under omitempty)", sum.CacheTTLUpgradeReasons)
	}
}
