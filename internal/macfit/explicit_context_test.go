package macfit

import "testing"

func TestConfigureTurnkeyExplicitContextBudget(t *testing.T) {
	t.Setenv("FAK_UP_STATIC_ONLY", "")
	const memory = 16 * GiB
	opts := TurnkeyOptions{StaticOnly: true}
	base, err := ConfigureTurnkeyWithOptions(memory, opts)
	if err != nil {
		t.Fatal(err)
	}
	opts.Tier = &base.Tier
	opts.ContextTokens = base.KVPoolBytes / base.KVBytesPerToken
	plan, err := ConfigureTurnkeyWithOptions(memory, opts)
	if err != nil {
		t.Fatal(err)
	}
	if plan.ContextBudgetTokens != opts.ContextTokens || plan.HeadroomBytes < plan.ReserveBytes {
		t.Fatalf("context %d with headroom %d below reserve %d", plan.ContextBudgetTokens, plan.HeadroomBytes, plan.ReserveBytes)
	}
	opts.StaticOnly = false
	opts.AvailableBytes = base.Tier.WeightBytes + GiB
	pressured, err := ConfigureTurnkeyWithOptions(memory, opts)
	if err != nil || !pressured.MemoryPressure || pressured.ContextBudgetTokens != opts.ContextTokens || pressured.KVPoolBytes < opts.ContextTokens*base.KVBytesPerToken {
		t.Fatalf("stable explicit context under memory pressure: %#v, %v", pressured, err)
	}
	opts.ContextTokens++
	if _, err := ConfigureTurnkeyWithOptions(memory, opts); err == nil {
		t.Fatal("accepted one token beyond the memory budget")
	}
	opts.ContextTokens = ^uint64(0)
	if _, err := ConfigureTurnkeyWithOptions(memory, opts); err == nil {
		t.Fatal("accepted a context size that would overflow byte multiplication")
	}
}
