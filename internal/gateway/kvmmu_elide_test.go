package gateway

import (
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestLiveKVResidencyShrinksToView(t *testing.T) {
	planner := liveInKernelPlanner(t)

	messages := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleUser, Content: "the resident question the model keeps"},
		{Role: agent.RoleAssistant, Content: "an over-budget candidate that lost the knapsack"},
		{Role: agent.RoleUser, Content: "another over-budget candidate shed by the planner"},
	}
	elided := []bool{false, false, true, true}
	plan := agent.SegElisionPlan(messages, elided)

	elider, ok := any(planner).(agent.KVSpanElider)
	if !ok {
		t.Fatal("InKernelPlanner must implement agent.KVSpanElider (the gateway type-asserts it)")
	}
	freed, exact := elider.ElideKVSpans(messages, plan)
	if freed <= 0 {
		t.Fatalf("live planned-elision freed %d positions, want > 0 (the elided tail must be evicted)", freed)
	}
	if !exact {
		t.Fatalf("post-elision cache is NOT bit-identical to the resident-prefix view — the O(1)-residency invariant failed in the provable direction")
	}
	t.Logf("LIVE #579 planned-elision: %d segments evicted on the real in-kernel path; KV residency bit-exact to the O(1) view", freed)
}

func TestLiveKVResidencyPrefixElisionShrinksNotExact(t *testing.T) {
	planner := liveInKernelPlanner(t)
	messages := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleUser, Content: "an old cold turn the planner drops"},
		{Role: agent.RoleAssistant, Content: "an old cold answer the planner drops"},
		{Role: agent.RoleUser, Content: "the recent resident question"},
	}
	elided := []bool{true, true, false, false}
	plan := agent.SegElisionPlan(messages, elided)
	elider, _ := any(planner).(agent.KVSpanElider)
	freed, exact := elider.ElideKVSpans(messages, plan)
	if freed <= 0 {
		t.Fatalf("prefix elision freed %d, want > 0 (residency must still shrink)", freed)
	}
	if exact {
		t.Fatalf("prefix elision must NOT be reported bit-exact (a re-RoPE cannot un-see attended history); got exact=true")
	}
	t.Logf("LIVE #579: prefix elision shrank residency (%d evicted) but is honestly NOT bit-exact", freed)
}

func TestLiveKVResidencyDefaultOff(t *testing.T) {
	t.Setenv("FAK_INKERNEL_KVMMU", "") // explicitly OFF (the default)
	t.Setenv("FAK_INKERNEL_RADIX", "off")
	m := model.NewSynthetic(kvmmuSynthCfg())
	planner := agent.NewInKernelPlanner(m, newByteLevelTokenizer(t), "synthetic-elide-off", false, nil, false)

	ev, ok := any(planner).(agent.KVSpanElider)
	if !ok {
		t.Fatal("InKernelPlanner must implement agent.KVSpanElider")
	}
	messages := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleUser, Content: "resident"},
		{Role: agent.RoleAssistant, Content: "cold"},
	}
	plan := agent.SegElisionPlan(messages, []bool{false, false, true})
	if freed, exact := ev.ElideKVSpans(messages, plan); freed != 0 || exact {
		t.Fatalf("bridge OFF must be inert: got freed=%d exact=%v, want 0/false", freed, exact)
	}
}

func TestLiveKVResidencyNoOpWhenNothingElided(t *testing.T) {
	planner := liveInKernelPlanner(t)
	ev, _ := any(planner).(agent.KVSpanElider)
	messages := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleUser, Content: "the only turn"},
	}
	plan := agent.SegElisionPlan(messages, []bool{false, false}) // nothing elided
	if freed, exact := ev.ElideKVSpans(messages, plan); freed != 0 || exact {
		t.Fatalf("all-resident plan must elide nothing: got freed=%d exact=%v, want 0/false", freed, exact)
	}
}

func TestServeLoopElidesKVResidencyThroughGate(t *testing.T) {
	planner := liveInKernelPlanner(t) // FAK_INKERNEL_KVMMU=on, a real in-kernel planner
	var lines []string
	srv := &Server{planner: planner, logf: func(format string, args ...any) {
		lines = append(lines, formatLog(format, args...))
	}}

	fullHistory := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleUser, Content: "an old cold turn the planner drops"},
		{Role: agent.RoleAssistant, Content: "an old cold answer the planner drops"},
		{Role: agent.RoleUser, Content: "the recent resident question"},
	}
	planned := fullHistory[2:]

	srv.maybeElideKVResidency(fullHistory, planned)

	var residencyLine string
	for _, ln := range lines {
		if strings.Contains(ln, "KV residency shrank to planned view") {
			residencyLine = ln
		}
	}
	if residencyLine == "" {
		t.Fatalf("serve-loop glue drove NO KV-residency eviction on an elision with the gate on; logs=%v", lines)
	}
	if strings.Contains(residencyLine, "freed=0pos") {
		t.Fatalf("serve-loop glue logged an elision but freed 0 positions: %q", residencyLine)
	}
	t.Logf("LIVE #1531: serve-loop glue drove KV-residency eviction on the gated path: %q", residencyLine)
}

func TestServeLoopKVResidencyDefaultOff(t *testing.T) {
	t.Setenv("FAK_INKERNEL_KVMMU", "") // explicitly OFF (the default)
	t.Setenv("FAK_INKERNEL_RADIX", "off")
	m := model.NewSynthetic(kvmmuSynthCfg())
	planner := agent.NewInKernelPlanner(m, newByteLevelTokenizer(t), "synthetic-serveloop-off", false, nil, false)
	var lines []string
	srv := &Server{planner: planner, logf: func(format string, args ...any) {
		lines = append(lines, formatLog(format, args...))
	}}

	fullHistory := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleUser, Content: "an old cold turn the planner drops"},
		{Role: agent.RoleAssistant, Content: "an old cold answer the planner drops"},
		{Role: agent.RoleUser, Content: "the recent resident question"},
	}
	srv.maybeElideKVResidency(fullHistory, fullHistory[2:])

	for _, ln := range lines {
		if strings.Contains(ln, "KV residency shrank to planned view") {
			t.Fatalf("bridge OFF must be inert on the serve-loop path, but residency was evicted: %q", ln)
		}
	}
}

func TestElidedPrefixMaskSuffixGuard(t *testing.T) {
	full := []agent.Message{
		{Role: agent.RoleSystem, Content: "sys"},
		{Role: agent.RoleUser, Content: "a"},
		{Role: agent.RoleAssistant, Content: "b"},
	}
	cases := []struct {
		name     string
		planned  []agent.Message
		wantOK   bool
		wantMask []bool
	}{
		{"clean trailing suffix drops prefix", full[1:], true, []bool{true, false, false}},
		{"drops two-message prefix", full[2:], true, []bool{true, true, false}},
		{"full identity (nothing elided)", full, false, nil},
		{"rewritten last content", []agent.Message{{Role: agent.RoleAssistant, Content: "DIFFERENT"}}, false, nil},
		{"reordered role", []agent.Message{{Role: agent.RoleUser, Content: "b"}}, false, nil},
		{"empty plan", nil, false, nil},
	}
	for _, tc := range cases {
		mask, ok := elidedPrefixMask(full, tc.planned)
		if ok != tc.wantOK {
			t.Errorf("%s: ok = %v, want %v", tc.name, ok, tc.wantOK)
			continue
		}
		if ok {
			if len(mask) != len(tc.wantMask) {
				t.Errorf("%s: mask len %d, want %d", tc.name, len(mask), len(tc.wantMask))
				continue
			}
			for i := range mask {
				if mask[i] != tc.wantMask[i] {
					t.Errorf("%s: mask[%d] = %v, want %v", tc.name, i, mask[i], tc.wantMask[i])
				}
			}
		}
	}
}
