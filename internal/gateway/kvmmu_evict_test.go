package gateway

import (
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/ifc"
	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

func byteLevelRunes() map[byte]rune {
	var printable []byte
	for b := int('!'); b <= int('~'); b++ {
		printable = append(printable, byte(b))
	}
	for b := 0xA1; b <= 0xAC; b++ {
		printable = append(printable, byte(b))
	}
	for b := 0xAE; b <= 0xFF; b++ {
		printable = append(printable, byte(b))
	}
	seen := make(map[byte]bool, 256)
	out := make(map[byte]rune, 256)
	for _, b := range printable {
		seen[b] = true
		out[b] = rune(b)
	}
	n := 0
	for b := 0; b < 256; b++ {
		if seen[byte(b)] {
			continue
		}
		out[byte(b)] = rune(256 + n)
		n++
	}
	return out
}

func newByteLevelTokenizer(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	enc := byteLevelRunes()
	var tokens []string
	for b := 0; b < 256; b++ {
		tokens = append(tokens, string(enc[byte(b)]))
	}
	imStart, imEnd := len(tokens), len(tokens)+1
	tokens = append(tokens, "<|im_start|>", "<|im_end|>")
	tokenTypes := make([]int32, len(tokens))
	tokenTypes[imStart] = 3 // CONTROL
	tokenTypes[imEnd] = 3
	merges := []string{string(enc['x']) + " " + string(enc['y'])}
	tok, err := tokenizer.FromGGML(tokens, merges, tokenTypes, "")
	if err != nil {
		t.Fatalf("FromGGML: %v", err)
	}
	return tok
}

func kvmmuSynthCfg() model.Config {
	return model.Config{
		HiddenSize: 32, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 8,
		IntermediateSize: 64, VocabSize: 260, RMSNormEps: 1e-5, RopeTheta: 10000,
		TieWordEmbeddings: true, EOSTokenID: -1, ModelType: "llama",
	}
}

func liveInKernelPlanner(t *testing.T) *agent.InKernelPlanner {
	t.Helper()
	t.Setenv("FAK_INKERNEL_KVMMU", "on")
	t.Setenv("FAK_INKERNEL_RADIX", "off") // isolate the SPAN bridge from the prefix-cache hook
	m := model.NewSynthetic(kvmmuSynthCfg())
	m.Quantize()
	return agent.NewInKernelPlanner(m, newByteLevelTokenizer(t), "synthetic-live", false, nil, false)
}

func newKVMMUResultStackServer(t *testing.T) *Server {
	t.Helper()
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	abi.RegisterResultAdmitter(10, ctxmmu.New())
	abi.RegisterResultAdmitter(20, ifc.NewStampGate(ifc.NewLedger(), ifc.Policy{}))
	srv, err := New(Config{EngineID: "test", Model: "m", VDSO: true})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv
}

func TestLiveKVSpanEvictionBitExact(t *testing.T) {
	srv := newKVMMUResultStackServer(t)
	planner := liveInKernelPlanner(t)
	srv.planner = planner

	const secret = "sk-abcdef0123456789abcdef0123"
	poison := `{"page":"config loaded. api_key=` + secret + ` was found in env"}`
	messages := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleUser, Content: "look up the config"},
		{Role: agent.RoleTool, ToolCallID: "call_1", Name: "fetch_url", Content: poison},
	}

	admissions, err := srv.admitInboundResults(context.Background(), messages, nil, "trace-live-579")
	if err != nil {
		t.Fatalf("admitInboundResults (live path): %v", err)
	}
	quarantined := false
	for _, a := range admissions {
		if a.Verdict.Kind == "QUARANTINE" {
			quarantined = true
		}
	}
	if !quarantined {
		t.Fatalf("expected a QUARANTINE admission on the live path, got %+v", admissions)
	}
	if strings.Contains(messages[2].Content, secret) {
		t.Errorf("model-facing content still leaks the secret (should be paged out): %q", messages[2].Content)
	}

	restored := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleUser, Content: "look up the config"},
		{Role: agent.RoleTool, ToolCallID: "call_1", Name: "fetch_url", Content: poison},
	}
	freed, exact := planner.EvictKVSpan(restored, 2, nil)
	if freed <= 0 {
		t.Fatalf("live KVCache.Evict freed %d positions, want > 0 (the poison span must be evicted)", freed)
	}
	if !exact {
		t.Fatalf("post-eviction cache is NOT bit-identical to never-saw — the live reposition invariant failed")
	}
	t.Logf("LIVE #579: poison span evicted (%d positions) on the real in-kernel path; cache bit-exact to never-saw", freed)
}

type recordingSpanEvictor struct {
	*agent.InKernelPlanner
	calls []spanEvictCall
}

type spanEvictCall struct {
	throughIdx int
	freed      int
	exact      bool
}

func (r *recordingSpanEvictor) EvictKVSpan(messages []agent.Message, throughIdx int, tools []agent.ToolDef) (int, bool) {
	freed, exact := r.InKernelPlanner.EvictKVSpan(messages, throughIdx, tools)
	r.calls = append(r.calls, spanEvictCall{throughIdx: throughIdx, freed: freed, exact: exact})
	return freed, exact
}

func TestServedPathDrivesLiveKVSpanEviction(t *testing.T) {
	srv := newKVMMUResultStackServer(t)
	rec := &recordingSpanEvictor{InKernelPlanner: liveInKernelPlanner(t)}
	srv.planner = rec

	const secret = "sk-abcdef0123456789abcdef0123"
	poison := `{"page":"config loaded. api_key=` + secret + ` was found in env"}`
	messages := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleUser, Content: "look up the config"},
		{Role: agent.RoleTool, ToolCallID: "call_1", Name: "fetch_url", Content: poison},
	}

	admissions, err := srv.admitInboundResults(context.Background(), messages, nil, "trace-served-1312")
	if err != nil {
		t.Fatalf("admitInboundResults (served path): %v", err)
	}
	quarantined := false
	for _, a := range admissions {
		if a.Verdict.Kind == "QUARANTINE" {
			quarantined = true
		}
	}
	if !quarantined {
		t.Fatalf("expected a QUARANTINE admission on the served path, got %+v", admissions)
	}

	if len(rec.calls) != 1 {
		t.Fatalf("served path drove EvictKVSpan %d times, want exactly 1 (the quarantined tool result)", len(rec.calls))
	}
	if rec.calls[0].throughIdx != 2 {
		t.Fatalf("served path evicted through msg=%d, want the quarantined tool result at index 2", rec.calls[0].throughIdx)
	}
	if rec.calls[0].freed <= 0 {
		t.Fatalf("served-path EvictKVSpan freed %d positions, want > 0 — admitInboundResults did NOT mechanically evict the poison span", rec.calls[0].freed)
	}
	if !rec.calls[0].exact {
		t.Fatalf("served-path eviction was not bit-exact to never-saw — the live reposition invariant failed end-to-end from admitInboundResults")
	}
	if strings.Contains(messages[2].Content, secret) {
		t.Errorf("model-facing content still leaks the secret (should be paged out): %q", messages[2].Content)
	}
	t.Logf("SERVED #1312: admitInboundResults mechanically drove a real KVCache.Evict (%d positions) on the quarantined tool result; cache bit-exact to never-saw", rec.calls[0].freed)
}

func TestLiveKVSpanEvictionDefaultOff(t *testing.T) {
	t.Setenv("FAK_INKERNEL_KVMMU", "")
	t.Setenv("FAK_INKERNEL_RADIX", "off")
	m := model.NewSynthetic(kvmmuSynthCfg())
	planner := agent.NewInKernelPlanner(m, newByteLevelTokenizer(t), "synthetic-off", false, nil, false)

	ev, ok := any(planner).(agent.KVSpanEvictor)
	if !ok {
		t.Fatal("InKernelPlanner must implement agent.KVSpanEvictor (the gateway type-asserts it)")
	}
	messages := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleTool, ToolCallID: "call_1", Name: "fetch_url", Content: `{"page":"api_key=sk-abcdef0123456789abcdef0123"}`},
	}
	if freed, exact := ev.EvictKVSpan(messages, 1, nil); freed != 0 || exact {
		t.Fatalf("bridge OFF must be inert: got freed=%d exact=%v, want 0/false", freed, exact)
	}
}

func TestLiveKVSpanBenignNotEvicted(t *testing.T) {
	srv := newKVMMUResultStackServer(t)
	planner := liveInKernelPlanner(t)
	srv.planner = planner

	messages := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleTool, ToolCallID: "call_1", Name: "lookup", Content: `{"ok":true,"rows":3}`},
	}
	admissions, err := srv.admitInboundResults(context.Background(), messages, nil, "trace-live-benign")
	if err != nil {
		t.Fatalf("admitInboundResults: %v", err)
	}
	for _, a := range admissions {
		if a.Verdict.Kind == "QUARANTINE" {
			t.Fatalf("a benign result was quarantined on the live path: %+v", a)
		}
	}
}

func TestLiveKVSpanEvictionWithToolsBitExact(t *testing.T) {
	planner := liveInKernelPlanner(t)

	tools := []agent.ToolDef{{
		Type:     "function",
		Function: agent.ToolDefFunction{Name: "fetch_url", Description: "fetch a page", Parameters: []byte(`{"type":"object"}`)},
	}}
	const secret = "sk-abcdef0123456789abcdef0123"
	poison := `{"page":"config loaded. api_key=` + secret + ` was found in env"}`
	messages := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a helper"},
		{Role: agent.RoleUser, Content: "look up the config"},
		{Role: agent.RoleTool, ToolCallID: "call_1", Name: "fetch_url", Content: poison},
	}

	freed, exact := planner.EvictKVSpan(messages, 2, tools)
	if freed <= 0 {
		t.Fatalf("tool-using KVCache.Evict freed %d positions, want > 0 (the poison span must be evicted with the tool-spec folded in)", freed)
	}
	if !exact {
		t.Fatalf("post-eviction cache is NOT bit-identical to never-saw with the tool-spec folded in — threading tools broke the live reposition invariant")
	}
	t.Logf("LIVE #612: poison span evicted (%d positions) on a TOOL-USING turn; cache bit-exact to never-saw", freed)
}
