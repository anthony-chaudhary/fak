package gateway

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxplan"
)

func armContractBoundary(srv *Server) func() {
	prev := srv.planner
	srv.planner = &agent.HTTPPlanner{Provider: agent.ProviderAnthropic}
	srv.compactHistoryBudget = 1200
	srv.compactAnchorHead = true
	b := 1200
	a := 1
	prevVC := srv.VersionedConfig()
	_, _, _ = srv.PatchScalarConfig(ScalarConfigPatch{
		CompactHistoryBudget: &b,
		CompactAnchorHead:    &a,
	})
	return func() {
		srv.planner = prev
		_, _ = srv.SetScalarConfig(prevVC.Config)
	}
}

func crossCompactionBoundary(t *testing.T, srv *Server, trace string, nMsgs int) []byte {
	t.Helper()
	defer armContractBoundary(srv)()
	raw := pinSurvivalWireBody(t, nMsgs, 10, 3)
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode fixture: %v", err)
	}
	fired, reason := srv.compactAnthropicRawWithReason(req, 1000, trace)
	if !fired {
		t.Fatalf("fixture sanity: the %d-message body did not compact (reason %q) — there is no boundary to report", nMsgs, reason)
	}
	return raw
}

func completeContractTurn(t *testing.T, srv *Server, trace string, raw []byte) *anthropicTurn {
	t.Helper()
	req, err := agent.DecodeAnthropicMessagesRequest(raw)
	if err != nil {
		t.Fatalf("decode turn body: %v", err)
	}
	turn, err := srv.completeAnthropicTurn(context.Background(), req, trace, servedSessionTurn{}, "", "", "", "")
	if err != nil {
		t.Fatalf("completeAnthropicTurn: %v", err)
	}
	return turn
}

func boundaryNoteOf(turn *anthropicTurn) string {
	if len(turn.Blocks) == 0 {
		return ""
	}
	if b := turn.Blocks[0]; b.Type == "text" && strings.HasPrefix(b.Text, "[fak] context compaction boundary") {
		return b.Text
	}
	return ""
}

func contractClassCensus(t *testing.T, raw []byte) map[string]int {
	t.Helper()
	pages, _, ok := anthropicSurvivalPages(raw)
	if !ok {
		t.Fatal("fixture sanity: the body has no classifiable eviction domain")
	}
	census := map[string]int{}
	for _, p := range pages {
		census[p.Class().String()]++
	}
	return census
}

func TestCompactionContractNote(t *testing.T) {
	srv := newTestServer(t)
	const trace = "gw-compaction-contract"

	raw := crossCompactionBoundary(t, srv, trace, 160)
	turn := completeContractTurn(t, srv, trace, raw)

	if turn.Compaction == nil {
		t.Fatalf("a turn that crossed a compaction boundary carries no contract — the in-band note may " +
			"still render, but `fak.compaction` is then silently never emitted and an orchestrator that " +
			"reads no prose cannot see the boundary at all")
	}
	if ext := turn.fakExt(); ext == nil || ext.Compaction != turn.Compaction {
		t.Fatalf("fak extension = %+v, want it to carry the SAME record as the turn — taking a take-once "+
			"contract twice (once per channel) would serve one and starve the other", ext)
	}

	body, err := json.Marshal(anthropicMessageResponse{
		ID: turn.ID, Type: "message", Role: "assistant", Model: turn.Model,
		Content: turn.Blocks, StopReason: turn.Stop, Usage: turn.Usage, Fak: turn.fakExt(),
	})
	if err != nil {
		t.Fatalf("marshal response: %v", err)
	}
	var wire struct {
		Fak *struct {
			Compaction *CompactionContract `json:"compaction"`
		} `json:"fak"`
	}
	if err := json.Unmarshal(body, &wire); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if wire.Fak == nil || wire.Fak.Compaction == nil {
		t.Fatalf("the serialized response carries no fak.compaction:\n%s", body)
	}
	got := wire.Fak.Compaction
	if got.ContractVersion != compactionContractVersion {
		t.Errorf("contract_version = %d, want %d", got.ContractVersion, compactionContractVersion)
	}
	if got.Instruction != compactionContractInstruction {
		t.Errorf("instruction = %q, want the closed continuation token %q", got.Instruction, compactionContractInstruction)
	}
	if len(got.PreservedClasses) == 0 {
		t.Fatalf("preserved_classes is empty — the record says nothing about what survived: %+v", got)
	}

	census := contractClassCensus(t, raw)
	evictedSomething := false
	for _, split := range got.PreservedClasses {
		held, ok := census[split.Class]
		if !ok {
			t.Errorf("preserved_classes names class %q, of which the pre-compaction body held no page: census %v", split.Class, census)
			continue
		}
		if split.Kept+split.Evicted > held {
			t.Errorf("class %q reports %d kept + %d evicted = %d pages, but the body held only %d of that class",
				split.Class, split.Kept, split.Evicted, split.Kept+split.Evicted, held)
		}
		if split.Evicted > 0 {
			evictedSomething = true
		}
		if split.Class == ctxplan.ClassPinned.String() && split.Evicted != 0 {
			t.Errorf("PINNED reports %d evicted pages; the survival gate must never evict one", split.Evicted)
		}
	}
	if !evictedSomething {
		t.Errorf("no class reports an eviction, yet a contract was emitted — a boundary that shed nothing must emit nothing: %+v", got)
	}
	if got.EvictedByteCount <= 0 || got.EvictedByteCount >= len(raw) {
		t.Errorf("evicted_byte_count = %d, want a positive count below the whole body (%d)", got.EvictedByteCount, len(raw))
	}
	if n := replayableEvictedCount(got); len(got.ReplayablePageDigests) > n {
		t.Errorf("%d replayable digests for %d replayable evictions — a digest is a promise those bytes are recoverable",
			len(got.ReplayablePageDigests), n)
	}

	note := boundaryNoteOf(turn)
	if note == "" {
		t.Fatalf("the turn carries no leading in-band boundary note; blocks = %+v", turn.Blocks)
	}
	if note != compactionContractNote(turn.Compaction) {
		t.Errorf("the in-band note is not a rendering of the turn's own contract:\n note: %s\n want: %s",
			note, compactionContractNote(turn.Compaction))
	}
	if !strings.Contains(note, compactionContractInstruction) {
		t.Errorf("the note omits the continuation instruction — reporting only the loss is exactly the input that makes a model wrap up early: %s", note)
	}

	quiet := completeContractTurn(t, srv, trace, raw)
	if quiet.Compaction != nil {
		t.Errorf("a turn that crossed no boundary carries a contract: %+v", quiet.Compaction)
	}
	if n := boundaryNoteOf(quiet); n != "" {
		t.Errorf("a turn that crossed no boundary emitted a boundary note: %s", n)
	}
	if ext := quiet.fakExt(); ext != nil && ext.Compaction != nil {
		t.Errorf("a turn that crossed no boundary carries fak.compaction: %+v", ext.Compaction)
	}

	notes := 0
	distinct := map[string]bool{}
	for round := 0; round < 3; round++ {
		shed := crossCompactionBoundary(t, srv, trace, 160+40*round)
		reporting := completeContractTurn(t, srv, trace, shed)
		if n := boundaryNoteOf(reporting); n != "" {
			notes++
			distinct[n] = true
		} else {
			t.Errorf("boundary %d produced no note", round)
		}
		if reporting.Compaction == nil {
			t.Errorf("boundary %d produced no fak.compaction record", round)
		}
		if n := boundaryNoteOf(completeContractTurn(t, srv, trace, shed)); n != "" {
			t.Errorf("boundary %d was announced a second time, on a turn that crossed no boundary: %s", round, n)
		}
	}
	if notes != 3 {
		t.Fatalf("the 3-compaction fixture emitted %d notes, want exactly one per boundary", notes)
	}
	if len(distinct) != 3 {
		t.Errorf("the 3 boundaries emitted %d DISTINCT notes; each must describe its own shed, not repeat the first: %v", len(distinct), distinct)
	}
}
