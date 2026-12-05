package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/guideddecode"
)

func byteTokenBytes(id int) []byte {
	if id < 0 || id >= 256 {
		return nil
	}
	return []byte{byte(id)}
}

func byteEncode(bs []byte) []int {
	ids := make([]int, len(bs))
	for i, b := range bs {
		ids[i] = int(b)
	}
	return ids
}

const envelopeSkeleton = `{"name":"get_weather","arguments":`

func TestFastForwardSpanSingleNameIsFullSkeleton(t *testing.T) {
	schema := guideddecode.ToolSchema{Names: []string{"get_weather"}}
	if got := string(FastForwardSpan(nil, schema)); got != envelopeSkeleton {
		t.Fatalf("span = %q, want %q", got, envelopeSkeleton)
	}
}

func TestFastForwardSpanStopsAtEnumBranch(t *testing.T) {
	schema := guideddecode.ToolSchema{Names: []string{"get_weather", "get_time"}}
	want := `{"name":"get_` // shared prefix "get_"; 'w' vs 't' is the branch
	if got := string(FastForwardSpan(nil, schema)); got != want {
		t.Fatalf("span = %q, want %q (stop at the enum branch)", got, want)
	}
}

func TestFastForwardSpanEmptyInValueRegion(t *testing.T) {
	schema := guideddecode.ToolSchema{Names: []string{"get_weather"}}
	if got := FastForwardSpan([]byte(envelopeSkeleton), schema); len(got) != 0 {
		t.Fatalf("value-region span = %q, want empty (unconstrained ⇒ draft nothing)", got)
	}
}

func TestFastForwardSpanIsSchemaDeterministic(t *testing.T) {
	schema := guideddecode.ToolSchema{Names: []string{"get_weather", "get_time"}}
	span := FastForwardSpan(nil, schema)
	if len(span) == 0 {
		t.Fatal("empty span")
	}
	cur := []byte{}
	for i, b := range span {
		allowed := guideddecode.AllowedNextBytes(cur, schema)
		if len(allowed) != 1 || !allowed[b] {
			t.Fatalf("span byte %d (%q) not the unique admissible byte: allowed=%v", i, b, allowed)
		}
		cur = append(cur, b)
	}
}

func TestFastForwardDraftGateOffIsInert(t *testing.T) {
	t.Setenv("FAK_NATIVE_GUIDED_DECODE", "0")
	d := &FastForwardDrafter{
		Schema:     guideddecode.ToolSchema{Names: []string{"get_weather"}},
		TokenBytes: byteTokenBytes,
		Encode:     byteEncode,
	}
	if got := d.Draft(nil); got != nil {
		t.Fatalf("gate off: Draft = %v, want nil (dormant)", got)
	}
}

func TestFastForwardDraftLiftsSpanToTokens(t *testing.T) {
	t.Setenv("FAK_NATIVE_GUIDED_DECODE", "1")
	d := &FastForwardDrafter{
		Schema:     guideddecode.ToolSchema{Names: []string{"get_weather"}},
		TokenBytes: byteTokenBytes,
		Encode:     byteEncode,
	}
	ids := d.Draft(nil)
	var got []byte
	for _, id := range ids {
		got = append(got, byteTokenBytes(id)...)
	}
	if string(got) != envelopeSkeleton {
		t.Fatalf("draft decodes to %q, want %q", got, envelopeSkeleton)
	}
}

func TestFastForwardDraftDropsNonMatchingToken(t *testing.T) {
	t.Setenv("FAK_NATIVE_GUIDED_DECODE", "1")
	badEncode := func(bs []byte) []int { return append(byteEncode(bs), 300) } // id 300: undecodable (>=256)
	d := &FastForwardDrafter{
		Schema:     guideddecode.ToolSchema{Names: []string{"get_weather"}},
		TokenBytes: byteTokenBytes,
		Encode:     badEncode,
	}
	ids := d.Draft(nil)
	var got []byte
	for _, id := range ids {
		got = append(got, byteTokenBytes(id)...)
	}
	if string(got) != envelopeSkeleton {
		t.Fatalf("draft with a bogus trailing token decodes to %q, want %q (bogus token dropped)", got, envelopeSkeleton)
	}
}

func TestFastForwardDraftAcceptedBySchemaMaskedVerify(t *testing.T) {
	t.Setenv("FAK_NATIVE_GUIDED_DECODE", "1")
	schema := guideddecode.ToolSchema{Names: []string{"get_weather"}}
	drafter := &FastForwardDrafter{Schema: schema, TokenBytes: byteTokenBytes, Encode: byteEncode}
	draft := drafter.Draft(nil)
	if len(draft) == 0 {
		t.Fatal("expected a non-empty structural draft")
	}

	m := NewSynthetic(cfgV(64, 4, 4, 2, 16, 128))
	s := m.NewSession()
	preLogits := s.Prefill([]int{1, 2, 3, 4, 5})
	verLogits := s.VerifyForward(draft, nil, nil)
	if len(verLogits) != len(draft) {
		t.Fatalf("VerifyForward returned %d logit vecs, want %d", len(verLogits), len(draft))
	}

	mask := &GuidedByteMask{Schema: schema, TokenBytes: byteTokenBytes}
	for j := 0; j < len(draft); j++ {
		logits, history := preLogits, []int(nil)
		if j > 0 {
			logits, history = verLogits[j-1], draft[:j]
		}
		masked := append([]float32(nil), logits...)
		mask.MaskLogits(history, masked)
		if got := argmaxV(masked); got != draft[j] {
			t.Fatalf("position %d: schema-masked target argmax=%d, drafted=%d — not 100%% accepted", j, got, draft[j])
		}
	}
}
