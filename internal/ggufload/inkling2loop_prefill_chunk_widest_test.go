package ggufload

import "testing"

func TestInkling2WidestAdmittedChunk(t *testing.T) {
	for _, c := range []struct {
		want, limit, got int
	}{
		{1024, 1024, 1024},
		{1024, 880, 880},
		{1024, 887, 880},
		{2048, 1500, 1488},
		{1024, 512, inkling2PrefillChunkBase},
		{1024, 0, inkling2PrefillChunkBase},
		{512, 4096, inkling2PrefillChunkBase},
	} {
		tried := 0
		got := inkling2WidestAdmitted(c.want, func(chunk int) bool {
			tried++
			if chunk%16 != 0 || chunk <= inkling2PrefillChunkBase || chunk > c.want {
				t.Fatalf("want %d: probed chunk %d", c.want, chunk)
			}
			return chunk <= c.limit
		})
		if got != c.got {
			t.Fatalf("want %d limit %d: admitted %d, want %d (%d probes)", c.want, c.limit, got, c.got, tried)
		}
	}
}

func TestInkling2WidestAdmittedChunkFitsResidentBudget(t *testing.T) {
	hp := inkling2MiniKVShape()
	hp.ExpertsUsed, hp.ExpertWidth, hp.RelLength = 8, 1152, 16
	const ctx, padK = 2048, 2048
	need := func(chunk int) int64 {
		return inkling2ResidentKVBytesForLocal(hp, ctx, true, chunk, Inkling2KVFP8, Inkling2KVF32) +
			inkling2ResidentOtherBytes(hp, inkling2ArenaFloats, chunk, padK)
	}
	fits := func(free int64) func(int) bool {
		return func(chunk int) bool {
			other := inkling2ResidentOtherBytes(hp, inkling2ArenaFloats, chunk, padK)
			_, err := inkling2KVFitForLocal(hp, ctx, true, chunk, Inkling2KVFP8, Inkling2KVF32, other, free)
			return err == nil
		}
	}
	free := need(768)*100/85 + 1
	if fits(free)(1024) {
		t.Fatalf("free %d admits 1024; the fixture no longer models a short card", free)
	}
	if !fits(free)(inkling2PrefillChunkBase) {
		t.Fatalf("free %d refuses the base chunk", free)
	}
	got := inkling2WidestAdmitted(1024, fits(free))
	if got < 768 || got >= 1024 {
		t.Fatalf("admitted %d, want a wide chunk in [768, 1024)", got)
	}
	if fits(free)(got + 16) {
		t.Fatalf("admitted %d but %d also fits", got, got+16)
	}
	if !fits(need(1024)*100/85 + 1)(1024) {
		t.Fatal("a card with room for 1024 refuses it")
	}
}

func TestInkling2AutoCtxChunkKeepsDefaultContext(t *testing.T) {
	ctxFor := func(c int) int { return 40192 - (c-inkling2PrefillChunkBase)*76 }
	for _, c := range []struct{ want, got int }{
		{512, 512},
		{1024, 976},
		{2048, 976},
	} {
		got := inkling2AutoCtxChunk(c.want, ctxFor)
		if got != c.got || ctxFor(got) < Inkling2ResidentCtxDefault {
			t.Fatalf("want %d: chunk %d (ctx %d), want %d", c.want, got, ctxFor(got), c.got)
		}
	}
	if got := inkling2AutoCtxChunk(1024, func(int) int { return 768 }); got != inkling2PrefillChunkBase {
		t.Fatalf("a card that leaves 768 tokens at every wide chunk kept chunk %d", got)
	}
	if got := inkling2AutoCtxChunk(1024, func(int) int { return 65536 }); got != 1024 {
		t.Fatalf("a roomy card narrowed 1024 to %d", got)
	}
}
