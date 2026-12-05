package gateway

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func l3DelSpan(t *testing.T, contents ...string) (pool *MockL3Backend, keys []string, subject string) {
	t.Helper()
	pool = NewMockL3Backend()
	refs := make([]abi.Ref, 0, len(contents))
	var joined strings.Builder
	for _, c := range contents {
		b := []byte(c)
		refs = append(refs, abi.Ref{Kind: abi.RefRegion, Digest: l3Digest(b), Len: int64(len(b)), Scope: abi.ScopeAgent})
		joined.WriteString(c)
	}
	keys = ResolveL3PageKeys(refs) // the Ref.Digest -> page-key seam
	for i, k := range keys {
		pool.Set(k, []byte(contents[i]), L3PageMeta{Digest: k, Scope: abi.ScopeAgent, OwnerTag: "tenant-A"})
	}
	subject = "sha256:" + l3Digest([]byte(joined.String()))
	return pool, keys, subject
}

func TestL3DeletionRung_MintNamesKeysAllMissAndVerifies(t *testing.T) {
	pool, keys, subject := l3DelSpan(t, "alice page 0", "alice page 1", "alice page 2")
	if len(keys) == 0 {
		t.Fatalf("resolver returned an empty page-key set")
	}
	for _, k := range keys {
		pool.Delete(k) // the store's fire-and-forget OP_DELETE
	}

	rung, err := MintL3DeletionRung(subject, keys, pool)
	if err != nil {
		t.Fatalf("MintL3DeletionRung: %v", err)
	}
	if len(rung.PageKeys) != len(keys) {
		t.Fatalf("rung names %d page-keys, want %d", len(rung.PageKeys), len(keys))
	}
	gotSet := map[string]bool{}
	for _, k := range rung.PageKeys {
		gotSet[k] = true
	}
	for _, k := range keys {
		if !gotSet[k] {
			t.Fatalf("rung omits resolved page-key %q", k)
		}
	}
	if !rung.AllMiss {
		t.Fatalf("post-delete witness must be all-miss, got AllMiss=false: %+v", rung.KeyStates)
	}
	if rung.Subject != subject {
		t.Fatalf("rung subject = %q, want bound %q", rung.Subject, subject)
	}
	if err := VerifyL3DeletionRung(rung); err != nil {
		t.Fatalf("freshly minted rung did not verify: %v", err)
	}
}

func TestL3DeletionRung_NotAllMissRejected(t *testing.T) {
	pool, keys, subject := l3DelSpan(t, "page 0", "page 1", "still-resident page 2")
	for _, k := range keys[:len(keys)-1] {
		pool.Delete(k)
	}
	rung, err := MintL3DeletionRung(subject, keys, pool)
	if err != nil {
		t.Fatalf("MintL3DeletionRung: %v", err)
	}
	if rung.AllMiss {
		t.Fatalf("a still-resident page must make AllMiss=false")
	}
	if err := VerifyL3DeletionRung(rung); err == nil {
		t.Fatalf("a not-all-miss rung must fail verification")
	}
}

func TestL3DeletionRung_TamperFailsClosed(t *testing.T) {
	pool, keys, subject := l3DelSpan(t, "p0", "p1", "p2")
	for _, k := range keys {
		pool.Delete(k)
	}
	good, err := MintL3DeletionRung(subject, keys, pool)
	if err != nil {
		t.Fatalf("MintL3DeletionRung: %v", err)
	}
	if err := VerifyL3DeletionRung(good); err != nil {
		t.Fatalf("baseline rung must verify: %v", err)
	}

	tampers := map[string]func(r *L3DeletionRung){
		"flip-presence-bit": func(r *L3DeletionRung) { r.KeyStates[0].Present = true },
		"relabel-key":       func(r *L3DeletionRung) { r.KeyStates[0].Key = "forged-key" },
		"drop-a-page-key": func(r *L3DeletionRung) {
			r.PageKeys = r.PageKeys[:len(r.PageKeys)-1]
			r.KeyStates = r.KeyStates[:len(r.KeyStates)-1]
		},
		"forge-chain-digest": func(r *L3DeletionRung) {
			r.ChainDigest = strings.Repeat("0", len(r.ChainDigest))
		},
		"forge-all-miss-bit": func(r *L3DeletionRung) { r.AllMiss = false },
	}
	for name, mut := range tampers {
		t.Run(name, func(t *testing.T) {
			forged := deepCopyRung(good)
			mut(&forged)
			if err := VerifyL3DeletionRung(forged); err == nil {
				t.Fatalf("tamper %q passed verification", name)
			}
		})
	}
}

func TestL3DeletionRung_ScopeIsHonestWorkingSet(t *testing.T) {
	pool, keys, subject := l3DelSpan(t, "a", "b")
	for _, k := range keys {
		pool.Delete(k)
	}
	rung, err := MintL3DeletionRung(subject, keys, pool)
	if err != nil {
		t.Fatalf("MintL3DeletionRung: %v", err)
	}
	if rung.Scope != L3DeletionScopeWorkingSet {
		t.Fatalf("scope = %q, want %q", rung.Scope, L3DeletionScopeWorkingSet)
	}
	b, _ := json.Marshal(rung)
	for _, tok := range bannedL3DeletionScopeTokens {
		if strings.Contains(string(b), tok) {
			t.Fatalf("marshaled rung carries over-claim token %q", tok)
		}
	}
	forged := deepCopyRung(rung)
	forged.Scope = "deleted-everywhere"
	if err := VerifyL3DeletionRung(forged); err == nil {
		t.Fatalf("an over-claim scope must be refused")
	}
}

func TestL3DeletionRung_ControlPathNoPayload(t *testing.T) {
	contents := []string{"SECRET-api-key-0", "SECRET-api-key-1"}
	pool, keys, subject := l3DelSpan(t, contents...)
	for _, k := range keys {
		pool.Delete(k)
	}
	rung, err := MintL3DeletionRung(subject, keys, pool)
	if err != nil {
		t.Fatalf("MintL3DeletionRung: %v", err)
	}
	b, _ := json.Marshal(rung)
	for _, c := range contents {
		if strings.Contains(string(b), c) {
			t.Fatalf("rung leaked page payload %q (control-path-only violated)", c)
		}
	}
}

func TestL3DeletionRung_Deterministic(t *testing.T) {
	pool, keys, subject := l3DelSpan(t, "x0", "x1", "x2", "x3")
	for _, k := range keys {
		pool.Delete(k)
	}
	a, err := MintL3DeletionRung(subject, keys, pool)
	if err != nil {
		t.Fatalf("mint a: %v", err)
	}
	shuffled := []string{keys[2], keys[0], keys[3], keys[1]}
	c, err := MintL3DeletionRung(subject, shuffled, pool)
	if err != nil {
		t.Fatalf("mint c: %v", err)
	}
	ja, _ := json.Marshal(a)
	jc, _ := json.Marshal(c)
	if string(ja) != string(jc) {
		t.Fatalf("rung is not deterministic:\n a=%s\n c=%s", ja, jc)
	}
}

func TestL3DeletionRung_StructuralRefusals(t *testing.T) {
	if _, err := MintL3DeletionRung("subj", nil, NewMockL3Backend()); err == nil {
		t.Fatalf("empty page-key set must be refused")
	}
	if _, err := MintL3DeletionRung("subj", []string{"k0"}, nil); err == nil {
		t.Fatalf("nil pool witness must be refused")
	}
}

func TestMockL3Backend_ExistsAndDelete(t *testing.T) {
	pool := NewMockL3Backend()
	k := l3Digest([]byte("page"))
	pool.Set(k, []byte("page"), L3PageMeta{Digest: k, Scope: abi.ScopeAgent, OwnerTag: "tenant-A"})

	if got := pool.Exists([]string{k, "absent"}); len(got) != 2 || !got[0] || got[1] {
		t.Fatalf("Exists = %v, want [true false]", got)
	}
	if !pool.Delete(k) {
		t.Fatalf("Delete of a resident key should report true")
	}
	if pool.Delete(k) {
		t.Fatalf("Delete is idempotent: a second delete reports false")
	}
	if got := pool.Exists([]string{k}); got[0] {
		t.Fatalf("key must be absent after delete")
	}
}

func deepCopyRung(r L3DeletionRung) L3DeletionRung {
	out := r
	out.PageKeys = append([]string(nil), r.PageKeys...)
	out.KeyStates = append([]L3KeyState(nil), r.KeyStates...)
	return out
}
