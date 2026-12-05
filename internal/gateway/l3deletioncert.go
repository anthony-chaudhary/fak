package gateway

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

const L3DeletionScopeWorkingSet = "l3-working-set"

const l3DeletionRungSchema = "fak.l3-deletion-rung/v1"

var bannedL3DeletionScopeTokens = []string{"deleted-everywhere", "weights", "backups", "replicas", "embeddings"}

type L3PoolWitness interface {
	Exists(keys []string) []bool
}

type L3KeyState struct {
	Key     string `json:"key"`
	Present bool   `json:"present"`
}

type L3DeletionRung struct {
	Schema      string       `json:"schema"`       // l3DeletionRungSchema
	Scope       string       `json:"scope"`        // verbatim "l3-working-set" — never an over-claim
	Subject     string       `json:"subject"`      // the evicted span's digest — binds the rung to the box cert
	PageKeys    []string     `json:"page_keys"`    // the external L3 page-keys that backed the span (non-empty, sorted)
	KeyStates   []L3KeyState `json:"key_states"`   // post-delete presence bit per page-key (1:1 with PageKeys, key order)
	AllMiss     bool         `json:"all_miss"`     // true iff every KeyStates.Present == false (the all-miss witness)
	ChainDigest string       `json:"chain_digest"` // keyless sha256 fold over the rung — reproducible + tamper-evident
}

func ResolveL3PageKeys(pages []abi.Ref) []string {
	keys := make([]string, 0, len(pages))
	for _, p := range pages {
		keys = append(keys, p.Digest)
	}
	return keys
}

func MintL3DeletionRung(subject string, pageKeys []string, pool L3PoolWitness) (L3DeletionRung, error) {
	if len(pageKeys) == 0 {
		return L3DeletionRung{}, fmt.Errorf("gateway: refusing to mint an L3 deletion rung with no page-keys (nothing to witness gone)")
	}
	if pool == nil {
		return L3DeletionRung{}, fmt.Errorf("gateway: L3 deletion rung needs a pool witness")
	}
	keys := append([]string(nil), pageKeys...)
	sort.Strings(keys) // deterministic key order => reproducible chain (AC #7)

	present := pool.Exists(keys) // CONTROL PATH: presence bits only, no payload read (§6.5)
	if len(present) != len(keys) {
		return L3DeletionRung{}, fmt.Errorf("gateway: pool witness returned %d presence bits for %d page-keys", len(present), len(keys))
	}

	states := make([]L3KeyState, len(keys))
	allMiss := true
	for i, k := range keys {
		states[i] = L3KeyState{Key: k, Present: present[i]}
		if present[i] {
			allMiss = false
		}
	}

	rung := L3DeletionRung{
		Schema:    l3DeletionRungSchema,
		Scope:     L3DeletionScopeWorkingSet,
		Subject:   subject,
		PageKeys:  keys,
		KeyStates: states,
		AllMiss:   allMiss,
	}
	rung.ChainDigest = l3DeletionChainDigest(rung)
	return rung, nil
}

func VerifyL3DeletionRung(r L3DeletionRung) error {
	if r.Schema != l3DeletionRungSchema {
		return fmt.Errorf("l3 deletion rung: unknown schema %q (want %q)", r.Schema, l3DeletionRungSchema)
	}
	if r.Scope != L3DeletionScopeWorkingSet {
		return fmt.Errorf("l3 deletion rung: scope %q is not the honest %q token", r.Scope, L3DeletionScopeWorkingSet)
	}
	for _, tok := range bannedL3DeletionScopeTokens {
		if strings.Contains(r.Scope, tok) {
			return fmt.Errorf("l3 deletion rung: scope carries over-claim token %q (scope must stay %q)", tok, L3DeletionScopeWorkingSet)
		}
	}
	if len(r.PageKeys) == 0 {
		return fmt.Errorf("l3 deletion rung: empty page-key set (nothing witnessed gone)")
	}
	if len(r.KeyStates) != len(r.PageKeys) {
		return fmt.Errorf("l3 deletion rung: all-miss witness absent or incomplete (%d states for %d page-keys)", len(r.KeyStates), len(r.PageKeys))
	}
	allMiss := true
	for i, s := range r.KeyStates {
		if s.Key != r.PageKeys[i] {
			return fmt.Errorf("l3 deletion rung: witness key %q does not match named page-key %q at index %d (witness disagrees with the page-key set)", s.Key, r.PageKeys[i], i)
		}
		if s.Present {
			allMiss = false
		}
	}
	if !allMiss {
		return fmt.Errorf("l3 deletion rung: a page-key still resolves in the pool — deletion NOT witnessed (not all-miss)")
	}
	if r.AllMiss != allMiss {
		return fmt.Errorf("l3 deletion rung: recorded all_miss=%v disagrees with the witness states", r.AllMiss)
	}
	if got := l3DeletionChainDigest(r); got != r.ChainDigest {
		return fmt.Errorf("l3 deletion rung: chain digest mismatch (rung altered after mint)")
	}
	return nil
}

func l3DeletionChainDigest(r L3DeletionRung) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s\n", l3DeletionRungSchema)
	fmt.Fprintf(h, "scope=%s\n", r.Scope)
	fmt.Fprintf(h, "subject=%s\n", r.Subject)
	for _, s := range r.KeyStates {
		fmt.Fprintf(h, "key=%s present=%t\n", s.Key, s.Present)
	}
	return hex.EncodeToString(h.Sum(nil))
}
