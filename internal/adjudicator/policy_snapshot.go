package adjudicator

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// PolicySnapshot returns an isolated copy of the currently installed capability
// floor. Callers may diff or retain the result without racing a later SetPolicy.
func (a *Adjudicator) PolicySnapshot() Policy {
	p := a.state.Load().policy
	p.Allow = cloneBoolMap(p.Allow)
	p.AllowPrefix = append([]string(nil), p.AllowPrefix...)
	p.Deny = cloneReasonMap(p.Deny)
	p.SelfModifyGlobs = append([]string(nil), p.SelfModifyGlobs...)
	p.BlockedPathGlobs = append([]string(nil), p.BlockedPathGlobs...)
	p.ArgPredicates = append([]ArgPredicate(nil), p.ArgPredicates...)
	if p.Profile != nil {
		profile := *p.Profile
		p.Profile = &profile
	}
	p.AdvisoryReasons = cloneReasonBoolMap(p.AdvisoryReasons)
	return p
}

func cloneBoolMap(src map[string]bool) map[string]bool {
	if src == nil {
		return nil
	}
	dst := make(map[string]bool, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

func cloneReasonMap(src map[string]abi.ReasonCode) map[string]abi.ReasonCode {
	if src == nil {
		return nil
	}
	dst := make(map[string]abi.ReasonCode, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

func cloneReasonBoolMap(src map[abi.ReasonCode]bool) map[abi.ReasonCode]bool {
	if src == nil {
		return nil
	}
	dst := make(map[abi.ReasonCode]bool, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

// MemoPurity marks whether a policy check is pure (stateless, deterministic)
// and therefore eligible for ExactMemo caching. Stateful checks (clock, budget,
// circuit breaker, temporal) must never be memoized.
type MemoPurity uint8

const (
	MemoImpure MemoPurity = iota
	MemoPure
)

// ExactMemoKey computes a domain-separated, length-prefixed SHA-256 key for
// pure policy check memoization.
func ExactMemoKey(domain, policyDigest string, payload []byte) string {
	h := sha256.New()
	writeLenPrefixed(h, []byte("fak.exactmemo.v1"))
	writeLenPrefixed(h, []byte(domain))
	writeLenPrefixed(h, []byte(policyDigest))
	writeLenPrefixed(h, payload)
	return hex.EncodeToString(h.Sum(nil))
}

func writeLenPrefixed(h interface{ Write([]byte) (int, error) }, b []byte) {
	var lenBuf [8]byte
	binary.BigEndian.PutUint64(lenBuf[:], uint64(len(b)))
	_, _ = h.Write(lenBuf[:])
	_, _ = h.Write(b)
}

type memoEntry struct {
	key     string
	verdict abi.Verdict
	bytes   int
}

// ExactMemo is a bounded, thread-safe memoization table for pure-only policy checks,
// enforcing both entry-count and total-byte caps.
type ExactMemo struct {
	mu         sync.Mutex
	maxEntries int
	maxBytes   int
	usedBytes  int
	entries    map[string]memoEntry
	order      []string
}

// NewExactMemo creates an ExactMemo bounded by maxEntries and maxBytes.
func NewExactMemo(maxEntries, maxBytes int) *ExactMemo {
	if maxEntries <= 0 {
		maxEntries = 1024
	}
	if maxBytes <= 0 {
		maxBytes = 1024 * 1024
	}
	return &ExactMemo{
		maxEntries: maxEntries,
		maxBytes:   maxBytes,
		entries:    make(map[string]memoEntry),
	}
}

// Get returns a cached verdict if present.
func (m *ExactMemo) Get(key string) (abi.Verdict, bool) {
	if m == nil || key == "" {
		return abi.Verdict{}, false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	ent, ok := m.entries[key]
	if !ok {
		return abi.Verdict{}, false
	}
	return cloneVerdict(ent.verdict), true
}

// Put stores a verdict for a pure check, respecting count and byte bounds.
// Impure checks (purity != MemoPure) or entries larger than maxBytes are ignored.
func (m *ExactMemo) Put(key string, purity MemoPurity, v abi.Verdict, entryBytes int) bool {
	if m == nil || key == "" || purity != MemoPure {
		return false
	}
	if entryBytes < 0 {
		entryBytes = 0
	}
	if entryBytes > m.maxBytes {
		return false
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if prev, exists := m.entries[key]; exists {
		m.usedBytes -= prev.bytes
		m.entries[key] = memoEntry{key: key, verdict: cloneVerdict(v), bytes: entryBytes}
		m.usedBytes += entryBytes
		m.evictLocked()
		return true
	}

	m.entries[key] = memoEntry{key: key, verdict: cloneVerdict(v), bytes: entryBytes}
	m.order = append(m.order, key)
	m.usedBytes += entryBytes
	m.evictLocked()
	return true
}

func (m *ExactMemo) evictLocked() {
	for (len(m.entries) > m.maxEntries || m.usedBytes > m.maxBytes) && len(m.order) > 0 {
		oldest := m.order[0]
		m.order = m.order[1:]
		if ent, ok := m.entries[oldest]; ok {
			m.usedBytes -= ent.bytes
			delete(m.entries, oldest)
		}
	}
}

// Stats returns the current entry count and tracked byte usage.
func (m *ExactMemo) Stats() (entries int, usedBytes int) {
	if m == nil {
		return 0, 0
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.entries), m.usedBytes
}

func cloneVerdict(v abi.Verdict) abi.Verdict {
	if v.Meta != nil {
		cp := make(map[string]string, len(v.Meta))
		for k, val := range v.Meta {
			cp[k] = val
		}
		v.Meta = cp
	}
	return v
}
