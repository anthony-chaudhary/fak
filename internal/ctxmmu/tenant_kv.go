package ctxmmu

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

var (
	// ErrTenantRequired is returned when an explicit tenant-scoped KV operation omits tenant scope.
	ErrTenantRequired = errors.New("ctxmmu: tenant scope required")

	// ErrTenantQuotaExceeded is returned when an admission exceeds a tenant's KV byte quota.
	ErrTenantQuotaExceeded = errors.New("ctxmmu: tenant KV byte quota exceeded")

	// ErrInvalidTenantQuota is returned when a negative per-tenant byte quota is configured.
	ErrInvalidTenantQuota = errors.New("ctxmmu: tenant KV byte quota must be non-negative")

	// ErrCrossTenantReuseRefused is returned when a lookup or mutation crosses a tenant boundary.
	ErrCrossTenantReuseRefused = errors.New("ctxmmu: cross-tenant KV reuse refused")
)

// TenantQuotaPolicy governs behavior when a tenant's KV byte usage exceeds its quota.
type TenantQuotaPolicy string

const (
	// TenantQuotaEvict evicts resident entries belonging to the same tenant (role-then-LRU)
	// to fit within that tenant's byte quota; single entries larger than the quota are refused.
	TenantQuotaEvict TenantQuotaPolicy = "evict"
	// TenantQuotaRefuse refuses admissions that would push the tenant above its byte quota
	// without evicting resident entries.
	TenantQuotaRefuse TenantQuotaPolicy = "refuse"
)

// DeriveTenantKVIdentity derives a collision-resistant KV/prefix identity key from
// both tenant scope and token sequence content ("kv1_<64hex>"). Identical token
// sequences under different tenants never produce the same identity key.
func DeriveTenantKVIdentity(tenant string, tokens []int) (string, error) {
	if strings.TrimSpace(tenant) == "" {
		return "", ErrTenantRequired
	}
	h := sha256.New()
	h.Write([]byte("fak.ctxmmu.kv_identity.tokens.v1\x00"))
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], uint64(len(tenant)))
	h.Write(buf[:])
	h.Write([]byte(tenant))
	binary.LittleEndian.PutUint64(buf[:], uint64(len(tokens)))
	h.Write(buf[:])
	for _, tok := range tokens {
		binary.LittleEndian.PutUint64(buf[:], uint64(tok))
		h.Write(buf[:])
	}
	return "kv1_" + hex.EncodeToString(h.Sum(nil)), nil
}

// DeriveTenantPrefixBytesIdentity derives a collision-resistant KV/prefix identity key
// from both tenant scope and raw prefix bytes ("kv1_<64hex>"). Identical prefix bytes
// under different tenants never produce the same identity key.
func DeriveTenantPrefixBytesIdentity(tenant string, prefix []byte) (string, error) {
	if strings.TrimSpace(tenant) == "" {
		return "", ErrTenantRequired
	}
	h := sha256.New()
	h.Write([]byte("fak.ctxmmu.kv_identity.bytes.v1\x00"))
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], uint64(len(tenant)))
	h.Write(buf[:])
	h.Write([]byte(tenant))
	binary.LittleEndian.PutUint64(buf[:], uint64(len(prefix)))
	h.Write(buf[:])
	h.Write(prefix)
	return "kv1_" + hex.EncodeToString(h.Sum(nil)), nil
}

func prefixBytesToTokens(prefix []byte) []int {
	if len(prefix) == 0 {
		return nil
	}
	out := make([]int, len(prefix))
	for i, b := range prefix {
		out[i] = int(b) + 1
	}
	return out
}

func spillLookupKey(tenantRef, tokHash string) string {
	if tenantRef == "" {
		return tokHash
	}
	return tenantRef + ":" + tokHash
}

func (c *TieredPromptCache) trieForTenantLocked(tenantRef string) *PromptTrie {
	if tenantRef == "" {
		return c.trie
	}
	if c.tenantTries == nil {
		return nil
	}
	return c.tenantTries[tenantRef]
}

func (c *TieredPromptCache) ensureTrieForTenantLocked(tenantRef string) *PromptTrie {
	if tenantRef == "" {
		return c.trie
	}
	if c.tenantTries == nil {
		c.tenantTries = make(map[string]*PromptTrie)
	}
	tr := c.tenantTries[tenantRef]
	if tr == nil {
		tr = NewPromptTrie()
		c.tenantTries[tenantRef] = tr
	}
	return tr
}

func (c *TieredPromptCache) deleteFromTrieLocked(entry *PromptEntry) {
	if entry == nil {
		return
	}
	if entry.TenantRef == "" {
		c.trie.Delete(entry.Tokens)
		return
	}
	if tr := c.tenantTries[entry.TenantRef]; tr != nil {
		tr.Delete(entry.Tokens)
		if tr.Size() == 0 {
			delete(c.tenantTries, entry.TenantRef)
		}
	}
}

func (c *TieredPromptCache) addTenantBytesLocked(tenantRef string, delta int64) {
	if tenantRef == "" || delta == 0 {
		return
	}
	if c.tenantBytes == nil {
		c.tenantBytes = make(map[string]int64)
	}
	next := c.tenantBytes[tenantRef] + delta
	if next <= 0 {
		delete(c.tenantBytes, tenantRef)
		return
	}
	c.tenantBytes[tenantRef] = next
}

func (c *TieredPromptCache) tenantQuotaLocked(tenantRef string) int64 {
	if tenantRef == "" {
		return 0
	}
	if c.tenantQuotas != nil {
		if q, ok := c.tenantQuotas[tenantRef]; ok {
			return q
		}
	}
	if c.config.DefaultTenantQuotaBytes > 0 {
		return c.config.DefaultTenantQuotaBytes
	}
	return 0
}

func (c *TieredPromptCache) ensureReceiptsLocked() *KVReceiptLedger {
	if c.receipts == nil {
		c.receipts = NewKVReceiptLedger(c.config.MaxReceipts)
	}
	return c.receipts
}

func (c *TieredPromptCache) recordReceiptLocked(r KVReceipt) KVReceipt {
	return c.ensureReceiptsLocked().Record(r)
}

// SetTenantQuotaBytes configures or updates the per-tenant KV byte ceiling (0 = unbounded).
func (c *TieredPromptCache) SetTenantQuotaBytes(tenant string, quotaBytes int64) error {
	ref := TenantScopeRef(tenant)
	if ref == "" {
		return ErrTenantRequired
	}
	if quotaBytes < 0 {
		return ErrInvalidTenantQuota
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tenantQuotas == nil {
		c.tenantQuotas = make(map[string]int64)
	}
	c.tenantQuotas[ref] = quotaBytes
	return nil
}

// TenantQuotaBytes returns the effective KV byte quota for tenant (0 = unbounded).
func (c *TieredPromptCache) TenantQuotaBytes(tenant string) int64 {
	ref := TenantScopeRef(tenant)
	if ref == "" {
		return 0
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.tenantQuotaLocked(ref)
}

// TenantBytes returns the resident KV byte footprint currently charged to tenant.
func (c *TieredPromptCache) TenantBytes(tenant string) int64 {
	ref := TenantScopeRef(tenant)
	if ref == "" {
		return 0
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.tenantBytes[ref]
}

// evictOneForTenantLocked evicts a single victim belonging strictly to tenantRef
// in role-then-LRU order (assistant -> user -> system), returning the evicted entry and bytes.
func (c *TieredPromptCache) evictOneForTenantLocked(tenantRef string) (*PromptEntry, int64, bool) {
	var targetID string
	for _, list := range [][]string{c.assistantLRU, c.userLRU, c.systemLRU} {
		for _, id := range list {
			if e, ok := c.entries[id]; ok && e.TenantRef == tenantRef {
				targetID = id
				break
			}
		}
		if targetID != "" {
			break
		}
	}
	if targetID == "" {
		return nil, 0, false
	}
	entry, found := c.entries[targetID]
	if !found {
		return nil, 0, false
	}
	evictedBytes := entry.ByteSize()
	if c.diskStore != nil {
		_ = c.spillEntryLocked(entry)
	}
	c.deleteEntryLocked(entry)
	c.evictions++
	return entry, evictedBytes, true
}

// enforceTenantQuotaLocked ensures admitting byteSize (optionally replacing reclaimBytes
// from an existing same-tenant entry) satisfies tenantRef's byte quota, evicting same-tenant
// entries or refusing according to TenantQuotaPolicy.
func (c *TieredPromptCache) enforceTenantQuotaLocked(tenantRef, identityKey string, byteSize, reclaimBytes int64) (KVReceipt, error) {
	return c.enforceTenantQuotaWithIDLocked(tenantRef, identityKey, "", byteSize, reclaimBytes)
}

func (c *TieredPromptCache) enforceTenantQuotaWithIDLocked(tenantRef, identityKey, reclaimID string, byteSize, reclaimBytes int64) (KVReceipt, error) {
	quota := c.tenantQuotaLocked(tenantRef)
	if quota <= 0 {
		return KVReceipt{}, nil
	}

	curBytes := c.tenantBytes[tenantRef]
	if byteSize > quota {
		c.ensureReceiptsLocked().RecordQuotaPressure()
		rec := c.recordReceiptLocked(KVReceipt{
			TenantRef:   tenantRef,
			IdentityKey: identityKey,
			Outcome:     KVOutcomeRefusedQuota,
			TenantBytes: curBytes,
			QuotaBytes:  quota,
		})
		return rec, ErrTenantQuotaExceeded
	}

	projected := curBytes - reclaimBytes + byteSize
	if projected <= quota {
		return KVReceipt{}, nil
	}

	c.ensureReceiptsLocked().RecordQuotaPressure()

	switch c.config.TenantQuotaPolicy {
	case TenantQuotaRefuse:
		rec := c.recordReceiptLocked(KVReceipt{
			TenantRef:   tenantRef,
			IdentityKey: identityKey,
			Outcome:     KVOutcomeRefusedQuota,
			TenantBytes: curBytes,
			QuotaBytes:  quota,
		})
		return rec, ErrTenantQuotaExceeded
	case TenantQuotaEvict:
		// Handled below.
	default:
		// Empty policy defaults to TenantQuotaEvict.
	}

	for (c.tenantBytes[tenantRef] - reclaimBytes + byteSize) > quota {
		evicted, evictedBytes, ok := c.evictOneForTenantLocked(tenantRef)
		if !ok {
			rec := c.recordReceiptLocked(KVReceipt{
				TenantRef:   tenantRef,
				IdentityKey: identityKey,
				Outcome:     KVOutcomeRefusedQuota,
				TenantBytes: c.tenantBytes[tenantRef],
				QuotaBytes:  quota,
			})
			return rec, ErrTenantQuotaExceeded
		}
		if reclaimBytes > 0 && reclaimID != "" {
			if _, stillPresent := c.entries[reclaimID]; !stillPresent {
				reclaimBytes = 0
			}
		}
		c.recordReceiptLocked(KVReceipt{
			TenantRef:    tenantRef,
			IdentityKey:  evicted.IdentityKey,
			Outcome:      KVOutcomeEvictedQuota,
			EvictedBytes: evictedBytes,
			TenantBytes:  c.tenantBytes[tenantRef],
			QuotaBytes:   quota,
		})
	}
	return KVReceipt{}, nil
}

type crossTenantMatchMode int

const (
	crossMatchExact crossTenantMatchMode = iota
	crossMatchLongestPrefix
	crossMatchTrimmable
)

func trieMatchesMode(tr *PromptTrie, tokens []int, mode crossTenantMatchMode) bool {
	if tr == nil || tr.Size() == 0 {
		return false
	}
	switch mode {
	case crossMatchExact:
		return tr.ExactMatch(tokens) != nil
	case crossMatchLongestPrefix:
		_, n := tr.LongestPrefix(tokens)
		return n > 0
	case crossMatchTrimmable:
		_, n, _, ok := tr.FindTrimmablePrefix(tokens)
		return ok && n > 0
	default:
		return false
	}
}

// hasCrossTenantPrefixMatchLocked checks (read-only, without mutating recency or returning
// foreign state) whether another tenant scope holds a matching prefix for tokens.
func (c *TieredPromptCache) hasCrossTenantPrefixMatchLocked(tenantRef string, tokens []int, mode crossTenantMatchMode) bool {
	if len(tokens) == 0 {
		return false
	}
	if tenantRef != "" && trieMatchesMode(c.trie, tokens, mode) {
		return true
	}
	for otherRef, tr := range c.tenantTries {
		if otherRef == tenantRef {
			continue
		}
		if trieMatchesMode(tr, tokens, mode) {
			return true
		}
	}
	tokHash := tokensHashKey(tokens)
	for k := range c.spilledByTokens {
		if k == tokHash && tenantRef != "" {
			return true
		}
		if strings.HasSuffix(k, ":"+tokHash) && !strings.HasPrefix(k, tenantRef+":") {
			return true
		}
	}
	return false
}

func (c *TieredPromptCache) entryBytesPerTokLocked(entry *PromptEntry) int64 {
	if entry != nil && entry.Buffer != nil {
		entry.Buffer.mu.RLock()
		bpt := int64(entry.Buffer.BytesPerTok)
		entry.Buffer.mu.RUnlock()
		if bpt > 0 {
			return bpt
		}
	}
	if c.config.BytesPerTok > 0 {
		return int64(c.config.BytesPerTok)
	}
	return 2
}

// PutForTenant inserts a tenant-isolated KV/prefix entry, enforcing per-tenant byte quotas
// and emitting a neutral KVReceipt.
func (c *TieredPromptCache) PutForTenant(tenant string, role PromptRole, tokens []int, buffer *CacheBuffer) (*PromptEntry, KVReceipt, error) {
	return c.PutWithIDForTenant(tenant, "", role, tokens, buffer)
}

// PutWithIDForTenant inserts a tenant-isolated KV/prefix entry under an explicit ID,
// refusing cross-tenant ID collisions, enforcing per-tenant byte quotas, and emitting a neutral KVReceipt.
func (c *TieredPromptCache) PutWithIDForTenant(tenant, id string, role PromptRole, tokens []int, buffer *CacheBuffer) (*PromptEntry, KVReceipt, error) {
	identityKey, err := DeriveTenantKVIdentity(tenant, tokens)
	if err != nil {
		return nil, KVReceipt{}, err
	}
	return c.putWithIdentityLockedOrAcquire(tenant, id, identityKey, role, tokens, buffer)
}

// PutPrefixBytesForTenant inserts raw prefix bytes under a tenant-isolated KV identity,
// charging exact byte footprint against the tenant's quota and emitting a neutral KVReceipt.
func (c *TieredPromptCache) PutPrefixBytesForTenant(tenant string, role PromptRole, prefix []byte) (*PromptEntry, KVReceipt, error) {
	identityKey, err := DeriveTenantPrefixBytesIdentity(tenant, prefix)
	if err != nil {
		return nil, KVReceipt{}, err
	}
	if len(prefix) == 0 {
		return nil, KVReceipt{}, errors.New("ctxmmu: cannot cache empty prompt tokens")
	}
	tokens := prefixBytesToTokens(prefix)
	buf := NewCacheBuffer(len(prefix), len(prefix), 1)
	copy(buf.Data, prefix)
	return c.putWithIdentityLockedOrAcquire(tenant, "", identityKey, role, tokens, buf)
}

func (c *TieredPromptCache) putWithIdentityLockedOrAcquire(tenant, id, identityKey string, role PromptRole, tokens []int, buffer *CacheBuffer) (*PromptEntry, KVReceipt, error) {
	tenantRef := TenantScopeRef(tenant)
	if tenantRef == "" {
		return nil, KVReceipt{}, ErrTenantRequired
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	return c.putForTenantLocked(tenantRef, id, identityKey, role, tokens, buffer, 0, 0)
}

func (c *TieredPromptCache) putForTenantLocked(tenantRef, id, identityKey string, role PromptRole, tokens []int, buffer *CacheBuffer, reusedBytes int64, reusedTokens int) (*PromptEntry, KVReceipt, error) {
	if len(tokens) == 0 {
		return nil, KVReceipt{}, errors.New("ctxmmu: cannot cache empty prompt tokens")
	}
	if !role.IsValid() {
		role = RoleAssistant
	}

	if id != "" {
		if existing, found := c.entries[id]; found && existing.TenantRef != tenantRef {
			rec := c.recordReceiptLocked(KVReceipt{
				TenantRef:   tenantRef,
				IdentityKey: identityKey,
				Outcome:     KVOutcomeRefusedCrossTenant,
				TenantBytes: c.tenantBytes[tenantRef],
				QuotaBytes:  c.tenantQuotaLocked(tenantRef),
			})
			return nil, rec, ErrCrossTenantReuseRefused
		}
	}

	tokenCount := len(tokens)
	if c.config.MaxTokens > 0 && tokenCount > c.config.MaxTokens {
		return nil, KVReceipt{}, ErrCacheCapacityExceeded
	}
	sequenceLen, bytesPerTok := int64(tokenCount), int64(c.config.BytesPerTok)
	if buffer != nil {
		buffer.mu.RLock()
		sequenceLen, bytesPerTok = int64(buffer.SequenceLen), int64(buffer.BytesPerTok)
		buffer.mu.RUnlock()
	}
	if sequenceLen > 0 && bytesPerTok > math.MaxInt64/sequenceLen {
		return nil, KVReceipt{}, ErrCacheCapacityExceeded
	}
	byteSize := sequenceLen * bytesPerTok
	if c.config.MaxBytes > 0 && byteSize > c.config.MaxBytes {
		return nil, KVReceipt{}, ErrCacheCapacityExceeded
	}

	var reclaimBytes int64
	var reclaimID string
	var sameTokenExisting *PromptEntry
	if id != "" {
		if existing, found := c.entries[id]; found && existing.TenantRef == tenantRef {
			reclaimBytes = existing.ByteSize()
			reclaimID = existing.ID
		}
	} else if tr := c.trieForTenantLocked(tenantRef); tr != nil {
		if existing := tr.ExactMatch(tokens); existing != nil && existing.TenantRef == tenantRef {
			sameTokenExisting = existing
			reclaimBytes = existing.ByteSize()
			reclaimID = existing.ID
		}
	}

	if rec, err := c.enforceTenantQuotaWithIDLocked(tenantRef, identityKey, reclaimID, byteSize, reclaimBytes); err != nil {
		return nil, rec, err
	}

	if c.shortPromptRejectedLocked(tokenCount, byteSize) {
		return nil, KVReceipt{}, ErrShortPromptRejected
	}

	if id == "" {
		if sameTokenExisting != nil {
			id = sameTokenExisting.ID
		} else {
			c.nextID++
			id = fmt.Sprintf("prompt-%d", c.nextID)
		}
	}

	c.evictUnderPressure(tokenCount, byteSize)

	if existing, found := c.entries[id]; found {
		c.deleteEntryLocked(existing)
	} else if tr := c.trieForTenantLocked(tenantRef); tr != nil {
		if existing := tr.ExactMatch(tokens); existing != nil {
			c.deleteEntryLocked(existing)
		}
	}

	tokensCopy := make([]int, len(tokens))
	copy(tokensCopy, tokens)

	entry := &PromptEntry{
		ID:          id,
		TenantRef:   tenantRef,
		IdentityKey: identityKey,
		Role:        role,
		Tokens:      tokensCopy,
		Buffer:      buffer,
		CreatedAt:   time.Now(),
		LastAccess:  time.Now(),
		AccessCount: 1,
		bytesPerTok: c.config.BytesPerTok,
	}

	entry.anchors = c.ladderAnchorsForTenantLocked(tenantRef, entry.Tokens)
	c.entries[id] = entry
	c.ensureTrieForTenantLocked(tenantRef).Insert(entry.Tokens, entry)
	c.totalTokens += tokenCount
	c.totalBytes += byteSize
	c.addTenantBytesLocked(tenantRef, byteSize)

	switch role {
	case RoleAssistant:
		c.assistantLRU = append(c.assistantLRU, id)
	case RoleUser:
		c.userLRU = append(c.userLRU, id)
	case RoleSystem:
		c.systemLRU = append(c.systemLRU, id)
	}

	if c.diskStore != nil && c.shouldWriteThroughRoleLocked(role) {
		if err := c.spillEntryLocked(entry); err != nil {
			c.deleteEntryLocked(entry)
			return nil, KVReceipt{}, err
		}
	}

	chargedTokens := tokenCount - reusedTokens
	if chargedTokens < 0 {
		chargedTokens = 0
	}
	chargedBytes := byteSize - reusedBytes
	if chargedBytes < 0 {
		chargedBytes = 0
	}
	outcome := KVOutcomeCharged
	if reusedBytes > 0 && chargedBytes == 0 {
		outcome = KVOutcomeReused
	}
	rec := c.recordReceiptLocked(KVReceipt{
		TenantRef:     tenantRef,
		IdentityKey:   identityKey,
		Outcome:       outcome,
		ReusedBytes:   reusedBytes,
		ChargedBytes:  chargedBytes,
		ReusedTokens:  reusedTokens,
		ChargedTokens: chargedTokens,
		TenantBytes:   c.tenantBytes[tenantRef],
		QuotaBytes:    c.tenantQuotaLocked(tenantRef),
	})
	return entry, rec, nil
}

// GetForTenant performs a tenant-isolated exact-match lookup. If another tenant holds
// the identical token sequence, reuse is refused across the tenant boundary and a
// neutral refused_cross_tenant receipt + contention metric are emitted.
func (c *TieredPromptCache) GetForTenant(tenant string, tokens []int) (*PromptEntry, KVReceipt, bool) {
	identityKey, err := DeriveTenantKVIdentity(tenant, tokens)
	if err != nil {
		return nil, KVReceipt{}, false
	}
	tenantRef := TenantScopeRef(tenant)

	c.mu.Lock()
	defer c.mu.Unlock()

	if tr := c.trieForTenantLocked(tenantRef); tr != nil {
		if entry := tr.ExactMatch(tokens); entry != nil && entry.TenantRef == tenantRef {
			c.touchEntryLocked(entry)
			c.hits++
			rec := c.recordReceiptLocked(KVReceipt{
				TenantRef:    tenantRef,
				IdentityKey:  entry.IdentityKey,
				Outcome:      KVOutcomeReused,
				ReusedBytes:  entry.ByteSize(),
				ReusedTokens: len(entry.Tokens),
				TenantBytes:  c.tenantBytes[tenantRef],
				QuotaBytes:   c.tenantQuotaLocked(tenantRef),
			})
			return entry, rec, true
		}
	}

	if c.diskStore != nil && len(c.spilledByTokens) > 0 {
		sKey := spillLookupKey(tenantRef, tokensHashKey(tokens))
		if id, ok := c.spilledByTokens[sKey]; ok {
			if recovered, err := c.recoverEntryLocked(id); err == nil && recovered != nil && recovered.TenantRef == tenantRef {
				c.touchEntryLocked(recovered)
				c.hits++
				rec := c.recordReceiptLocked(KVReceipt{
					TenantRef:    tenantRef,
					IdentityKey:  recovered.IdentityKey,
					Outcome:      KVOutcomeReused,
					ReusedBytes:  recovered.ByteSize(),
					ReusedTokens: len(recovered.Tokens),
					TenantBytes:  c.tenantBytes[tenantRef],
					QuotaBytes:   c.tenantQuotaLocked(tenantRef),
				})
				return recovered, rec, true
			}
		}
	}

	c.misses++
	if c.hasCrossTenantPrefixMatchLocked(tenantRef, tokens, crossMatchExact) {
		rec := c.recordReceiptLocked(KVReceipt{
			TenantRef:   tenantRef,
			IdentityKey: identityKey,
			Outcome:     KVOutcomeRefusedCrossTenant,
			TenantBytes: c.tenantBytes[tenantRef],
			QuotaBytes:  c.tenantQuotaLocked(tenantRef),
		})
		return nil, rec, false
	}
	return nil, KVReceipt{}, false
}

// GetLongestPrefixForTenant performs a tenant-isolated longest-prefix lookup.
// Reuse across tenant boundaries is strictly refused and recorded as contention.
func (c *TieredPromptCache) GetLongestPrefixForTenant(tenant string, tokens []int) (*PromptEntry, int, KVReceipt, bool) {
	identityKey, err := DeriveTenantKVIdentity(tenant, tokens)
	if err != nil {
		return nil, 0, KVReceipt{}, false
	}
	tenantRef := TenantScopeRef(tenant)

	c.mu.Lock()
	defer c.mu.Unlock()

	if tr := c.trieForTenantLocked(tenantRef); tr != nil {
		if entry, matchLen := tr.LongestPrefix(tokens); entry != nil && matchLen > 0 && entry.TenantRef == tenantRef {
			c.touchEntryLocked(entry)
			c.hits++
			reusedBytes := int64(matchLen) * c.entryBytesPerTokLocked(entry)
			rec := c.recordReceiptLocked(KVReceipt{
				TenantRef:    tenantRef,
				IdentityKey:  entry.IdentityKey,
				Outcome:      KVOutcomeReused,
				ReusedBytes:  reusedBytes,
				ReusedTokens: matchLen,
				TenantBytes:  c.tenantBytes[tenantRef],
				QuotaBytes:   c.tenantQuotaLocked(tenantRef),
			})
			return entry, matchLen, rec, true
		}
	}

	c.misses++
	if c.hasCrossTenantPrefixMatchLocked(tenantRef, tokens, crossMatchLongestPrefix) {
		rec := c.recordReceiptLocked(KVReceipt{
			TenantRef:   tenantRef,
			IdentityKey: identityKey,
			Outcome:     KVOutcomeRefusedCrossTenant,
			TenantBytes: c.tenantBytes[tenantRef],
			QuotaBytes:  c.tenantQuotaLocked(tenantRef),
		})
		return nil, 0, rec, false
	}
	return nil, 0, KVReceipt{}, false
}

// LookupTrimmableForTenant performs a tenant-isolated exact, longest, or trimmable prefix lookup.
func (c *TieredPromptCache) LookupTrimmableForTenant(tenant string, tokens []int) (*PromptEntry, int, int, KVReceipt, bool) {
	identityKey, err := DeriveTenantKVIdentity(tenant, tokens)
	if err != nil {
		return nil, 0, 0, KVReceipt{}, false
	}
	tenantRef := TenantScopeRef(tenant)

	c.mu.Lock()
	defer c.mu.Unlock()

	if tr := c.trieForTenantLocked(tenantRef); tr != nil {
		if entry, matchedLen, trimLen, ok := tr.FindTrimmablePrefix(tokens); ok && entry != nil && entry.TenantRef == tenantRef {
			c.touchEntryLocked(entry)
			if trimLen > 0 {
				c.trimHits++
			} else {
				c.hits++
			}
			reusedBytes := int64(matchedLen) * c.entryBytesPerTokLocked(entry)
			rec := c.recordReceiptLocked(KVReceipt{
				TenantRef:    tenantRef,
				IdentityKey:  entry.IdentityKey,
				Outcome:      KVOutcomeReused,
				ReusedBytes:  reusedBytes,
				ReusedTokens: matchedLen,
				TenantBytes:  c.tenantBytes[tenantRef],
				QuotaBytes:   c.tenantQuotaLocked(tenantRef),
			})
			return entry, matchedLen, trimLen, rec, true
		}
	}

	c.misses++
	if c.hasCrossTenantPrefixMatchLocked(tenantRef, tokens, crossMatchTrimmable) {
		rec := c.recordReceiptLocked(KVReceipt{
			TenantRef:   tenantRef,
			IdentityKey: identityKey,
			Outcome:     KVOutcomeRefusedCrossTenant,
			TenantBytes: c.tenantBytes[tenantRef],
			QuotaBytes:  c.tenantQuotaLocked(tenantRef),
		})
		return nil, 0, 0, rec, false
	}
	return nil, 0, 0, KVReceipt{}, false
}

// GetByIDForTenant looks up an entry by ID only if owned by tenant; cross-tenant ID access is refused.
func (c *TieredPromptCache) GetByIDForTenant(tenant, id string) (*PromptEntry, KVReceipt, bool) {
	tenantRef := TenantScopeRef(tenant)
	if tenantRef == "" || id == "" {
		return nil, KVReceipt{}, false
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if entry, found := c.entries[id]; found {
		if entry.TenantRef != tenantRef {
			c.misses++
			rec := c.recordReceiptLocked(KVReceipt{
				TenantRef:   tenantRef,
				Outcome:     KVOutcomeRefusedCrossTenant,
				TenantBytes: c.tenantBytes[tenantRef],
				QuotaBytes:  c.tenantQuotaLocked(tenantRef),
			})
			return nil, rec, false
		}
		c.touchEntryLocked(entry)
		c.hits++
		rec := c.recordReceiptLocked(KVReceipt{
			TenantRef:    tenantRef,
			IdentityKey:  entry.IdentityKey,
			Outcome:      KVOutcomeReused,
			ReusedBytes:  entry.ByteSize(),
			ReusedTokens: len(entry.Tokens),
			TenantBytes:  c.tenantBytes[tenantRef],
			QuotaBytes:   c.tenantQuotaLocked(tenantRef),
		})
		return entry, rec, true
	}

	if c.diskStore != nil {
		if meta, isSpilled := c.spilled[id]; isSpilled {
			if meta.TenantRef != tenantRef {
				c.misses++
				rec := c.recordReceiptLocked(KVReceipt{
					TenantRef:   tenantRef,
					Outcome:     KVOutcomeRefusedCrossTenant,
					TenantBytes: c.tenantBytes[tenantRef],
					QuotaBytes:  c.tenantQuotaLocked(tenantRef),
				})
				return nil, rec, false
			}
			if recovered, err := c.recoverEntryLocked(id); err == nil && recovered != nil {
				c.touchEntryLocked(recovered)
				c.hits++
				rec := c.recordReceiptLocked(KVReceipt{
					TenantRef:    tenantRef,
					IdentityKey:  recovered.IdentityKey,
					Outcome:      KVOutcomeReused,
					ReusedBytes:  recovered.ByteSize(),
					ReusedTokens: len(recovered.Tokens),
					TenantBytes:  c.tenantBytes[tenantRef],
					QuotaBytes:   c.tenantQuotaLocked(tenantRef),
				})
				return recovered, rec, true
			}
		}
	}

	c.misses++
	return nil, KVReceipt{}, false
}

// DeleteForTenant removes an exact token-sequence entry from tenant's isolated scope.
func (c *TieredPromptCache) DeleteForTenant(tenant string, tokens []int) bool {
	tenantRef := TenantScopeRef(tenant)
	if tenantRef == "" {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	tr := c.trieForTenantLocked(tenantRef)
	if tr == nil {
		return false
	}
	entry := tr.ExactMatch(tokens)
	if entry == nil || entry.TenantRef != tenantRef {
		return false
	}
	c.deleteEntryLocked(entry)
	return true
}

// AdmitTenantKV performs atomic tenant-isolated reuse-or-charge for a token prefix:
//   - exact same-tenant match -> reuses in place (ChargedBytes == 0, Outcome == KVOutcomeReused);
//   - partial same-tenant prefix match -> reuses matched prefix bytes and charges only the suffix while caching the extended entry;
//   - cold in tenant scope -> records cross-tenant contention if another tenant held a matching prefix, then charges the full entry against tenant's quota.
func (c *TieredPromptCache) AdmitTenantKV(tenant string, role PromptRole, tokens []int, buffer *CacheBuffer) (*PromptEntry, KVReceipt, error) {
	identityKey, err := DeriveTenantKVIdentity(tenant, tokens)
	if err != nil {
		return nil, KVReceipt{}, err
	}
	return c.admitTenantWithIdentity(tenant, identityKey, role, tokens, buffer)
}

// AdmitTenantPrefixBytes performs atomic tenant-isolated reuse-or-charge for raw prefix bytes,
// accounting exact byte footprint against the tenant's byte quota and emitting neutral receipts.
func (c *TieredPromptCache) AdmitTenantPrefixBytes(tenant string, role PromptRole, prefix []byte) (*PromptEntry, KVReceipt, error) {
	identityKey, err := DeriveTenantPrefixBytesIdentity(tenant, prefix)
	if err != nil {
		return nil, KVReceipt{}, err
	}
	if len(prefix) == 0 {
		return nil, KVReceipt{}, errors.New("ctxmmu: cannot cache empty prompt tokens")
	}
	tokens := prefixBytesToTokens(prefix)
	buf := NewCacheBuffer(len(prefix), len(prefix), 1)
	copy(buf.Data, prefix)
	return c.admitTenantWithIdentity(tenant, identityKey, role, tokens, buf)
}

func (c *TieredPromptCache) admitTenantWithIdentity(tenant, identityKey string, role PromptRole, tokens []int, buffer *CacheBuffer) (*PromptEntry, KVReceipt, error) {
	tenantRef := TenantScopeRef(tenant)
	if tenantRef == "" {
		return nil, KVReceipt{}, ErrTenantRequired
	}
	if len(tokens) == 0 {
		return nil, KVReceipt{}, errors.New("ctxmmu: cannot cache empty prompt tokens")
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	var reusedBytes int64
	var reusedTokens int

	if tr := c.trieForTenantLocked(tenantRef); tr != nil {
		if exact := tr.ExactMatch(tokens); exact != nil && exact.TenantRef == tenantRef {
			c.touchEntryLocked(exact)
			c.hits++
			rec := c.recordReceiptLocked(KVReceipt{
				TenantRef:    tenantRef,
				IdentityKey:  exact.IdentityKey,
				Outcome:      KVOutcomeReused,
				ReusedBytes:  exact.ByteSize(),
				ReusedTokens: len(exact.Tokens),
				TenantBytes:  c.tenantBytes[tenantRef],
				QuotaBytes:   c.tenantQuotaLocked(tenantRef),
			})
			return exact, rec, nil
		}
		if prefixEntry, matchLen := tr.LongestPrefix(tokens); prefixEntry != nil && matchLen > 0 && prefixEntry.TenantRef == tenantRef {
			c.touchEntryLocked(prefixEntry)
			c.hits++
			reusedTokens = matchLen
			reusedBytes = int64(matchLen) * c.entryBytesPerTokLocked(prefixEntry)
		}
	}

	if reusedTokens == 0 {
		c.misses++
		if c.hasCrossTenantPrefixMatchLocked(tenantRef, tokens, crossMatchLongestPrefix) {
			c.recordReceiptLocked(KVReceipt{
				TenantRef:   tenantRef,
				IdentityKey: identityKey,
				Outcome:     KVOutcomeRefusedCrossTenant,
				TenantBytes: c.tenantBytes[tenantRef],
				QuotaBytes:  c.tenantQuotaLocked(tenantRef),
			})
		}
	}

	return c.putForTenantLocked(tenantRef, "", identityKey, role, tokens, buffer, reusedBytes, reusedTokens)
}

// Receipts returns a chronological copy of retained neutral KV receipts on this cache.
func (c *TieredPromptCache) Receipts() []KVReceipt {
	if c == nil {
		return nil
	}
	c.mu.RLock()
	r := c.receipts
	c.mu.RUnlock()
	return r.Snapshot()
}

// ReceiptsForTenant returns retained neutral KV receipts scoped to tenant.
func (c *TieredPromptCache) ReceiptsForTenant(tenant string) []KVReceipt {
	if c == nil {
		return nil
	}
	c.mu.RLock()
	r := c.receipts
	c.mu.RUnlock()
	return r.SnapshotForTenant(tenant)
}

// TenantMetrics snapshots neutral KV receipt totals, contention counters, and per-tenant occupancy.
func (c *TieredPromptCache) TenantMetrics() TenantKVMetrics {
	if c == nil {
		return (*KVReceiptLedger)(nil).Metrics(nil)
	}
	c.mu.RLock()
	seen := make(map[string]bool, len(c.tenantBytes)+len(c.tenantQuotas))
	for ref := range c.tenantBytes {
		seen[ref] = true
	}
	for ref := range c.tenantQuotas {
		seen[ref] = true
	}
	refs := make([]string, 0, len(seen))
	for ref := range seen {
		refs = append(refs, ref)
	}
	sort.Strings(refs)

	tenants := make([]TenantKVOccupancy, 0, len(refs))
	for _, ref := range refs {
		res := c.tenantBytes[ref]
		quota := c.tenantQuotaLocked(ref)
		var util float64
		if quota > 0 {
			util = float64(res) / float64(quota)
		}
		tenants = append(tenants, TenantKVOccupancy{
			TenantRef:        ref,
			ResidentBytes:    res,
			QuotaBytes:       quota,
			UtilizationRatio: util,
		})
	}
	ledger := c.receipts
	c.mu.RUnlock()

	return ledger.Metrics(tenants)
}

// WritePrometheus writes cache occupancy and tenant KV receipt/contention metrics in Prometheus exposition format.
func (c *TieredPromptCache) WritePrometheus(w io.Writer) {
	if w == nil || c == nil {
		return
	}
	st := c.Stats()
	var b strings.Builder
	b.WriteString("# HELP fak_ctxmmu_prompt_cache_entries Current resident prompt cache entries. WITNESSED: tracked in-process by TieredPromptCache.\n")
	b.WriteString("# TYPE fak_ctxmmu_prompt_cache_entries gauge\n")
	fmt.Fprintf(&b, "fak_ctxmmu_prompt_cache_entries %d\n", st.TotalEntries)

	b.WriteString("# HELP fak_ctxmmu_prompt_cache_bytes Current resident prompt cache bytes. WITNESSED: tracked in-process by TieredPromptCache.\n")
	b.WriteString("# TYPE fak_ctxmmu_prompt_cache_bytes gauge\n")
	fmt.Fprintf(&b, "fak_ctxmmu_prompt_cache_bytes %d\n", st.TotalBytes)

	_, _ = io.WriteString(w, b.String())
	c.TenantMetrics().WritePrometheus(w)
}

// PrometheusMetrics returns the Prometheus text exposition for this cache and its tenant KV metrics.
func (c *TieredPromptCache) PrometheusMetrics() string {
	if c == nil {
		return ""
	}
	var b strings.Builder
	c.WritePrometheus(&b)
	return b.String()
}

var (
	defaultTenantPromptCache = DefaultTieredPromptCache()
	mmuTenantCacheMu         sync.Mutex
	mmuTenantCaches          = make(map[*MMU]*TieredPromptCache)
)

// TenantPromptCache returns the tenant-isolated TieredPromptCache associated with this MMU.
func (m *MMU) TenantPromptCache() *TieredPromptCache {
	if m == nil {
		return defaultTenantPromptCache
	}
	mmuTenantCacheMu.Lock()
	defer mmuTenantCacheMu.Unlock()
	cache := mmuTenantCaches[m]
	if cache == nil {
		cache = DefaultTieredPromptCache()
		mmuTenantCaches[m] = cache
	}
	return cache
}

// WritePrometheus writes MMU paging/quarantine counters and attached tenant KV metrics in Prometheus format.
func (m *MMU) WritePrometheus(w io.Writer) {
	if w == nil || m == nil {
		return
	}
	q, total, _ := m.PollutionRate()
	var b strings.Builder
	b.WriteString("# HELP fak_ctxmmu_results_admitted_total Tool results evaluated by the context MMU gate. WITNESSED: counted in-process by MMU.\n")
	b.WriteString("# TYPE fak_ctxmmu_results_admitted_total counter\n")
	fmt.Fprintf(&b, "fak_ctxmmu_results_admitted_total %d\n", total)

	b.WriteString("# HELP fak_ctxmmu_results_quarantined_total Tool results held out of context by quarantine floor. WITNESSED: counted in-process by MMU.\n")
	b.WriteString("# TYPE fak_ctxmmu_results_quarantined_total counter\n")
	fmt.Fprintf(&b, "fak_ctxmmu_results_quarantined_total %d\n", q)

	b.WriteString("# HELP fak_ctxmmu_results_paged_total Oversize tool results paged out to pointer stubs. WITNESSED: counted in-process by MMU.\n")
	b.WriteString("# TYPE fak_ctxmmu_results_paged_total counter\n")
	fmt.Fprintf(&b, "fak_ctxmmu_results_paged_total %d\n", atomic.LoadInt64(&m.paged))

	_, _ = io.WriteString(w, b.String())
	m.TenantPromptCache().WritePrometheus(w)
}

// PrometheusMetrics returns the Prometheus text exposition for this MMU and its tenant KV cache.
func (m *MMU) PrometheusMetrics() string {
	if m == nil {
		return ""
	}
	var b strings.Builder
	m.WritePrometheus(&b)
	return b.String()
}
