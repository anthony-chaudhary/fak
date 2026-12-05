package ctxmmu

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"os"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/blobfs"
)

var (
	// ErrPromptNotFound indicates the specified prompt sequence was not found in cache.
	ErrPromptNotFound = errors.New("ctxmmu: prompt not found in cache")

	// ErrCacheCapacityExceeded indicates cache capacity limits were breached without eviction recourse.
	ErrCacheCapacityExceeded = errors.New("ctxmmu: cache capacity exceeded")
)

// PromptRole categorizes cached prompt segments according to conversational role.
type PromptRole string

const (
	RoleSystem    PromptRole = "system"
	RoleUser      PromptRole = "user"
	RoleAssistant PromptRole = "assistant"
)

// IsValid checks if the prompt role is one of the recognized roles.
func (r PromptRole) IsValid() bool {
	switch r {
	case RoleSystem, RoleUser, RoleAssistant:
		return true
	default:
		return false
	}
}

// RetentionPriority returns the retention priority score (higher = retained longer).
// RoleSystem (3, retain longest) > RoleUser (2) > RoleAssistant (1, evict first).
func (r PromptRole) RetentionPriority() int {
	switch r {
	case RoleSystem:
		return 3
	case RoleUser:
		return 2
	case RoleAssistant:
		return 1
	default:
		return 0
	}
}

// EvictionPriority returns the eviction order rank (lower = evicted earlier).
// RoleAssistant (1, evict first) -> RoleUser (2, evict next) -> RoleSystem (3, evict last).
func (r PromptRole) EvictionPriority() int {
	switch r {
	case RoleAssistant:
		return 1
	case RoleUser:
		return 2
	case RoleSystem:
		return 3
	default:
		return 1
	}
}

// CacheBuffer represents an allocated KV cache buffer slab that supports in-place
// zero-allocation logical sequence trimming.
type CacheBuffer struct {
	mu          sync.RWMutex
	SequenceLen int    `json:"sequence_len"`
	Capacity    int    `json:"capacity"`
	BytesPerTok int    `json:"bytes_per_tok"`
	Data        []byte `json:"-"`
	Allocated   bool   `json:"allocated"`
	TrimCount   int    `json:"trim_count"`
}

// NewCacheBuffer creates a new CacheBuffer pre-allocated to capacity tokens.
func NewCacheBuffer(seqLen int, capacity int, bytesPerTok int) *CacheBuffer {
	if capacity < seqLen {
		capacity = seqLen
	}
	if bytesPerTok <= 0 {
		bytesPerTok = 2 // default fp16
	}
	totalBytes := capacity * bytesPerTok
	data := make([]byte, totalBytes)
	return &CacheBuffer{
		SequenceLen: seqLen,
		Capacity:    capacity,
		BytesPerTok: bytesPerTok,
		Data:        data,
		Allocated:   true,
		TrimCount:   0,
	}
}

// Trim adjusts logical sequence bounds in-place without allocating new memory.
func (b *CacheBuffer) Trim(targetLen int) error {
	b.mu.Lock()
	defer b.mu.Unlock()

	if targetLen < 0 || targetLen > b.SequenceLen {
		return ErrTokenOutOfBounds
	}
	b.SequenceLen = targetLen
	b.TrimCount++
	return nil
}

// Len returns the current logical sequence length in tokens.
func (b *CacheBuffer) Len() int {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.SequenceLen
}

// Cap returns the total allocated capacity in tokens.
func (b *CacheBuffer) Cap() int {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.Capacity
}

// ByteSize returns the byte footprint of the active sequence length.
func (b *CacheBuffer) ByteSize() int64 {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return int64(b.SequenceLen * b.BytesPerTok)
}

// PromptEntry represents a cached prompt sequence with associated role, tokens, and KV buffer.
type PromptEntry struct {
	ID          string       `json:"id"`
	TenantRef   string       `json:"tenant_ref,omitempty"`
	IdentityKey string       `json:"identity_key,omitempty"`
	Role        PromptRole   `json:"role"`
	Tokens      []int        `json:"tokens"`
	Buffer      *CacheBuffer `json:"buffer,omitempty"`
	CreatedAt   time.Time    `json:"created_at"`
	LastAccess  time.Time    `json:"last_access"`
	AccessCount int64        `json:"access_count"`
	bytesPerTok int          `json:"-"`
	node        *TrieNode    `json:"-"`
	anchors     []int        `json:"-"` // lengths of resident strict-prefix entries (reusable-depth ladder)
}

// Len returns the number of tokens in the prompt entry.
func (e *PromptEntry) Len() int {
	return len(e.Tokens)
}

// ByteSize returns the estimated or actual byte size of the cached prompt.
func (e *PromptEntry) ByteSize() int64 {
	if e.Buffer != nil {
		return e.Buffer.ByteSize()
	}
	bpt := e.bytesPerTok
	if bpt <= 0 {
		bpt = 2
	}
	return int64(len(e.Tokens)) * int64(bpt)
}

// Trim adjusts the entry's token sequence and underlying buffer in-place to targetLen.
func (e *PromptEntry) Trim(targetLen int) error {
	if targetLen < 0 || targetLen > len(e.Tokens) {
		return ErrTokenOutOfBounds
	}
	e.Tokens = e.Tokens[:targetLen]
	if e.Buffer != nil {
		if err := e.Buffer.Trim(targetLen); err != nil {
			return err
		}
	}
	e.LastAccess = time.Now()
	return nil
}

// TieredCacheConfig configures capacity and eviction limits for TieredPromptCache.
type TieredCacheConfig struct {
	MaxTokens              int                `json:"max_tokens"`  // 0 = unbounded
	MaxEntries             int                `json:"max_entries"` // 0 = unbounded
	MaxBytes               int64              `json:"max_bytes"`   // 0 = unbounded
	BytesPerTok            int                `json:"bytes_per_tok"`
	HiCache                HiCacheTierOptions `json:"hicache,omitempty"`
	DiskStore              *blobfs.Store      `json:"-"`
	EnableTransferChecksum bool               `json:"enable_transfer_checksum,omitempty"`

	// LadderRetainDepth > 0 makes pressure sheds keep each lineage's deepest N rungs
	// before interior rungs. 0 = flat whole-entry role-then-LRU eviction.
	LadderRetainDepth int `json:"ladder_retain_depth,omitempty"`
	// MinSlotTokens > 0 refuses a shorter prompt when the cache is full and every
	// resident entry is at least 4x longer. 0 = no guard.
	MinSlotTokens int `json:"min_slot_tokens,omitempty"`
	// DefaultTenantQuotaBytes > 0 sets the default per-tenant KV byte quota when
	// no explicit override is registered via SetTenantQuotaBytes.
	DefaultTenantQuotaBytes int64 `json:"default_tenant_quota_bytes,omitempty"`
	// TenantQuotaPolicy governs per-tenant quota breaches ("evict" default, or "refuse").
	TenantQuotaPolicy TenantQuotaPolicy `json:"tenant_quota_policy,omitempty"`
	// MaxReceipts bounds the retained neutral KV receipt ring buffer (0 = DefaultMaxKVReceipts).
	MaxReceipts   int      `json:"max_receipts,omitempty"`
	ImagePadID    int      `json:"image_pad_id,omitempty"`
	ImagePayloads [][]byte `json:"-"`
}

// TieredCacheSpillStats reports single-node NVMe spillover and integrity metrics
// separately so TieredCacheStats equality checks stay unchanged.
type TieredCacheSpillStats struct {
	SpilledEntries     int   `json:"spilled_entries"`
	SpilledTotal       int64 `json:"spilled_total"`
	SpilledBytes       int64 `json:"spilled_bytes"`
	DiskRecoveries     int64 `json:"disk_recoveries"`
	CorruptionFailures int64 `json:"corruption_failures"`
}

type spilledPromptMeta struct {
	ID          string             `json:"id"`
	TenantRef   string             `json:"tenant_ref,omitempty"`
	IdentityKey string             `json:"identity_key,omitempty"`
	Role        PromptRole         `json:"role"`
	Tokens      []int              `json:"tokens"`
	TokenHash   string             `json:"token_hash"`
	Digest      string             `json:"digest"`
	ByteSize    int64              `json:"byte_size"`
	Checksum    KVTransferChecksum `json:"checksum"`
	CreatedAt   time.Time          `json:"created_at"`
	LastAccess  time.Time          `json:"last_access"`
}

type persistedPromptBlob struct {
	ID          string             `json:"id"`
	TenantRef   string             `json:"tenant_ref,omitempty"`
	IdentityKey string             `json:"identity_key,omitempty"`
	Role        PromptRole         `json:"role"`
	Tokens      []int              `json:"tokens"`
	HasBuffer   bool               `json:"has_buffer,omitempty"`
	SequenceLen int                `json:"sequence_len"`
	Capacity    int                `json:"capacity"`
	BytesPerTok int                `json:"bytes_per_tok"`
	TrimCount   int                `json:"trim_count,omitempty"`
	KVData      []byte             `json:"kv_data,omitempty"`
	Checksum    KVTransferChecksum `json:"checksum"`
}

type tieredCacheManifest struct {
	Version          int                 `json:"version"`
	Spilled          []spilledPromptMeta `json:"spilled"`
	PageIndices      []uint64            `json:"page_indices"`
	TransferChecksum KVTransferChecksum  `json:"transfer_checksum"`
}

// TieredCacheStats reports operational metrics for TieredPromptCache.
type TieredCacheStats struct {
	TotalEntries     int   `json:"total_entries"`
	TotalTokens      int   `json:"total_tokens"`
	TotalBytes       int64 `json:"total_bytes"`
	SystemEntries    int   `json:"system_entries"`
	UserEntries      int   `json:"user_entries"`
	AssistantEntries int   `json:"assistant_entries"`
	SystemTokens     int   `json:"system_tokens"`
	UserTokens       int   `json:"user_tokens"`
	AssistantTokens  int   `json:"assistant_tokens"`
	Hits             int64 `json:"hits"`
	Misses           int64 `json:"misses"`
	TrimHits         int64 `json:"trim_hits"`
	Evictions        int64 `json:"evictions"`
}

// TieredPromptCache implements role-tiered prompt cache eviction with trimmable prefix reuse.
// Eviction hierarchy: assistant (evict first) -> user (evict next) -> system (retain longest).
type TieredPromptCache struct {
	mu              sync.RWMutex
	trie            *PromptTrie
	config          TieredCacheConfig
	entries         map[string]*PromptEntry
	assistantLRU    []string // IDs of assistant entries, oldest first
	userLRU         []string // IDs of user entries, oldest first
	systemLRU       []string // IDs of system entries, oldest first
	totalTokens     int
	totalBytes      int64
	hits            int64
	misses          int64
	evictions       int64
	trimHits        int64
	nextID          uint64
	diskStore       *blobfs.Store
	tier            ResolvedHiCacheTier
	hasTier         bool
	enableChecksum  bool
	spilled         map[string]*spilledPromptMeta
	spilledByTokens map[string]string // spillLookupKey(tenantRef, tokenHash) -> entry ID
	spillStats      TieredCacheSpillStats
	tenantTries     map[string]*PromptTrie
	tenantBytes     map[string]int64
	tenantQuotas    map[string]int64
	receipts        *KVReceiptLedger
}

// NewTieredPromptCache constructs a new TieredPromptCache with the specified configuration.
func NewTieredPromptCache(cfg TieredCacheConfig) *TieredPromptCache {
	if cfg.BytesPerTok <= 0 {
		cfg.BytesPerTok = 2
	}
	tier, err := ResolveHiCacheTier(cfg.HiCache)
	hasTier := err == nil
	return &TieredPromptCache{
		trie:            NewPromptTrie(),
		config:          cfg,
		entries:         make(map[string]*PromptEntry),
		assistantLRU:    make([]string, 0),
		userLRU:         make([]string, 0),
		systemLRU:       make([]string, 0),
		diskStore:       cfg.DiskStore,
		tier:            tier,
		hasTier:         hasTier,
		enableChecksum:  cfg.EnableTransferChecksum,
		spilled:         make(map[string]*spilledPromptMeta),
		spilledByTokens: make(map[string]string),
		tenantTries:     make(map[string]*PromptTrie),
		tenantBytes:     make(map[string]int64),
		tenantQuotas:    make(map[string]int64),
		receipts:        NewKVReceiptLedger(cfg.MaxReceipts),
	}
}

// NewTieredPromptCacheWithOptions validates HiCache options and constructs a TieredPromptCache
// with optional blobfs NVMe spillover and KVTransferChecksum verification.
func NewTieredPromptCacheWithOptions(cfg TieredCacheConfig) (*TieredPromptCache, error) {
	if _, err := ResolveHiCacheTier(cfg.HiCache); err != nil {
		return nil, err
	}
	return NewTieredPromptCache(cfg), nil
}

// ConfigureDiskSpillover attaches a single-node NVMe blobfs store and HiCache write policy.
func (c *TieredPromptCache) ConfigureDiskSpillover(store *blobfs.Store, opts HiCacheTierOptions, enableChecksum bool) error {
	if c == nil {
		return nil
	}
	tier, err := ResolveHiCacheTier(opts)
	if err != nil {
		return err
	}
	c.mu.Lock()
	c.diskStore = store
	c.tier = tier
	c.hasTier = true
	c.enableChecksum = enableChecksum
	c.config.DiskStore = store
	c.config.HiCache = opts
	c.config.EnableTransferChecksum = enableChecksum
	if c.spilled == nil {
		c.spilled = make(map[string]*spilledPromptMeta)
	}
	if c.spilledByTokens == nil {
		c.spilledByTokens = make(map[string]string)
	}
	c.mu.Unlock()
	return nil
}

// SpillStats returns the NVMe spillover and checksum verification counters for this cache.
func (c *TieredPromptCache) SpillStats() TieredCacheSpillStats {
	if c == nil {
		return TieredCacheSpillStats{}
	}
	c.mu.RLock()
	st := c.spillStats
	st.SpilledEntries = len(c.spilled)
	c.mu.RUnlock()
	return st
}

// NewTieredPromptCacheWithMaxTokens constructs a cache constrained by a maximum token limit.
func NewTieredPromptCacheWithMaxTokens(maxTokens int) *TieredPromptCache {
	return NewTieredPromptCache(TieredCacheConfig{
		MaxTokens:   maxTokens,
		BytesPerTok: 2,
	})
}

// DefaultTieredPromptCache constructs a default-configured TieredPromptCache.
func DefaultTieredPromptCache() *TieredPromptCache {
	return NewTieredPromptCache(TieredCacheConfig{
		MaxTokens:   32768,
		BytesPerTok: 2,
	})
}

// TrimCache adjusts logical sequence bounds of a token slice without allocating new memory.
func TrimCache(tokens []int, targetLen int) ([]int, error) {
	if targetLen < 0 || targetLen > len(tokens) {
		return nil, ErrTokenOutOfBounds
	}
	return tokens[:targetLen], nil
}

// removeFromList removes an ID from an LRU slice.
func removeFromList(list []string, target string) []string {
	for i, id := range list {
		if id == target {
			return append(list[:i], list[i+1:]...)
		}
	}
	return list
}

// touchEntryLocked marks an entry as recently accessed and updates its tier LRU position.
func (c *TieredPromptCache) touchEntryLocked(entry *PromptEntry) {
	entry.LastAccess = time.Now()
	entry.AccessCount++

	switch entry.Role {
	case RoleAssistant:
		c.assistantLRU = append(removeFromList(c.assistantLRU, entry.ID), entry.ID)
	case RoleUser:
		c.userLRU = append(removeFromList(c.userLRU, entry.ID), entry.ID)
	case RoleSystem:
		c.systemLRU = append(removeFromList(c.systemLRU, entry.ID), entry.ID)
	}
}

// shouldEvict checks whether adding additional tokens/bytes triggers capacity limits.
func (c *TieredPromptCache) shouldEvict(additionalTokens int, additionalBytes int64) bool {
	if c.config.MaxTokens > 0 && c.totalTokens+additionalTokens > c.config.MaxTokens {
		return true
	}
	if c.config.MaxEntries > 0 && len(c.entries)+1 > c.config.MaxEntries {
		return true
	}
	if c.config.MaxBytes > 0 && c.totalBytes+additionalBytes > c.config.MaxBytes {
		return true
	}
	return false
}

// evictOne removes a single entry according to the tiered eviction hierarchy:
// assistant (evict first) -> user (evict next) -> system (retain longest).
// Within each tier, the least-recently-used (LRU) entry is evicted.
func (c *TieredPromptCache) evictOne() bool {
	var targetID string

	if id := c.ladderVictimLocked(); id != "" {
		targetID = id
	} else if len(c.assistantLRU) > 0 {
		targetID = c.assistantLRU[0]
	} else if len(c.userLRU) > 0 {
		targetID = c.userLRU[0]
	} else if len(c.systemLRU) > 0 {
		targetID = c.systemLRU[0]
	} else {
		return false
	}

	entry, found := c.entries[targetID]
	if !found {
		// Clean stale ID
		c.assistantLRU = removeFromList(c.assistantLRU, targetID)
		c.userLRU = removeFromList(c.userLRU, targetID)
		c.systemLRU = removeFromList(c.systemLRU, targetID)
		return false
	}

	if c.diskStore != nil {
		_ = c.spillEntryLocked(entry)
	}
	c.deleteEntryLocked(entry)
	c.evictions++
	return true
}

func (c *TieredPromptCache) purgeSpillByIDLocked(id string) {
	if id == "" {
		return
	}
	if meta, ok := c.spilled[id]; ok {
		if meta != nil {
			sKey := spillLookupKey(meta.TenantRef, meta.TokenHash)
			if owner, exists := c.spilledByTokens[sKey]; exists && owner == id {
				delete(c.spilledByTokens, sKey)
			}
		}
		delete(c.spilled, id)
	}
}

func (c *TieredPromptCache) purgeSpillLocked(entry *PromptEntry) {
	if entry == nil {
		return
	}
	c.purgeSpillByIDLocked(entry.ID)
	sKey := spillLookupKey(entry.TenantRef, tokensHashKey(entry.Tokens))
	if owner, exists := c.spilledByTokens[sKey]; exists && owner == entry.ID {
		delete(c.spilledByTokens, sKey)
	}
}

func (c *TieredPromptCache) deleteAndPurgeEntryLocked(entry *PromptEntry) {
	if entry == nil {
		return
	}
	c.deleteEntryLocked(entry)
	c.purgeSpillLocked(entry)
}

// deleteEntryLocked removes an entry from maps, LRU queues, and prefix trie.
func (c *TieredPromptCache) deleteEntryLocked(entry *PromptEntry) {
	if entry == nil {
		return
	}
	if tr := c.trieForTenantLocked(entry.TenantRef); tr != nil && tr.ExactMatch(entry.Tokens) == entry {
		c.deleteFromTrieLocked(entry)
	}
	delete(c.entries, entry.ID)
	c.totalTokens -= len(entry.Tokens)
	byteSize := entry.ByteSize()
	c.totalBytes -= byteSize
	c.addTenantBytesLocked(entry.TenantRef, -byteSize)

	switch entry.Role {
	case RoleAssistant:
		c.assistantLRU = removeFromList(c.assistantLRU, entry.ID)
	case RoleUser:
		c.userLRU = removeFromList(c.userLRU, entry.ID)
	case RoleSystem:
		c.systemLRU = removeFromList(c.systemLRU, entry.ID)
	}
}

// evictUnderPressure evicts entries until capacity constraints are met.
func (c *TieredPromptCache) evictUnderPressure(additionalTokens int, additionalBytes int64) int {
	evictedCount := 0
	for c.shouldEvict(additionalTokens, additionalBytes) && len(c.entries) > 0 {
		if c.evictOne() {
			evictedCount++
		} else {
			break
		}
	}
	return evictedCount
}

// EvictUnderPressure explicitly forces eviction until requiredTokens can be accommodated.
func (c *TieredPromptCache) EvictUnderPressure(requiredTokens int) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.evictUnderPressure(requiredTokens, int64(requiredTokens*c.config.BytesPerTok))
}

// Put inserts a prompt sequence into the cache with an auto-generated ID.
func (c *TieredPromptCache) Put(role PromptRole, tokens []int, buffer *CacheBuffer) (*PromptEntry, error) {
	return c.PutWithID("", role, tokens, buffer)
}

// PutWithID inserts a prompt sequence into the cache with a specified ID.
func (c *TieredPromptCache) PutWithID(id string, role PromptRole, tokens []int, buffer *CacheBuffer) (*PromptEntry, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if len(tokens) == 0 {
		return nil, errors.New("ctxmmu: cannot cache empty prompt tokens")
	}
	if os.Getenv("FAK_KV_SURROGATE_IMAGE") == "1" && c.config.ImagePadID > 0 && len(c.config.ImagePayloads) > 0 {
		tokens = SurrogateImageTokenIds(tokens, c.config.ImagePadID, c.config.ImagePayloads)
	}
	if !role.IsValid() {
		role = RoleAssistant
	}

	tokenCount := len(tokens)
	// Refuse individually impossible entries before eviction can disturb residents.
	if c.config.MaxTokens > 0 && tokenCount > c.config.MaxTokens {
		return nil, ErrCacheCapacityExceeded
	}
	sequenceLen, bytesPerTok := int64(tokenCount), int64(c.config.BytesPerTok)
	if buffer != nil {
		buffer.mu.RLock()
		sequenceLen, bytesPerTok = int64(buffer.SequenceLen), int64(buffer.BytesPerTok)
		buffer.mu.RUnlock()
	}
	if sequenceLen > 0 && bytesPerTok > math.MaxInt64/sequenceLen {
		return nil, ErrCacheCapacityExceeded
	}
	byteSize := sequenceLen * bytesPerTok
	if c.config.MaxBytes > 0 && byteSize > c.config.MaxBytes {
		return nil, ErrCacheCapacityExceeded
	}

	if id != "" {
		if existing, found := c.entries[id]; found && existing.TenantRef != "" {
			return nil, ErrCrossTenantReuseRefused
		}
		if meta, isSpilled := c.spilled[id]; isSpilled && meta != nil && meta.TenantRef != "" {
			return nil, ErrCrossTenantReuseRefused
		}
	}

	if id == "" {
		c.nextID++
		id = fmt.Sprintf("prompt-%d", c.nextID)
	}

	if c.shortPromptRejectedLocked(tokenCount, byteSize) {
		return nil, ErrShortPromptRejected
	}

	// If entry with same ID or token sequence already exists, replace it
	if existing, found := c.entries[id]; found {
		c.deleteAndPurgeEntryLocked(existing)
	} else {
		c.purgeSpillByIDLocked(id)
	}
	if existing := c.trie.ExactMatch(tokens); existing != nil {
		c.deleteAndPurgeEntryLocked(existing)
	}

	// Evict entries under pressure prior to insertion
	c.evictUnderPressure(tokenCount, byteSize)

	tokensCopy := make([]int, len(tokens))
	copy(tokensCopy, tokens)

	entry := &PromptEntry{
		ID:          id,
		Role:        role,
		Tokens:      tokensCopy,
		Buffer:      buffer,
		CreatedAt:   time.Now(),
		LastAccess:  time.Now(),
		AccessCount: 1,
		bytesPerTok: c.config.BytesPerTok,
	}

	entry.anchors = c.ladderAnchorsLocked(entry.Tokens)
	c.entries[id] = entry
	c.trie.Insert(entry.Tokens, entry)
	c.totalTokens += tokenCount
	c.totalBytes += byteSize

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
			c.deleteAndPurgeEntryLocked(entry)
			return nil, err
		}
	}

	return entry, nil
}

// Get performs an exact match lookup for the given token sequence, faulting spilled
// entries back from blobfs NVMe (and verifying SHA-256 + KVTransferChecksum) on demand.
func (c *TieredPromptCache) Get(tokens []int) (*PromptEntry, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if os.Getenv("FAK_KV_SURROGATE_IMAGE") == "1" && c.config.ImagePadID > 0 && len(c.config.ImagePayloads) > 0 {
		tokens = SurrogateImageTokenIds(tokens, c.config.ImagePadID, c.config.ImagePayloads)
	}
	entry := c.trie.ExactMatch(tokens)
	if entry != nil {
		c.touchEntryLocked(entry)
		c.hits++
		return entry, true
	}
	if c.diskStore != nil && len(c.spilledByTokens) > 0 {
		if id, ok := c.spilledByTokens[tokensHashKey(tokens)]; ok {
			if recovered, err := c.recoverEntryLocked(id); err == nil && recovered != nil {
				c.touchEntryLocked(recovered)
				c.hits++
				return recovered, true
			}
		}
	}
	c.misses++
	return nil, false
}

// GetByID looks up a cached entry by its identifier and updates its access recency,
// faulting spilled entries back from blobfs NVMe on demand.
func (c *TieredPromptCache) GetByID(id string) (*PromptEntry, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	entry, found := c.entries[id]
	if found {
		if entry.TenantRef != "" {
			c.misses++
			return nil, false
		}
		c.touchEntryLocked(entry)
		c.hits++
		return entry, true
	}
	if c.diskStore != nil {
		if meta, isSpilled := c.spilled[id]; isSpilled {
			if meta.TenantRef != "" {
				c.misses++
				return nil, false
			}
			if recovered, err := c.recoverEntryLocked(id); err == nil && recovered != nil {
				c.touchEntryLocked(recovered)
				c.hits++
				return recovered, true
			}
		}
	}
	c.misses++
	return nil, false
}

// PeekByID looks up a cached entry by ID without modifying its LRU access recency or count.
func (c *TieredPromptCache) PeekByID(id string) (*PromptEntry, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	entry, found := c.entries[id]
	if !found || entry.TenantRef != "" {
		return nil, false
	}
	return entry, true
}

// ContainsID reports whether an entry with the given ID exists in the cache without updating recency.
func (c *TieredPromptCache) ContainsID(id string) bool {
	c.mu.RLock()
	defer c.mu.RUnlock()

	entry, found := c.entries[id]
	return found && entry.TenantRef == ""
}

// GetLongestPrefix searches for the longest cached prefix matching the given tokens.
func (c *TieredPromptCache) GetLongestPrefix(tokens []int) (*PromptEntry, int, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	entry, matchLen := c.trie.LongestPrefix(tokens)
	if entry != nil && matchLen > 0 {
		c.touchEntryLocked(entry)
		c.hits++
		return entry, matchLen, true
	}
	c.misses++
	return nil, 0, false
}

// LookupTrimmable searches for an exact match, longest prefix match, or trimmable prefix match.
// If a trimmable match is found (trimLen > 0), the caller can reuse the first matchedLen tokens.
func (c *TieredPromptCache) LookupTrimmable(tokens []int) (entry *PromptEntry, matchedLen int, trimLen int, ok bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	entry, matchedLen, trimLen, ok = c.trie.FindTrimmablePrefix(tokens)
	if ok && entry != nil {
		c.touchEntryLocked(entry)
		if trimLen > 0 {
			c.trimHits++
		} else {
			c.hits++
		}
		return entry, matchedLen, trimLen, true
	}
	c.misses++
	return nil, 0, 0, false
}

// TrimCache trims an existing cached sequence matching tokens down to targetLen in-place,
// updating its logical sequence bounds and trie index without allocating new memory.
func (c *TieredPromptCache) TrimCache(tokens []int, targetLen int) (*PromptEntry, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if targetLen < 0 {
		return nil, ErrTokenOutOfBounds
	}

	// Find the entry. Try exact match first.
	entry := c.trie.ExactMatch(tokens)
	if entry == nil {
		// Fall back to longest trimmable prefix match
		var ok bool
		entry, _, _, ok = c.trie.FindTrimmablePrefix(tokens)
		if !ok || entry == nil {
			return nil, ErrPromptNotFound
		}
	}

	if targetLen > len(entry.Tokens) {
		return nil, ErrTokenOutOfBounds
	}

	return c.trimEntryLocked(entry, targetLen)
}

// TrimEntry trims a specific prompt entry to targetLen in-place.
func (c *TieredPromptCache) TrimEntry(entry *PromptEntry, targetLen int) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if entry == nil {
		return ErrPromptNotFound
	}
	if targetLen < 0 || targetLen > len(entry.Tokens) {
		return ErrTokenOutOfBounds
	}

	_, err := c.trimEntryLocked(entry, targetLen)
	return err
}

func (c *TieredPromptCache) trimEntryLocked(entry *PromptEntry, targetLen int) (*PromptEntry, error) {
	if targetLen == len(entry.Tokens) {
		return entry, nil
	}

	oldTokens := entry.Tokens
	oldTokHash := tokensHashKey(oldTokens)
	deltaTokens := len(oldTokens) - targetLen
	oldBytes := entry.ByteSize()

	// Re-index in trie
	tr := c.ensureTrieForTenantLocked(entry.TenantRef)
	wasInTrie := tr.ExactMatch(oldTokens) == entry
	if wasInTrie {
		tr.Delete(oldTokens)
	}
	if err := entry.Trim(targetLen); err != nil {
		if wasInTrie {
			tr.Insert(oldTokens, entry)
		}
		return nil, err
	}
	if existing := tr.ExactMatch(entry.Tokens); existing != nil && existing != entry {
		c.deleteAndPurgeEntryLocked(existing)
	}
	tr.Insert(entry.Tokens, entry)

	// Update accounting
	c.totalTokens -= deltaTokens
	newBytes := entry.ByteSize()
	deltaBytes := oldBytes - newBytes
	c.totalBytes -= deltaBytes
	c.addTenantBytesLocked(entry.TenantRef, -deltaBytes)

	oldSpillKey := spillLookupKey(entry.TenantRef, oldTokHash)
	if owner, ok := c.spilledByTokens[oldSpillKey]; ok && owner == entry.ID {
		delete(c.spilledByTokens, oldSpillKey)
	}
	_, wasSpilled := c.spilled[entry.ID]
	delete(c.spilled, entry.ID)
	if c.diskStore != nil && (c.shouldWriteThroughRoleLocked(entry.Role) || wasSpilled) && len(entry.Tokens) > 0 {
		_ = c.spillEntryLocked(entry)
	}

	c.touchEntryLocked(entry)
	return entry, nil
}

// Delete removes an entry matching the token sequence from the cache.
func (c *TieredPromptCache) Delete(tokens []int) bool {
	c.mu.Lock()
	defer c.mu.Unlock()

	entry := c.trie.ExactMatch(tokens)
	if entry != nil {
		c.deleteAndPurgeEntryLocked(entry)
		return true
	}
	if c.diskStore != nil && len(c.spilledByTokens) > 0 {
		sKey := tokensHashKey(tokens)
		if id, ok := c.spilledByTokens[sKey]; ok {
			if meta := c.spilled[id]; meta == nil || meta.TenantRef == "" {
				c.purgeSpillByIDLocked(id)
				delete(c.spilledByTokens, sKey)
				return true
			}
		}
	}
	return false
}

// DeleteByID removes an entry by ID from the cache.
func (c *TieredPromptCache) DeleteByID(id string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()

	entry, found := c.entries[id]
	if found {
		if entry.TenantRef != "" {
			return false
		}
		c.deleteAndPurgeEntryLocked(entry)
		return true
	}
	if c.diskStore != nil {
		if meta, isSpilled := c.spilled[id]; isSpilled {
			if meta != nil && meta.TenantRef != "" {
				return false
			}
			c.purgeSpillByIDLocked(id)
			return true
		}
	}
	return false
}

// ContainsRole reports whether the cache currently holds any entries with the given role.
func (c *TieredPromptCache) ContainsRole(role PromptRole) bool {
	c.mu.RLock()
	defer c.mu.RUnlock()

	switch role {
	case RoleAssistant:
		return len(c.assistantLRU) > 0
	case RoleUser:
		return len(c.userLRU) > 0
	case RoleSystem:
		return len(c.systemLRU) > 0
	default:
		return false
	}
}

// CountByRole returns the number of cached entries for the given role.
func (c *TieredPromptCache) CountByRole(role PromptRole) int {
	c.mu.RLock()
	defer c.mu.RUnlock()

	switch role {
	case RoleAssistant:
		return len(c.assistantLRU)
	case RoleUser:
		return len(c.userLRU)
	case RoleSystem:
		return len(c.systemLRU)
	default:
		return 0
	}
}

// TokensByRole returns the total number of cached tokens for the given role.
func (c *TieredPromptCache) TokensByRole(role PromptRole) int {
	c.mu.RLock()
	defer c.mu.RUnlock()

	total := 0
	for _, entry := range c.entries {
		if entry.Role == role {
			total += len(entry.Tokens)
		}
	}
	return total
}

// Len returns the current number of cached prompt entries.
func (c *TieredPromptCache) Len() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return len(c.entries)
}

// TotalTokens returns the total number of tokens currently cached.
func (c *TieredPromptCache) TotalTokens() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.totalTokens
}

// TotalBytes returns the total memory bytes used by cached entries.
func (c *TieredPromptCache) TotalBytes() int64 {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.totalBytes
}

// Stats returns a snapshot of cache performance metrics and current occupancy.
func (c *TieredPromptCache) Stats() TieredCacheStats {
	c.mu.RLock()
	defer c.mu.RUnlock()

	stats := TieredCacheStats{
		TotalEntries: len(c.entries),
		TotalTokens:  c.totalTokens,
		TotalBytes:   c.totalBytes,
		Hits:         c.hits,
		Misses:       c.misses,
		TrimHits:     c.trimHits,
		Evictions:    c.evictions,
	}

	for _, entry := range c.entries {
		switch entry.Role {
		case RoleSystem:
			stats.SystemEntries++
			stats.SystemTokens += len(entry.Tokens)
		case RoleUser:
			stats.UserEntries++
			stats.UserTokens += len(entry.Tokens)
		case RoleAssistant:
			stats.AssistantEntries++
			stats.AssistantTokens += len(entry.Tokens)
		}
	}

	return stats
}

// Clear purges all entries, resets the trie, and zeros all token and byte totals.
func (c *TieredPromptCache) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.trie = NewPromptTrie()
	c.tenantTries = make(map[string]*PromptTrie)
	c.tenantBytes = make(map[string]int64)
	c.entries = make(map[string]*PromptEntry)
	c.assistantLRU = make([]string, 0)
	c.userLRU = make([]string, 0)
	c.systemLRU = make([]string, 0)
	c.spilled = make(map[string]*spilledPromptMeta)
	c.spilledByTokens = make(map[string]string)
	c.totalTokens = 0
	c.totalBytes = 0
}

// SurrogateImageTokenIds returns a copy of tokens for use as a CACHE KEY ONLY, in which
// each contiguous run of padID tokens (one image) is replaced by high-bit surrogate ids
// derived from the SHA-256 of that image's raw bytes (consumed in order from images).
// Distinct images therefore produce distinct keys and identical bytes the same key,
// instead of every image sharing the pad id. The caller keeps feeding the original
// tokens to the forward pass; the input slice is never modified. Runs beyond
// len(images) are left as-is. Clean-room, inspired by mtplx multimodal surrogate hashing.
func SurrogateImageTokenIds(tokens []int, padID int, images [][]byte) []int {
	out := make([]int, len(tokens))
	copy(out, tokens)
	img := 0
	for i := 0; i < len(out); {
		if out[i] != padID || img >= len(images) {
			i++
			continue
		}
		sum := sha256.Sum256(images[img])
		img++
		for off := 0; i < len(out) && tokens[i] == padID; off++ {
			h := binary.BigEndian.Uint64(sum[:8]) + uint64(off)*0x9e3779b97f4a7c15
			out[i] = int(h&0x3fffffffffffffff | 1<<62)
			i++
		}
	}
	return out
}

func tokensHashKey(tokens []int) string {
	h := sha256.New()
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], uint64(len(tokens)))
	h.Write(buf[:])
	for _, t := range tokens {
		binary.LittleEndian.PutUint64(buf[:], uint64(t))
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func tokensToUint64(tokens []int) []uint64 {
	out := make([]uint64, len(tokens))
	for i, t := range tokens {
		out[i] = uint64(t)
	}
	return out
}

func (c *TieredPromptCache) shouldWriteThroughRoleLocked(role PromptRole) bool {
	if !c.hasTier {
		return c.diskStore != nil
	}
	if c.tier.Mode == HiCacheHostModeBufferOnly {
		return true
	}
	switch c.tier.WritePolicy {
	case HiCacheWriteBack:
		return false
	case HiCacheWriteThroughSelective:
		return role != RoleAssistant
	default:
		return true
	}
}

func (c *TieredPromptCache) spillEntryLocked(entry *PromptEntry) error {
	if c.diskStore == nil || entry == nil {
		return nil
	}
	var chk KVTransferChecksum
	if c.enableChecksum {
		chk = NewKVTransferChecksum(tokensToUint64(entry.Tokens))
	}
	payload := persistedPromptBlob{
		ID:          entry.ID,
		TenantRef:   entry.TenantRef,
		IdentityKey: entry.IdentityKey,
		Role:        entry.Role,
		Tokens:      append([]int(nil), entry.Tokens...),
		Checksum:    chk,
	}
	if entry.Buffer != nil {
		entry.Buffer.mu.RLock()
		payload.HasBuffer = true
		payload.SequenceLen = entry.Buffer.SequenceLen
		payload.Capacity = entry.Buffer.Capacity
		payload.BytesPerTok = entry.Buffer.BytesPerTok
		payload.TrimCount = entry.Buffer.TrimCount
		if len(entry.Buffer.Data) > 0 {
			payload.KVData = make([]byte, len(entry.Buffer.Data))
			copy(payload.KVData, entry.Buffer.Data)
		}
		entry.Buffer.mu.RUnlock()
	}
	digest, err := encodeJSONToBlobfs(context.Background(), c.diskStore, payload, true)
	if err != nil {
		return err
	}
	tokHash := tokensHashKey(entry.Tokens)
	if c.spilled == nil {
		c.spilled = make(map[string]*spilledPromptMeta)
	}
	if c.spilledByTokens == nil {
		c.spilledByTokens = make(map[string]string)
	}
	if prev, exists := c.spilled[entry.ID]; !exists || prev.Digest != digest {
		c.spillStats.SpilledTotal++
		c.spillStats.SpilledBytes += entry.ByteSize()
	}
	c.spilled[entry.ID] = &spilledPromptMeta{
		ID:          entry.ID,
		TenantRef:   entry.TenantRef,
		IdentityKey: entry.IdentityKey,
		Role:        entry.Role,
		Tokens:      append([]int(nil), entry.Tokens...),
		TokenHash:   tokHash,
		Digest:      digest,
		ByteSize:    entry.ByteSize(),
		Checksum:    chk,
		CreatedAt:   entry.CreatedAt,
		LastAccess:  entry.LastAccess,
	}
	c.spilledByTokens[spillLookupKey(entry.TenantRef, tokHash)] = entry.ID
	return nil
}

func (c *TieredPromptCache) recoverEntryLocked(id string) (*PromptEntry, error) {
	meta, ok := c.spilled[id]
	if !ok || meta == nil {
		return nil, ErrPromptNotFound
	}
	if c.diskStore == nil {
		return nil, ErrSpilloverDiskUnavailable
	}
	var payload persistedPromptBlob
	if err := decodeJSONFromBlobfs(context.Background(), c.diskStore, meta.Digest, &payload); err != nil {
		c.spillStats.CorruptionFailures++
		return nil, err
	}
	tokU64 := tokensToUint64(payload.Tokens)
	if err := meta.Checksum.Verify(tokU64); err != nil {
		c.spillStats.CorruptionFailures++
		return nil, err
	}
	if err := payload.Checksum.Verify(tokU64); err != nil {
		c.spillStats.CorruptionFailures++
		return nil, err
	}
	if payload.ID != meta.ID || payload.TenantRef != meta.TenantRef || tokensHashKey(payload.Tokens) != meta.TokenHash {
		c.spillStats.CorruptionFailures++
		return nil, fmt.Errorf("%w: prompt payload identity mismatch for %s", ErrCorruptSpillover, id)
	}

	var buf *CacheBuffer
	if payload.HasBuffer {
		buf = NewCacheBuffer(payload.SequenceLen, payload.Capacity, payload.BytesPerTok)
		buf.TrimCount = payload.TrimCount
		if len(payload.KVData) == len(buf.Data) {
			copy(buf.Data, payload.KVData)
		} else if len(payload.KVData) > 0 {
			buf.Data = append([]byte(nil), payload.KVData...)
		}
	}

	tokenCount := len(payload.Tokens)
	bytesPerTok := int64(c.config.BytesPerTok)
	seqLen := int64(tokenCount)
	if buf != nil {
		seqLen = int64(buf.SequenceLen)
		bytesPerTok = int64(buf.BytesPerTok)
	}
	byteSize := seqLen * bytesPerTok
	if (c.config.MaxTokens > 0 && tokenCount > c.config.MaxTokens) || (c.config.MaxBytes > 0 && byteSize > c.config.MaxBytes) {
		return nil, ErrCacheCapacityExceeded
	}
	if payload.TenantRef != "" {
		if _, err := c.enforceTenantQuotaLocked(payload.TenantRef, payload.IdentityKey, byteSize, 0); err != nil {
			return nil, err
		}
	}
	c.evictUnderPressure(tokenCount, byteSize)

	entry := &PromptEntry{
		ID:          payload.ID,
		TenantRef:   payload.TenantRef,
		IdentityKey: payload.IdentityKey,
		Role:        payload.Role,
		Tokens:      payload.Tokens,
		Buffer:      buf,
		CreatedAt:   meta.CreatedAt,
		LastAccess:  time.Now(),
		AccessCount: 1,
		bytesPerTok: c.config.BytesPerTok,
	}
	if existing, found := c.entries[entry.ID]; found {
		c.deleteAndPurgeEntryLocked(existing)
	}
	tr := c.ensureTrieForTenantLocked(entry.TenantRef)
	if existing := tr.ExactMatch(entry.Tokens); existing != nil {
		c.deleteAndPurgeEntryLocked(existing)
	}
	c.entries[entry.ID] = entry
	tr.Insert(entry.Tokens, entry)
	c.totalTokens += tokenCount
	c.totalBytes += byteSize
	c.addTenantBytesLocked(entry.TenantRef, byteSize)
	switch entry.Role {
	case RoleAssistant:
		c.assistantLRU = append(c.assistantLRU, entry.ID)
	case RoleUser:
		c.userLRU = append(c.userLRU, entry.ID)
	case RoleSystem:
		c.systemLRU = append(c.systemLRU, entry.ID)
	}
	delete(c.spilled, id)
	delete(c.spilledByTokens, spillLookupKey(meta.TenantRef, meta.TokenHash))
	c.spillStats.DiskRecoveries++
	return entry, nil
}

// RestoreByID returns a cached entry from RAM or faults a spilled entry back from blobfs,
// surfacing integrity or checksum errors directly (fail closed on corruption).
func (c *TieredPromptCache) RestoreByID(id string) (*PromptEntry, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if entry, found := c.entries[id]; found {
		if entry.TenantRef != "" {
			return nil, ErrCrossTenantReuseRefused
		}
		c.touchEntryLocked(entry)
		c.hits++
		return entry, nil
	}
	if meta, isSpilled := c.spilled[id]; isSpilled && meta.TenantRef != "" {
		return nil, ErrCrossTenantReuseRefused
	}
	return c.recoverEntryLocked(id)
}

// FlushToNVMe spills all resident cache entries onto the configured blobfs store.
func (c *TieredPromptCache) FlushToNVMe() (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.diskStore == nil {
		return 0, ErrSpilloverDiskUnavailable
	}
	flushed := 0
	for _, entry := range c.entries {
		if err := c.spillEntryLocked(entry); err != nil {
			return flushed, err
		}
		flushed++
	}
	return flushed, nil
}

// SaveManifestToDisk flushes all resident entries and persists an index manifest protected by
// KVTransferChecksum to blobfs, returning the manifest SHA-256 digest.
func (c *TieredPromptCache) SaveManifestToDisk(ctx context.Context) (string, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.diskStore == nil {
		return "", ErrSpilloverDiskUnavailable
	}
	for _, entry := range c.entries {
		if err := c.spillEntryLocked(entry); err != nil {
			return "", err
		}
	}
	spilledList := make([]spilledPromptMeta, 0, len(c.spilled))
	var pageIndices []uint64
	for _, m := range c.spilled {
		if m == nil {
			continue
		}
		cp := *m
		cp.Tokens = append([]int(nil), m.Tokens...)
		spilledList = append(spilledList, cp)
		pageIndices = append(pageIndices, tokensToUint64(cp.Tokens)...)
	}
	manifest := tieredCacheManifest{
		Version:          1,
		Spilled:          spilledList,
		PageIndices:      pageIndices,
		TransferChecksum: NewKVTransferChecksum(pageIndices),
	}
	return encodeJSONToBlobfs(ctx, c.diskStore, manifest, true)
}

// RecoverTieredPromptCacheFromDisk reconstructs a TieredPromptCache after process restart
// using a manifest digest stored in blobfs, verifying KVTransferChecksum and failing closed
// on any corruption. Recovered entries are lazily faulted in on Get / GetByID / RestoreByID.
func RecoverTieredPromptCacheFromDisk(ctx context.Context, store *blobfs.Store, cfg TieredCacheConfig, manifestDigest string) (*TieredPromptCache, error) {
	if store == nil {
		return nil, ErrSpilloverDiskUnavailable
	}
	if ctx == nil {
		ctx = context.Background()
	}
	var manifest tieredCacheManifest
	if err := decodeJSONFromBlobfs(ctx, store, manifestDigest, &manifest); err != nil {
		return nil, err
	}
	if err := manifest.TransferChecksum.Verify(manifest.PageIndices); err != nil {
		return nil, err
	}
	var recomputed []uint64
	for _, m := range manifest.Spilled {
		tokU64 := tokensToUint64(m.Tokens)
		if err := m.Checksum.Verify(tokU64); err != nil {
			return nil, err
		}
		recomputed = append(recomputed, tokU64...)
	}
	if err := manifest.TransferChecksum.Verify(recomputed); err != nil {
		return nil, err
	}

	cfg.DiskStore = store
	cache, err := NewTieredPromptCacheWithOptions(cfg)
	if err != nil {
		return nil, err
	}
	for i := range manifest.Spilled {
		m := manifest.Spilled[i]
		metaCopy := m
		metaCopy.Tokens = append([]int(nil), m.Tokens...)
		cache.spilled[m.ID] = &metaCopy
		cache.spilledByTokens[spillLookupKey(m.TenantRef, m.TokenHash)] = m.ID
	}
	return cache, nil
}
