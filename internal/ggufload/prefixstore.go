package ggufload

import (
	"crypto/rand"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/kvcache"
)

const (
	prefixStoreMinDefault     = 64
	prefixStoreDiskMiBDefault = 16384
)

type KVPageSnapshot struct {
	Tenant    string
	Layout    kvcache.LayoutDesc
	Tokens    []int
	Positions []int
	Layers    []kvcache.SnapshotLayer
}

func (s *KVPageSnapshot) Bytes() int64 {
	if s == nil {
		return 0
	}
	n := int64(8*len(s.Tokens) + 8*len(s.Positions))
	for _, l := range s.Layers {
		n += int64(len(l.KCodes) + len(l.VCodes) + len(l.KScales) + len(l.VScales) + len(l.Extra))
	}
	return n
}

func (s *KVPageSnapshot) ToKVCacheSnapshot() *kvcache.Snapshot {
	if s == nil {
		return nil
	}
	layers := make([]kvcache.SnapshotLayer, len(s.Layers))
	for i, l := range s.Layers {
		layers[i] = kvcache.SnapshotLayer{
			Index:   l.Index,
			KCodes:  append([]byte(nil), l.KCodes...),
			VCodes:  append([]byte(nil), l.VCodes...),
			KScales: append([]byte(nil), l.KScales...),
			VScales: append([]byte(nil), l.VScales...),
			Extra:   append([]byte(nil), l.Extra...),
		}
	}
	return &kvcache.Snapshot{
		Layout:    s.Layout,
		Tokens:    append([]int(nil), s.Tokens...),
		Positions: append([]int(nil), s.Positions...),
		Layers:    layers,
	}
}

func FromKVCacheSnapshot(s *kvcache.Snapshot) *KVPageSnapshot {
	if s == nil {
		return nil
	}
	layers := make([]kvcache.SnapshotLayer, len(s.Layers))
	for i, l := range s.Layers {
		layers[i] = kvcache.SnapshotLayer{
			Index:   l.Index,
			KCodes:  append([]byte(nil), l.KCodes...),
			VCodes:  append([]byte(nil), l.VCodes...),
			KScales: append([]byte(nil), l.KScales...),
			VScales: append([]byte(nil), l.VScales...),
			Extra:   append([]byte(nil), l.Extra...),
		}
	}
	return &KVPageSnapshot{
		Layout:    s.Layout,
		Tokens:    append([]int(nil), s.Tokens...),
		Positions: append([]int(nil), s.Positions...),
		Layers:    layers,
	}
}

type KVPageSnapshotStoreStats struct {
	Lookups, Hits    uint64
	Misses           uint64
	HitTokens        uint64
	Saves, Evictions uint64
	Entries          int
	HeldBytes        int64
	DiskSpills       uint64
	DiskHits         uint64
	DiskEvictions    uint64
	DiskErrors       uint64
	DiskEntries      int
	DiskHeldBytes    int64
}

type KVPageSnapshotStoreConfig struct {
	CapBytes     int64
	MinTokens    int
	Layout       kvcache.LayoutDesc
	DiskDir      string
	DiskCapBytes int64
}

type prefixTrieNode struct {
	parent   *prefixTrieNode
	token    int
	children map[int]*prefixTrieNode
	entry    *KVPageSnapshotEntry
}

type KVPageSnapshotEntry struct {
	Tenant   string
	Layout   kvcache.LayoutDesc
	Tokens   []int
	Snapshot *KVPageSnapshot
	Bytes    int64
	Used     uint64
	lruPrev  *KVPageSnapshotEntry
	lruNext  *KVPageSnapshotEntry
	trieNode *prefixTrieNode
}

type KVPageSnapshotStore struct {
	capBytes    int64
	minTokens   int
	layout      kvcache.LayoutDesc
	held        int64
	tick        uint64
	count       int
	roots       map[string]*prefixTrieNode
	lruHead     *KVPageSnapshotEntry
	lruTail     *KVPageSnapshotEntry
	disk        *KVPageSnapshotDisk
	ownsDiskDir bool
	stats       KVPageSnapshotStoreStats
}

func NewKVPageSnapshotStore(cfg KVPageSnapshotStoreConfig) (*KVPageSnapshotStore, error) {
	if cfg.CapBytes < 0 {
		return nil, fmt.Errorf("prefix store: negative capBytes %d", cfg.CapBytes)
	}
	minTok := cfg.MinTokens
	if minTok <= 0 {
		minTok = prefixStoreMinDefault
	}
	if cfg.Layout.Layers > 0 {
		if err := cfg.Layout.Validate(); err != nil {
			return nil, err
		}
	}
	st := &KVPageSnapshotStore{
		capBytes:  cfg.CapBytes,
		minTokens: minTok,
		layout:    cfg.Layout,
		roots:     make(map[string]*prefixTrieNode),
	}
	if cfg.DiskDir != "" {
		diskCap := cfg.DiskCapBytes
		if diskCap <= 0 {
			diskCap = int64(prefixStoreDiskMiBDefault) << 20
		}
		st.disk = NewKVPageSnapshotDisk(cfg.DiskDir, diskCap)
	}
	return st, nil
}

func NewKVPageSnapshotStoreFromEnv(lookup func(string) (string, bool)) (*KVPageSnapshotStore, error) {
	readFirst := func(keys ...string) (string, string, bool) {
		for _, k := range keys {
			if v, ok := lookup(k); ok && strings.TrimSpace(v) != "" {
				return k, strings.TrimSpace(v), true
			}
		}
		return "", "", false
	}
	kCap, vCap, okCap := readFirst("FAK_PREFIX_CACHE_MIB", "FAK_INKLING2_BATCH_PREFIX_CACHE_MIB")
	if !okCap || vCap == "0" {
		return nil, nil
	}
	mib, err := strconv.Atoi(vCap)
	if err != nil || mib < 0 {
		return nil, fmt.Errorf("%s=%q is not a MiB count", kCap, vCap)
	}
	least := prefixStoreMinDefault
	if kMin, vMin, okMin := readFirst("FAK_PREFIX_MIN", "FAK_INKLING2_BATCH_PREFIX_MIN"); okMin {
		n, err := strconv.Atoi(vMin)
		if err != nil || n < 1 {
			return nil, fmt.Errorf("%s=%q is not a positive token count", kMin, vMin)
		}
		least = n
	}
	_, diskDir, _ := readFirst("FAK_PREFIX_DISK_DIR", "FAK_INKLING2_BATCH_PREFIX_DISK_DIR")
	diskMiB := prefixStoreDiskMiBDefault
	if kDisk, vDisk, okDisk := readFirst("FAK_PREFIX_DISK_MIB", "FAK_INKLING2_BATCH_PREFIX_DISK_MIB"); okDisk {
		n, err := strconv.Atoi(vDisk)
		if err != nil || n < 1 {
			return nil, fmt.Errorf("%s=%q is not a positive MiB count", kDisk, vDisk)
		}
		diskMiB = n
	}
	return NewKVPageSnapshotStore(KVPageSnapshotStoreConfig{
		CapBytes:     int64(mib) << 20,
		MinTokens:    least,
		DiskDir:      diskDir,
		DiskCapBytes: int64(diskMiB) << 20,
	})
}

func (st *KVPageSnapshotStore) EnableDisk(dir string, capBytes int64) {
	if st == nil || dir == "" {
		return
	}
	st.disk = NewKVPageSnapshotDisk(filepath.Join(dir, "kvp-"+rand.Text()), capBytes)
	st.ownsDiskDir = true
}

func (st *KVPageSnapshotStore) Close() {
	if st == nil || st.disk == nil {
		return
	}
	for len(st.disk.entries) > 0 {
		st.disk.removeAt(len(st.disk.entries) - 1)
	}
	if st.ownsDiskDir {
		_ = os.Remove(st.disk.dir)
	}
}

func hasTokenPrefix(prompt, tokens []int) bool {
	n := len(tokens)
	if n > len(prompt) {
		return false
	}
	if n > 0 && prompt[n-1] != tokens[n-1] {
		return false
	}
	for i, t := range tokens {
		if prompt[i] != t {
			return false
		}
	}
	return true
}

func layoutCompatible(a, b kvcache.LayoutDesc) bool {
	if b.Layers == 0 {
		return true
	}
	if a.Arch != "" && b.Arch != "" && a.Arch != b.Arch {
		return false
	}
	if a.Precision != b.Precision || a.Layers != b.Layers || a.KVHeads != b.KVHeads || a.HeadDim != b.HeadDim {
		return false
	}
	modeA, modeB := a.Layout, b.Layout
	if modeA == "" {
		modeA = kvcache.LayoutContiguous
	}
	if modeB == "" {
		modeB = kvcache.LayoutContiguous
	}
	if modeA != modeB {
		return false
	}
	if modeA == kvcache.LayoutPaged && a.PageTokens != b.PageTokens {
		return false
	}
	return true
}

func (st *KVPageSnapshotStore) lruPushFront(e *KVPageSnapshotEntry) {
	e.lruPrev = nil
	e.lruNext = st.lruHead
	if st.lruHead != nil {
		st.lruHead.lruPrev = e
	} else {
		st.lruTail = e
	}
	st.lruHead = e
}

func (st *KVPageSnapshotStore) lruRemove(e *KVPageSnapshotEntry) {
	if e.lruPrev != nil {
		e.lruPrev.lruNext = e.lruNext
	} else if st.lruHead == e {
		st.lruHead = e.lruNext
	}
	if e.lruNext != nil {
		e.lruNext.lruPrev = e.lruPrev
	} else if st.lruTail == e {
		st.lruTail = e.lruPrev
	}
	e.lruPrev = nil
	e.lruNext = nil
}

func (st *KVPageSnapshotStore) touchEntry(e *KVPageSnapshotEntry) {
	st.tick++
	e.Used = st.tick
	if st.lruHead != e {
		st.lruRemove(e)
		st.lruPushFront(e)
	}
}

func (st *KVPageSnapshotStore) putEntry(e *KVPageSnapshotEntry) {
	if st.roots == nil {
		st.roots = make(map[string]*prefixTrieNode)
	}
	root := st.roots[e.Tenant]
	if root == nil {
		root = &prefixTrieNode{}
		st.roots[e.Tenant] = root
	}
	node := root
	for _, tok := range e.Tokens {
		if node.children == nil {
			node.children = make(map[int]*prefixTrieNode, 1)
		}
		child := node.children[tok]
		if child == nil {
			child = &prefixTrieNode{parent: node, token: tok}
			node.children[tok] = child
		}
		node = child
	}
	if old := node.entry; old != nil {
		old.trieNode = nil
		st.lruRemove(old)
		st.held -= old.Bytes
		st.count--
	}
	node.entry = e
	e.trieNode = node
	st.lruPushFront(e)
	st.held += e.Bytes
	st.count++
}

func (st *KVPageSnapshotStore) removeEntry(e *KVPageSnapshotEntry) {
	st.lruRemove(e)
	st.held -= e.Bytes
	st.count--
	node := e.trieNode
	e.trieNode = nil
	if node == nil {
		return
	}
	node.entry = nil
	for node.parent != nil && node.entry == nil && len(node.children) == 0 {
		parent := node.parent
		delete(parent.children, node.token)
		node.parent = nil
		node = parent
	}
	if node.parent == nil && node.entry == nil && len(node.children) == 0 {
		delete(st.roots, e.Tenant)
	}
}

func (st *KVPageSnapshotStore) Lookup(prompt []int) *KVPageSnapshotEntry {
	return st.LookupForTenant("", prompt)
}

func (st *KVPageSnapshotStore) LookupForTenant(tenant string, prompt []int) *KVPageSnapshotEntry {
	st.stats.Lookups++
	var best *KVPageSnapshotEntry
	if root := st.roots[tenant]; root != nil && len(prompt) > 1 {
		node := root
		limit := len(prompt) - 1
		for i := 0; i < limit; i++ {
			child := node.children[prompt[i]]
			if child == nil {
				break
			}
			node = child
			if node.entry != nil && layoutCompatible(node.entry.Layout, st.layout) {
				best = node.entry
			}
		}
	}
	if st.disk != nil {
		minLen := 0
		if best != nil {
			minLen = len(best.Tokens)
		}
		if reloaded := st.lookupDiskLongerThan(tenant, prompt, minLen); reloaded != nil {
			return reloaded
		}
	}
	if best != nil {
		st.touchEntry(best)
		st.stats.Hits++
		st.stats.HitTokens += uint64(len(best.Tokens))
	} else {
		st.stats.Misses++
	}
	return best
}

func (st *KVPageSnapshotStore) Branch(prompt []int, from int, peers [][]int, self int) int {
	return st.BranchForTenant("", prompt, from, peers, self)
}

func (st *KVPageSnapshotStore) BranchForTenant(tenant string, prompt []int, from int, peers [][]int, self int) int {
	k := max(0, from)
	common := func(other []int) {
		n := min(len(other), len(prompt)-1)
		if n <= k || other[k] != prompt[k] {
			return
		}
		j := 0
		for j < n && other[j] == prompt[j] {
			j++
		}
		k = max(k, j)
	}
	if root := st.roots[tenant]; root != nil && len(prompt) > 1 {
		node := root
		limit := len(prompt) - 1
		depth := 0
		for depth < limit {
			child := node.children[prompt[depth]]
			if child == nil {
				break
			}
			node = child
			depth++
		}
		if depth > k {
			k = depth
		}
	}
	if st.disk != nil {
		st.disk.mu.Lock()
		for _, e := range st.disk.entries {
			if e.tenant == tenant && layoutCompatible(e.layout, st.layout) {
				common(e.tokens)
			}
		}
		st.disk.mu.Unlock()
	}
	for i, p := range peers {
		if i != self {
			common(p)
		}
	}
	if k < st.minTokens || k <= from {
		return 0
	}
	if root := st.roots[tenant]; root != nil {
		node := root
		ok := true
		for i := 0; i < k; i++ {
			child := node.children[prompt[i]]
			if child == nil {
				ok = false
				break
			}
			node = child
		}
		if ok && node.entry != nil && layoutCompatible(node.entry.Layout, st.layout) {
			return 0
		}
	}
	if st.disk != nil {
		st.disk.mu.Lock()
		for _, e := range st.disk.entries {
			if e.tenant == tenant && layoutCompatible(e.layout, st.layout) && len(e.tokens) == k && hasTokenPrefix(prompt, e.tokens) {
				st.disk.mu.Unlock()
				return 0
			}
		}
		st.disk.mu.Unlock()
	}
	return k
}

func (st *KVPageSnapshotStore) Put(snap *KVPageSnapshot) {
	if st == nil || snap == nil || len(snap.Tokens) < st.minTokens {
		return
	}
	if !layoutCompatible(snap.Layout, st.layout) {
		return
	}
	if err := snap.Layout.Validate(); err != nil {
		return
	}
	if len(snap.Layers) != snap.Layout.Layers {
		return
	}
	nbytes := snap.Bytes()
	if nbytes > st.capBytes {
		return
	}
	if st.disk != nil {
		st.disk.RemoveExactForTenant(snap.Tenant, snap.Tokens)
	}
	st.tick++
	st.putEntry(&KVPageSnapshotEntry{
		Tenant:   snap.Tenant,
		Layout:   snap.Layout,
		Tokens:   append([]int(nil), snap.Tokens...),
		Snapshot: snap,
		Bytes:    nbytes,
		Used:     st.tick,
	})
	st.stats.Saves++
	st.evictRAMToCap()
}

func (st *KVPageSnapshotStore) evictRAMToCap() {
	for st.held > st.capBytes && st.lruTail != nil {
		victim := st.lruTail
		st.removeEntry(victim)
		st.stats.Evictions++
		if st.disk != nil {
			st.spillToDisk(victim)
		}
	}
}

func (st *KVPageSnapshotStore) Stats() KVPageSnapshotStoreStats {
	s := st.stats
	s.Entries, s.HeldBytes = st.count, st.held
	if st.disk != nil {
		st.disk.mu.Lock()
		s.DiskEntries, s.DiskHeldBytes = len(st.disk.entries), st.disk.heldBytes
		st.disk.mu.Unlock()
	}
	return s
}

func CopyPrefixSpans(copier compute.KVSpanCopier, src, dst []compute.TensorRef, n []int) error {
	if copier == nil {
		return fmt.Errorf("prefix store: nil KVSpanCopier")
	}
	return copier.CopySpans(src, dst, n)
}
