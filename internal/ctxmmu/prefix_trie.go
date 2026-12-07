package ctxmmu

import (
	"sync"
)

// PromptEpochKey scopes cached prompt entries to a specific model revision,
// LoRA adapter identity, and adapter epoch so hot-swaps invalidate stale KV fail-closed.
type PromptEpochKey struct {
	ModelRev     string `json:"model_rev,omitempty"`
	AdapterID    string `json:"adapter_id,omitempty"`
	AdapterEpoch uint64 `json:"adapter_epoch,omitempty"`
}

// TrieNode represents a single token state in the prefix trie.
type TrieNode struct {
	Token    int
	Entry    *PromptEntry
	Children map[int]*TrieNode
	Parent   *TrieNode
	Depth    int
}

type PromptTrie struct {
	mu     sync.RWMutex
	root   *TrieNode
	epochs map[PromptEpochKey]*TrieNode
	size   int
}

func newTrieRoot() *TrieNode {
	return &TrieNode{
		Children: make(map[int]*TrieNode),
		Depth:    0,
	}
}

// NewPromptTrie constructs an empty prefix trie.
func NewPromptTrie() *PromptTrie {
	return &PromptTrie{
		root:   newTrieRoot(),
		epochs: make(map[PromptEpochKey]*TrieNode),
	}
}

// CollectDescendantEntries returns all prompt entries stored in the subtree rooted at n.
func (n *TrieNode) CollectDescendantEntries() []*PromptEntry {
	if n == nil {
		return nil
	}
	var entries []*PromptEntry
	var walk func(curr *TrieNode)
	walk = func(curr *TrieNode) {
		if curr == nil {
			return
		}
		if curr.Entry != nil {
			entries = append(entries, curr.Entry)
		}
		for _, child := range curr.Children {
			walk(child)
		}
	}
	walk(n)
	return entries
}

func (n *TrieNode) FindBestDescendantEntry() *PromptEntry {
	entries := n.CollectDescendantEntries()
	if len(entries) == 0 {
		return nil
	}
	best := entries[0]
	for _, e := range entries[1:] {
		if e.Role.RetentionPriority() > best.Role.RetentionPriority() {
			best = e
		} else if e.Role.RetentionPriority() == best.Role.RetentionPriority() {
			if e.LastAccess.After(best.LastAccess) {
				best = e
			}
		}
	}
	return best
}

func (t *PromptTrie) rootForKeyLocked(key PromptEpochKey) *TrieNode {
	if key == (PromptEpochKey{}) {
		return t.root
	}
	if t.epochs == nil {
		return nil
	}
	return t.epochs[key]
}

func (t *PromptTrie) ensureRootForKeyLocked(key PromptEpochKey) *TrieNode {
	if key == (PromptEpochKey{}) {
		return t.root
	}
	if t.epochs == nil {
		t.epochs = make(map[PromptEpochKey]*TrieNode)
	}
	r := t.epochs[key]
	if r == nil {
		r = newTrieRoot()
		t.epochs[key] = r
	}
	return r
}

// Insert inserts a token sequence into the trie and associates it with the entry.
func (t *PromptTrie) Insert(tokens []int, entry *PromptEntry) *TrieNode {
	return t.InsertForEpoch(entry.EpochKey(), tokens, entry)
}

// InsertForEpoch inserts a token sequence scoped to (model_rev, adapter_id, adapter_epoch).
func (t *PromptTrie) InsertForEpoch(key PromptEpochKey, tokens []int, entry *PromptEntry) *TrieNode {
	t.mu.Lock()
	defer t.mu.Unlock()

	curr := t.ensureRootForKeyLocked(key)
	for _, tok := range tokens {
		next, exists := curr.Children[tok]
		if !exists {
			next = &TrieNode{
				Token:    tok,
				Children: make(map[int]*TrieNode),
				Parent:   curr,
				Depth:    curr.Depth + 1,
			}
			curr.Children[tok] = next
		}
		curr = next
	}

	if curr.Entry == nil {
		t.size++
	}
	curr.Entry = entry
	if entry != nil {
		entry.ModelRev = key.ModelRev
		entry.AdapterID = key.AdapterID
		entry.AdapterEpoch = key.AdapterEpoch
		entry.node = curr
	}
	return curr
}

// Delete removes the entry for the given token sequence from the default epoch root.
func (t *PromptTrie) Delete(tokens []int) bool {
	return t.DeleteForEpoch(PromptEpochKey{}, tokens)
}

// DeleteForEpoch removes the entry for the given token sequence from the specified epoch root.
func (t *PromptTrie) DeleteForEpoch(key PromptEpochKey, tokens []int) bool {
	t.mu.Lock()
	defer t.mu.Unlock()

	root := t.rootForKeyLocked(key)
	if root == nil {
		return false
	}
	curr := root
	for _, tok := range tokens {
		next, exists := curr.Children[tok]
		if !exists {
			return false
		}
		curr = next
	}

	if curr.Entry == nil {
		return false
	}

	curr.Entry.node = nil
	curr.Entry = nil
	t.size--

	for curr != root && curr.Entry == nil && len(curr.Children) == 0 {
		parent := curr.Parent
		if parent != nil {
			delete(parent.Children, curr.Token)
		}
		curr = parent
	}
	if key != (PromptEpochKey{}) && root.Entry == nil && len(root.Children) == 0 {
		delete(t.epochs, key)
	}

	return true
}

// ExactMatch returns the entry associated with the exact token sequence in the default epoch root.
func (t *PromptTrie) ExactMatch(tokens []int) *PromptEntry {
	return t.ExactMatchForEpoch(PromptEpochKey{}, tokens)
}

// ExactMatchForEpoch returns the entry associated with the exact token sequence under key.
func (t *PromptTrie) ExactMatchForEpoch(key PromptEpochKey, tokens []int) *PromptEntry {
	t.mu.RLock()
	defer t.mu.RUnlock()

	curr := t.rootForKeyLocked(key)
	if curr == nil {
		return nil
	}
	for _, tok := range tokens {
		next, exists := curr.Children[tok]
		if !exists {
			return nil
		}
		curr = next
	}
	return curr.Entry
}

func (t *PromptTrie) LongestPrefix(tokens []int) (*PromptEntry, int) {
	return t.LongestPrefixForEpoch(PromptEpochKey{}, tokens)
}

// LongestPrefixForEpoch returns the longest cached prefix entry matching tokens under key.
func (t *PromptTrie) LongestPrefixForEpoch(key PromptEpochKey, tokens []int) (*PromptEntry, int) {
	t.mu.RLock()
	defer t.mu.RUnlock()

	curr := t.rootForKeyLocked(key)
	if curr == nil {
		return nil, 0
	}
	var bestEntry *PromptEntry
	bestLen := 0

	for i, tok := range tokens {
		next, exists := curr.Children[tok]
		if !exists {
			break
		}
		curr = next
		if curr.Entry != nil {
			bestEntry = curr.Entry
			bestLen = i + 1
		}
	}
	return bestEntry, bestLen
}

func (t *PromptTrie) FindTrimmablePrefix(tokens []int) (entry *PromptEntry, matchedLen int, trimLen int, ok bool) {
	return t.FindTrimmablePrefixForEpoch(PromptEpochKey{}, tokens)
}

// FindTrimmablePrefixForEpoch finds a trimmable prefix match scoped to key.
func (t *PromptTrie) FindTrimmablePrefixForEpoch(key PromptEpochKey, tokens []int) (entry *PromptEntry, matchedLen int, trimLen int, ok bool) {
	t.mu.RLock()
	defer t.mu.RUnlock()

	if len(tokens) == 0 {
		return nil, 0, 0, false
	}

	curr := t.rootForKeyLocked(key)
	if curr == nil {
		return nil, 0, 0, false
	}
	depthReached := 0

	var ancestorEntry *PromptEntry
	ancestorLen := 0

	for i, tok := range tokens {
		next, exists := curr.Children[tok]
		if !exists {
			break
		}
		curr = next
		depthReached = i + 1
		if curr.Entry != nil {
			ancestorEntry = curr.Entry
			ancestorLen = depthReached
		}
	}

	if depthReached == 0 {
		return nil, 0, 0, false
	}

	if curr.Entry != nil {
		return curr.Entry, depthReached, 0, true
	}

	descendant := curr.FindBestDescendantEntry()
	if descendant != nil && len(descendant.Tokens) > depthReached {
		trim := len(descendant.Tokens) - depthReached
		return descendant, depthReached, trim, true
	}

	if ancestorEntry != nil {
		return ancestorEntry, ancestorLen, 0, true
	}

	return nil, 0, 0, false
}

// InvalidateEpoch drops all entries scoped to key and returns them.
func (t *PromptTrie) InvalidateEpoch(key PromptEpochKey) []*PromptEntry {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.invalidateKeyLocked(key)
}

// InvalidateStaleAdapterEpochs drops all entries for (modelRev, adapterID) whose epoch != activeEpoch.
func (t *PromptTrie) InvalidateStaleAdapterEpochs(modelRev, adapterID string, activeEpoch uint64) []*PromptEntry {
	t.mu.Lock()
	defer t.mu.Unlock()
	var evicted []*PromptEntry
	for k := range t.epochs {
		if k.ModelRev == modelRev && k.AdapterID == adapterID && k.AdapterEpoch != activeEpoch {
			evicted = append(evicted, t.invalidateKeyLocked(k)...)
		}
	}
	return evicted
}

func (t *PromptTrie) invalidateKeyLocked(key PromptEpochKey) []*PromptEntry {
	root := t.rootForKeyLocked(key)
	if root == nil {
		return nil
	}
	entries := root.CollectDescendantEntries()
	for _, e := range entries {
		if e != nil {
			e.node = nil
		}
	}
	t.size -= len(entries)
	if key == (PromptEpochKey{}) {
		t.root = newTrieRoot()
	} else {
		delete(t.epochs, key)
	}
	return entries
}

// MatchTrimmable is an alias for FindTrimmablePrefix.
func (t *PromptTrie) MatchTrimmable(tokens []int) (*PromptEntry, int, int, bool) {
	return t.FindTrimmablePrefix(tokens)
}

// Size returns the number of indexed prompt entries in the trie.
func (t *PromptTrie) Size() int {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return t.size
}

// Root returns the root node of the trie.
func (t *PromptTrie) Root() *TrieNode {
	return t.root
}
