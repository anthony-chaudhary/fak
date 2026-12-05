package ctxmmu

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
)

// ToolPage is the catalog view of one content-hashed read-only tool-schema page.
type ToolPage struct {
	Name string // advertised tool name (ranking input; NOT the page identity)
	Hash string // hex(sha256) of the schema bytes — the page identity and dedup key
	Len  int    // schema length in bytes
}

type toolPageState struct {
	page   ToolPage
	body   []byte
	heldID string
}

type ToolPageTable struct {
	mu        sync.Mutex
	mmu       *MMU
	pages     map[string]*toolPageState // hash -> page (identity = content hash)
	dedupHits int64
}

// NewToolPageTable builds a table paging through m (nil falls back to Default).
func NewToolPageTable(m *MMU) *ToolPageTable {
	if m == nil {
		m = Default
	}
	return &ToolPageTable{mmu: m, pages: map[string]*toolPageState{}}
}

func ToolSchemaHash(schema []byte) string {
	sum := sha256.Sum256(schema)
	return hex.EncodeToString(sum[:])
}

func (t *ToolPageTable) Register(name string, schema []byte) (hash string, dedup bool) {
	if t == nil || len(schema) == 0 {
		return "", false
	}
	hash = ToolSchemaHash(schema)
	t.mu.Lock()
	defer t.mu.Unlock()
	if _, ok := t.pages[hash]; ok {
		atomic.AddInt64(&t.dedupHits, 1)
		return hash, true
	}
	body := make([]byte, len(schema))
	copy(body, schema)
	t.pages[hash] = &toolPageState{
		page: ToolPage{Name: name, Hash: hash, Len: len(schema)},
		body: body,
	}
	return hash, false
}

func (t *ToolPageTable) Evict(ctx context.Context, hash string) bool {
	if t == nil {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	st, ok := t.pages[hash]
	if !ok || st.body == nil {
		return false
	}
	id, paged := t.mmu.PageOutBody(ctx, st.body)
	if !paged {
		return false // no durable handle — keep the bytes resident, never drop them
	}
	st.heldID = id
	st.body = nil
	return true
}

func (t *ToolPageTable) Fault(ctx context.Context, hash string) ([]byte, error) {
	if t == nil {
		return nil, fmt.Errorf("ctxmmu: nil tool page table")
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	st, ok := t.pages[hash]
	if !ok {
		return nil, fmt.Errorf("ctxmmu: no tool page %s", hash)
	}
	if st.body == nil {
		t.mmu.Clear(st.heldID)
		body, err := t.mmu.PageInBody(ctx, st.heldID)
		if err != nil {
			return nil, fmt.Errorf("ctxmmu: tool page %s re-fault: %w", hash, err)
		}
		if ToolSchemaHash(body) != hash {
			return nil, fmt.Errorf("ctxmmu: tool page %s re-faulted with mismatched content", hash)
		}
		st.body = body
		st.heldID = ""
	}
	out := make([]byte, len(st.body))
	copy(out, st.body)
	return out, nil
}

func (t *ToolPageTable) Pages() []ToolPage {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	out := make([]ToolPage, 0, len(t.pages))
	for _, st := range t.pages {
		out = append(out, st.page)
	}
	t.mu.Unlock()
	sortToolPages(out)
	return out
}

func (t *ToolPageTable) ResidentSet(intent string, max int) []ToolPage {
	pages := t.Pages() // canonical pre-order → deterministic ties
	toks := intentTokens(intent)
	if len(toks) > 0 {
		type hit struct {
			page  ToolPage
			score int
		}
		hits := make([]hit, 0, len(pages))
		for _, p := range pages {
			if s := toolPageScore(p, toks); s > 0 {
				hits = append(hits, hit{p, s})
			}
		}
		if len(hits) > 0 {
			sort.SliceStable(hits, func(i, j int) bool { return hits[i].score > hits[j].score })
			pages = make([]ToolPage, len(hits))
			for i, h := range hits {
				pages[i] = h.page
			}
		}
	}
	if max > 0 && len(pages) > max {
		pages = pages[:max]
	}
	return pages
}

func PrefixHash(pages []ToolPage) string {
	ordered := append([]ToolPage(nil), pages...)
	sortToolPages(ordered)
	h := sha256.New()
	for _, p := range ordered {
		h.Write([]byte(p.Name))
		h.Write([]byte{0})
		h.Write([]byte(p.Hash))
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func (t *ToolPageTable) ResidentBytes() int64 {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	var n int64
	for _, st := range t.pages {
		n += int64(len(st.body))
	}
	return n
}

func (t *ToolPageTable) DedupHits() int64 {
	if t == nil {
		return 0
	}
	return atomic.LoadInt64(&t.dedupHits)
}

// Len reports the catalog size (resident + evicted pages).
func (t *ToolPageTable) Len() int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return len(t.pages)
}

func (t *ToolPageTable) Resident(hash string) bool {
	if t == nil {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	st, ok := t.pages[hash]
	return ok && st.body != nil
}

func sortToolPages(pages []ToolPage) {
	sort.Slice(pages, func(i, j int) bool {
		if pages[i].Name != pages[j].Name {
			return pages[i].Name < pages[j].Name
		}
		return pages[i].Hash < pages[j].Hash
	})
}

func intentTokens(intent string) []string {
	return strings.FieldsFunc(strings.ToLower(intent), func(r rune) bool {
		return (r < 'a' || r > 'z') && (r < '0' || r > '9')
	})
}

func toolPageScore(p ToolPage, toks []string) int {
	name := strings.ToLower(p.Name)
	parts := strings.FieldsFunc(name, func(r rune) bool { return r == '_' || r == '-' })
	total := 0
	for _, tk := range toks {
		if name == tk {
			total += 12
		}
		for _, part := range parts {
			if part == tk {
				total += 8
				break
			}
		}
		if strings.Contains(name, tk) {
			total += 5
		}
	}
	return total
}
