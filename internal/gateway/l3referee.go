package gateway

import (
	"github.com/anthony-chaudhary/fak/internal/abi"
)

const L3DurabilityDeferred = "deferred-to-s7-durability-gate"

type L3DurabilityVerdict func(page abi.Ref, payload []byte) string

func deferDurability(abi.Ref, []byte) string { return L3DurabilityDeferred }

type L3PageMeta struct {
	Digest     string
	Scope      abi.ShareScope
	Taint      abi.TaintLabel
	OwnerTag   string
	Durability string
}

type L3Backend interface {
	Get(key string) (payload []byte, meta L3PageMeta, ok bool)
	Set(key string, payload []byte, meta L3PageMeta)
}

type RefereeSidecar struct {
	backend    L3Backend
	durability L3DurabilityVerdict
}

func NewRefereeSidecar(backend L3Backend, durability L3DurabilityVerdict) *RefereeSidecar {
	if durability == nil {
		durability = deferDurability
	}
	return &RefereeSidecar{backend: backend, durability: durability}
}

func (s *RefereeSidecar) Set(page abi.Ref, ownerTag string, payload []byte) L3PageMeta {
	meta := L3PageMeta{
		Digest:     page.Digest, // G1: the content identity a later get verifies the bytes against
		Scope:      page.Scope,  // G4: the capability the producer stamped
		Taint:      page.Taint,  // G5: the IFC provenance label (fail-closed TaintTainted if unstamped)
		OwnerTag:   ownerTag,
		Durability: s.durability(page, payload), // #496: call the S7 verdict to tier the set
	}
	// CONTROL PATH ONLY: the bytes are forwarded unmodified; the sidecar touches only meta.
	s.backend.Set(page.Digest, payload, meta)
	return meta
}

func (s *RefereeSidecar) Get(pageKey, readerTag string) (payload []byte, meta L3PageMeta, found bool, v L3ShareVerdict) {
	fetched, meta, ok := s.backend.Get(pageKey)
	if !ok {
		// A miss is not a refusal: the tier simply does not hold this page.
		return nil, L3PageMeta{}, false, L3ShareVerdict{}
	}

	page := abi.Ref{
		Kind:   abi.RefRegion,
		Digest: meta.Digest, // G1: the identity the bytes must hash to
		Scope:  meta.Scope,  // G4: the capability the reader is checked against
		Taint:  meta.Taint,  // G5: provenance carried through the round-trip
		Len:    int64(len(fetched)),
	}
	v = AdmitL3SharedPage(L3SharedGet{
		Page:      page,
		OwnerTag:  meta.OwnerTag,
		ReaderTag: readerTag,
		Fetched:   fetched,
	})
	if !v.Admitted {
		// REFUSED (G1 mismatch or G4 scope) — fail-closed, the bytes are never served.
		return nil, meta, true, v
	}
	// ADMITTED: forward the EXACT slice the backend returned — identity-equal, no copy.
	return fetched, meta, true, v
}

type MockL3Backend struct {
	pages      map[string]mockL3Page
	sets, gets int
}

// mockL3Page is one resident page: the tier's own copy of the bytes and its meta.
type mockL3Page struct {
	payload []byte
	meta    L3PageMeta
}

// NewMockL3Backend allocates an empty in-memory L3 exemplar.
func NewMockL3Backend() *MockL3Backend {
	return &MockL3Backend{pages: map[string]mockL3Page{}}
}

func (m *MockL3Backend) Set(key string, payload []byte, meta L3PageMeta) {
	m.sets++
	m.pages[key] = mockL3Page{payload: append([]byte(nil), payload...), meta: meta}
}

func (m *MockL3Backend) Get(key string) ([]byte, L3PageMeta, bool) {
	m.gets++
	p, ok := m.pages[key]
	if !ok {
		return nil, L3PageMeta{}, false
	}
	return p.payload, p.meta, true
}

// Stats reports set/get op counts for tests and KPI taps.
func (m *MockL3Backend) Stats() (sets, gets int) { return m.sets, m.gets }

func (m *MockL3Backend) Exists(keys []string) []bool {
	m.gets += len(keys) // an exists probe is an mget over the key set
	out := make([]bool, len(keys))
	for i, k := range keys {
		_, ok := m.pages[k]
		out[i] = ok
	}
	return out
}

func (m *MockL3Backend) Delete(key string) bool {
	_, ok := m.pages[key]
	delete(m.pages, key)
	return ok
}

var (
	_ L3Backend     = (*MockL3Backend)(nil)
	_ L3PoolWitness = (*MockL3Backend)(nil)
)
