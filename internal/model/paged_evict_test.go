package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/cachemeta"
)

func pagedEvictCfg() Config {
	return Config{
		HiddenSize:        32,
		NumLayers:         2,
		NumHeads:          4,
		NumKVHeads:        2,
		HeadDim:           8,
		IntermediateSize:  64,
		VocabSize:         97,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		RopeThetaPerLayer: []float64{10000, 1000000},
		BlockTopology:     SandwichNorm,
	}
}

func snapshotCacheToPaged(pool *PagedKVPool, c *KVCache) *PagedKV {
	nL, w := pool.nLayers, c.kvStride()
	s := pool.NewSequence()
	for pos := 0; pos < c.Len(); pos++ {
		k := make([][]float32, nL)
		kraw := make([][]float32, nL)
		v := make([][]float32, nL)
		for l := 0; l < nL; l++ {
			k[l] = append([]float32(nil), c.K[l][pos*w:(pos+1)*w]...)
			kraw[l] = append([]float32(nil), c.Kraw[l][pos*w:(pos+1)*w]...)
			v[l] = append([]float32(nil), c.V[l][pos*w:(pos+1)*w]...)
		}
		s.AppendRaw(k, kraw, v)
	}
	return s
}

func churnNonContiguous(pool *PagedKVPool) []int {
	var decoy []int
	for i := 0; i < 6; i++ {
		decoy = append(decoy, pool.alloc())
	}
	live := decoy[:0:0]
	for i, id := range decoy {
		if i%2 == 0 {
			pool.release(id) // free the even ids; the LIFO free list pops them in reverse
		} else {
			live = append(live, id)
		}
	}
	return live
}

func tableAscending(table []int) bool {
	for i := 1; i < len(table); i++ {
		if table[i] < table[i-1] {
			return false
		}
	}
	return true
}

func TestPagedEvictBitIdenticalToContiguous(t *testing.T) {
	cfg := pagedEvictCfg()
	m := NewSynthetic(cfg)

	all := []int{3, 17, 5, 23, 41, 2, 19} // 7 tokens
	const from, n = 2, 3                  // middle span [2,5); survivors {0,1,5,6} -> {0,1,2,3}

	cs := m.NewSession()
	cs.Prefill(all)

	pool := NewPagedKVPoolWithRaw(cfg, 4)
	churnNonContiguous(pool)
	seq := snapshotCacheToPaged(pool, cs.Cache)
	if tableAscending(seq.table) {
		t.Fatalf("weak setup: page table %v is physically contiguous; the proof must exercise non-contiguous blocks", seq.table)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		assertFloat32BitsEqual(t, "pre-evict K l"+itoa(l), cs.Cache.K[l], seq.GatherK(l))
		assertFloat32BitsEqual(t, "pre-evict Kraw l"+itoa(l), cs.Cache.Kraw[l], seq.GatherKraw(l))
		assertFloat32BitsEqual(t, "pre-evict V l"+itoa(l), cs.Cache.V[l], seq.GatherV(l))
	}

	rc := cs.Cache.Evict(from, n)
	rp := seq.Evict(from, n, cfg)
	if rc != rp || rc != n {
		t.Fatalf("removed mismatch: contiguous=%d paged=%d want=%d", rc, rp, n)
	}
	if seq.Len() != cs.Cache.Len() {
		t.Fatalf("post-evict len mismatch: contiguous=%d paged=%d", cs.Cache.Len(), seq.Len())
	}

	for l := 0; l < cfg.NumLayers; l++ {
		assertFloat32BitsEqual(t, "paged-evict K l"+itoa(l), cs.Cache.K[l], seq.GatherK(l))
		assertFloat32BitsEqual(t, "paged-evict Kraw l"+itoa(l), cs.Cache.Kraw[l], seq.GatherKraw(l))
		assertFloat32BitsEqual(t, "paged-evict V l"+itoa(l), cs.Cache.V[l], seq.GatherV(l))
	}

	rebuilt := NewKVCache(cfg)
	for l := 0; l < cfg.NumLayers; l++ {
		rebuilt.K[l] = seq.GatherK(l)
		rebuilt.Kraw[l] = seq.GatherKraw(l)
		rebuilt.V[l] = seq.GatherV(l)
	}
	rebuilt.pos = make([]int, seq.Len())
	for i := range rebuilt.pos {
		rebuilt.pos[i] = i
	}
	ps := &Session{M: m, Cache: rebuilt}
	const nextTok = 7
	wantLogits := cs.Step(nextTok)
	gotLogits := ps.Step(nextTok)
	assertFloat32BitsEqual(t, "post-evict next-token logits", wantLogits, gotLogits)
}

func TestPagedEvictCOWLeavesForkedParentUnchanged(t *testing.T) {
	cfg := pagedEvictCfg()
	m := NewSynthetic(cfg)
	all := []int{3, 17, 5, 23, 41, 2, 19}
	const from, n = 2, 3

	cs := m.NewSession()
	cs.Prefill(all)

	pool := NewPagedKVPoolWithRaw(cfg, 4)
	parent := snapshotCacheToPaged(pool, cs.Cache)
	child := parent.Fork()
	if pb := pool.PhysicalBlocks(); pb != parent.Blocks() {
		t.Fatalf("Fork copied bytes: PhysicalBlocks=%d, want %d (shared)", pb, parent.Blocks())
	}

	parentK := make([][]float32, cfg.NumLayers)
	parentKraw := make([][]float32, cfg.NumLayers)
	parentV := make([][]float32, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		parentK[l] = parent.GatherK(l)
		parentKraw[l] = parent.GatherKraw(l)
		parentV[l] = parent.GatherV(l)
	}

	child.Evict(from, n, cfg)
	cs.Cache.Evict(from, n)

	for l := 0; l < cfg.NumLayers; l++ {
		assertFloat32BitsEqual(t, "parent K unchanged l"+itoa(l), parentK[l], parent.GatherK(l))
		assertFloat32BitsEqual(t, "parent Kraw unchanged l"+itoa(l), parentKraw[l], parent.GatherKraw(l))
		assertFloat32BitsEqual(t, "parent V unchanged l"+itoa(l), parentV[l], parent.GatherV(l))
	}
	if parent.Len() != len(all) {
		t.Fatalf("parent length changed by child evict: %d != %d", parent.Len(), len(all))
	}

	for l := 0; l < cfg.NumLayers; l++ {
		assertFloat32BitsEqual(t, "child K == contiguous l"+itoa(l), cs.Cache.K[l], child.GatherK(l))
		assertFloat32BitsEqual(t, "child V == contiguous l"+itoa(l), cs.Cache.V[l], child.GatherV(l))
	}
}

func TestPagedEvictGovernedAttestationCarriesRefereeDescriptor(t *testing.T) {
	cfg := pagedEvictCfg()
	m := NewSynthetic(cfg)
	all := []int{3, 17, 5, 23, 41, 2, 19}
	const from, n = 2, 3

	cs := m.NewSession()
	cs.Prefill(all)
	seq := snapshotCacheToPaged(NewPagedKVPoolWithRaw(cfg, 4), cs.Cache)
	target := cachemeta.EntryID{
		Digest:    "span-27",
		MediaType: cachemeta.MediaKVSpan,
		Length:    n,
		Unit:      cachemeta.UnitPositions,
	}
	gov := cachemeta.KVGovernance{
		Security: cachemeta.Security{
			Taint:            abi.TaintQuarantined,
			Scope:            abi.ScopeAgent,
			AdmissionVerdict: cachemeta.AdmissionQuarantine,
			AdmittedBy:       "l3-referee",
		},
		Lease: "lease-27",
		DeletionCertificate: cachemeta.DeletionCertificate{
			Schema:  "fak.deletioncert/v1",
			Subject: "span-27",
			Digest:  "cert-27",
		},
	}

	rc := cs.Cache.Evict(from, n)
	rp, att := seq.EvictGoverned(from, n, cfg, target, gov)
	if rc != rp || rp != n {
		t.Fatalf("removed mismatch: contiguous=%d paged=%d want=%d", rc, rp, n)
	}
	if att.Target != target ||
		att.Scope != cachemeta.KVEvictionScopeExactSpan ||
		!att.ExactSpanSupported ||
		att.Degraded ||
		!att.RefereeAdmitted ||
		att.RefereeReason != cachemeta.KVRefereeAdmitted {
		t.Fatalf("native governed eviction did not attest exact-span outcome: %+v", att)
	}
	if att.Governance.Security.AdmissionVerdict != cachemeta.AdmissionQuarantine ||
		att.Governance.Security.AdmittedBy != "l3-referee" ||
		att.Governance.Lease != "lease-27" ||
		att.Governance.DeletionCertificate.Digest != "cert-27" {
		t.Fatalf("native governed eviction lost referee descriptor: %+v", att.Governance)
	}
	for l := 0; l < cfg.NumLayers; l++ {
		assertFloat32BitsEqual(t, "governed paged-evict K l"+itoa(l), cs.Cache.K[l], seq.GatherK(l))
		assertFloat32BitsEqual(t, "governed paged-evict Kraw l"+itoa(l), cs.Cache.Kraw[l], seq.GatherKraw(l))
		assertFloat32BitsEqual(t, "governed paged-evict V l"+itoa(l), cs.Cache.V[l], seq.GatherV(l))
	}
}

func TestPagedEvictGovernedRefusesUngovernedSpanBeforeMutation(t *testing.T) {
	cfg := pagedEvictCfg()
	m := NewSynthetic(cfg)
	cs := m.NewSession()
	cs.Prefill([]int{3, 17, 5, 23, 41, 2, 19})
	seq := snapshotCacheToPaged(NewPagedKVPoolWithRaw(cfg, 4), cs.Cache)

	beforeK := make([][]float32, cfg.NumLayers)
	beforeKraw := make([][]float32, cfg.NumLayers)
	beforeV := make([][]float32, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		beforeK[l] = seq.GatherK(l)
		beforeKraw[l] = seq.GatherKraw(l)
		beforeV[l] = seq.GatherV(l)
	}

	target := cachemeta.EntryID{Digest: "span-27", MediaType: cachemeta.MediaKVSpan, Length: 3, Unit: cachemeta.UnitPositions}
	gov := cachemeta.KVGovernance{
		Security: cachemeta.Security{
			Taint:            abi.TaintQuarantined,
			Scope:            abi.ScopeAgent,
			AdmissionVerdict: cachemeta.AdmissionQuarantine,
			AdmittedBy:       "l3-referee",
		},
		Lease: "lease-27",
	}

	removed, att := seq.EvictGoverned(2, 3, cfg, target, gov)
	if removed != 0 {
		t.Fatalf("ungoverned eviction removed %d positions, want 0", removed)
	}
	if att.RefereeAdmitted || att.RefereeReason != cachemeta.KVRefereeMissingDeletionCertificate {
		t.Fatalf("ungoverned eviction did not surface certificate refusal: %+v", att)
	}
	if seq.Len() != len([]int{3, 17, 5, 23, 41, 2, 19}) {
		t.Fatalf("ungoverned eviction changed length to %d", seq.Len())
	}
	for l := 0; l < cfg.NumLayers; l++ {
		assertFloat32BitsEqual(t, "refused paged-evict K l"+itoa(l), beforeK[l], seq.GatherK(l))
		assertFloat32BitsEqual(t, "refused paged-evict Kraw l"+itoa(l), beforeKraw[l], seq.GatherKraw(l))
		assertFloat32BitsEqual(t, "refused paged-evict V l"+itoa(l), beforeV[l], seq.GatherV(l))
	}
}
