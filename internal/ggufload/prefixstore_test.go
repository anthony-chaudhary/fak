package ggufload

import (
	"os"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/kvcache"
)

type fakeGenericKVSpanCopier struct {
	calls int
	lastN []int
}

func (f *fakeGenericKVSpanCopier) CopySpans(src, dst []compute.TensorRef, n []int) error {
	f.calls++
	f.lastN = append([]int(nil), n...)
	return nil
}

type fakeInk2SpanAdapterTarget struct {
	calls int
}

func (f *fakeInk2SpanAdapterTarget) Ink2CopySpans(src, dst []compute.Ink2Ref, n []int) error {
	f.calls++
	return nil
}

func makeTestSnapshot(layout kvcache.LayoutDesc, tokens []int, seed byte) *KVPageSnapshot {
	layers := make([]kvcache.SnapshotLayer, layout.Layers)
	for i := range layers {
		k := make([]byte, 16)
		v := make([]byte, 16)
		var ks, vs, extra []byte
		for j := range k {
			k[j] = seed + byte(i) + byte(j)
			v[j] = seed ^ byte(i+j)
		}
		if layout.Precision == kvcache.PrecisionNVFP4 {
			ks = []byte{seed + 1, seed + 2}
			vs = []byte{seed + 3, seed + 4}
		}
		if layout.ExtraStateFloatsPerSlot > 0 {
			extra = kvcache.Float32sToBytes([]float32{float32(seed), float32(i)})
		}
		if layout.Arch == "deepseek_mla" {
			v = nil
		}
		layers[i] = kvcache.SnapshotLayer{
			Index:   i,
			KCodes:  k,
			VCodes:  v,
			KScales: ks,
			VScales: vs,
			Extra:   extra,
		}
	}
	return &KVPageSnapshot{
		Layout: layout,
		Tokens: append([]int(nil), tokens...),
		Layers: layers,
	}
}

func TestKVPageSnapshotStoreMultiLayoutAndV2DiskCodec(t *testing.T) {
	inkLayout := kvcache.LayoutDesc{
		Arch:                    "inkling2",
		Precision:               kvcache.PrecisionFP16,
		Layers:                  4,
		KVHeads:                 2,
		HeadDim:                 16,
		Layout:                  kvcache.LayoutContiguous,
		ExtraStateFloatsPerSlot: 2,
	}
	qwenLayout := kvcache.LayoutDesc{
		Arch:       "qwen3.8",
		Precision:  kvcache.PrecisionNVFP4,
		Layers:     2,
		KVHeads:    4,
		HeadDim:    32,
		Layout:     kvcache.LayoutPaged,
		PageTokens: 16,
	}
	mlaLayout := kvcache.LayoutDesc{
		Arch:      "deepseek_mla",
		Precision: kvcache.PrecisionFP8,
		Layers:    2,
		KVHeads:   1,
		HeadDim:   64,
		Layout:    kvcache.LayoutContiguous,
	}

	layouts := []struct {
		name   string
		layout kvcache.LayoutDesc
	}{
		{name: "hybrid_looped_inkling2", layout: inkLayout},
		{name: "paged_gqa_qwen38", layout: qwenLayout},
		{name: "contiguous_mla_deepseek", layout: mlaLayout},
	}

	for _, tc := range layouts {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			snapTokens := seqTokens(8, 100)
			s1 := makeTestSnapshot(tc.layout, snapTokens, 11)
			encoded, err := EncodeKVPageSnapshotSlabV2(s1)
			if err != nil {
				t.Fatalf("EncodeKVPageSnapshotSlabV2: %v", err)
			}
			decoded, err := DecodeKVPageSnapshotSlab(encoded, &tc.layout)
			if err != nil {
				t.Fatalf("DecodeKVPageSnapshotSlab: %v", err)
			}
			if len(decoded.Layers) != tc.layout.Layers || len(decoded.Tokens) != len(snapTokens) {
				t.Fatalf("decoded shape mismatch: layers=%d tokens=%d", len(decoded.Layers), len(decoded.Tokens))
			}

			perRAM := s1.Bytes()
			st, err := NewKVPageSnapshotStore(KVPageSnapshotStoreConfig{
				CapBytes:     perRAM,
				MinTokens:    4,
				Layout:       tc.layout,
				DiskDir:      dir,
				DiskCapBytes: int64(len(encoded)) * 2,
			})
			if err != nil {
				t.Fatalf("NewKVPageSnapshotStore: %v", err)
			}
			defer st.Close()

			t1 := seqTokens(8, 100)
			t2 := seqTokens(8, 200)
			st.Put(makeTestSnapshot(tc.layout, t1, 11))
			st.Put(makeTestSnapshot(tc.layout, t2, 22))

			stats := st.Stats()
			if stats.Entries != 1 || stats.Evictions != 1 || stats.DiskSpills != 1 || stats.DiskEntries != 1 {
				t.Fatalf("unexpected spill stats: %+v", stats)
			}

			hit := st.Lookup(append(append([]int(nil), t1...), 999))
			if hit == nil || len(hit.Tokens) != len(t1) {
				t.Fatalf("expected disk hit for t1, got %v", hit)
			}
			if stats2 := st.Stats(); stats2.DiskHits != 1 || stats2.Hits != 1 {
				t.Fatalf("expected DiskHits=1 Hits=1, got %+v", stats2)
			}

			wrongArch := tc.layout
			wrongArch.Arch = "other_arch"
			if _, err := DecodeKVPageSnapshotSlab(encoded, &wrongArch); err == nil {
				t.Fatal("expected layout incompatibility error")
			}

			corrupt := append([]byte(nil), encoded...)
			corrupt[len(corrupt)-1] ^= 0xff
			if _, err := DecodeKVPageSnapshotSlab(corrupt, &tc.layout); err == nil {
				t.Fatal("expected CRC32C corruption error")
			}
		})
	}

	t.Run("layout_isolation_and_branch", func(t *testing.T) {
		st, err := NewKVPageSnapshotStore(KVPageSnapshotStoreConfig{
			CapBytes:  1 << 20,
			MinTokens: 4,
			Layout:    qwenLayout,
		})
		if err != nil {
			t.Fatal(err)
		}
		sys := seqTokens(8, 500)
		st.Put(makeTestSnapshot(inkLayout, sys, 1))
		st.Put(makeTestSnapshot(mlaLayout, sys, 2))
		if got := st.Lookup(append(append([]int(nil), sys...), 1)); got != nil {
			t.Fatalf("incompatible layouts must not hit: %+v", got)
		}

		qSnap := makeTestSnapshot(qwenLayout, append(append([]int(nil), sys...), 1, 2), 3)
		st.Put(qSnap)
		peer := append(append([]int(nil), sys...), 3, 4)
		if b := st.Branch(peer, 0, nil, -1); b != len(sys) {
			t.Fatalf("Branch = %d, want %d", b, len(sys))
		}
	})

	t.Run("disk_fail_closed_corruption", func(t *testing.T) {
		dir := t.TempDir()
		s1 := makeTestSnapshot(qwenLayout, seqTokens(8, 100), 11)
		st, err := NewKVPageSnapshotStore(KVPageSnapshotStoreConfig{
			CapBytes:     s1.Bytes(),
			MinTokens:    4,
			Layout:       qwenLayout,
			DiskDir:      dir,
			DiskCapBytes: 1 << 20,
		})
		if err != nil {
			t.Fatal(err)
		}
		t1 := seqTokens(8, 100)
		st.Put(s1)
		st.Put(makeTestSnapshot(qwenLayout, seqTokens(8, 200), 22))
		p := st.disk.entries[0].file
		if err := os.WriteFile(p, []byte("bad"), 0o600); err != nil {
			t.Fatal(err)
		}
		if got := st.Lookup(append(append([]int(nil), t1...), 1)); got != nil {
			t.Fatalf("corrupt disk slab should fail closed, got %v", got)
		}
		if stats := st.Stats(); stats.DiskErrors != 1 || stats.DiskEntries != 0 {
			t.Fatalf("expected DiskErrors=1 DiskEntries=0, got %+v", stats)
		}
	})
}

func TestKVPageSnapshotStoreEnvAndSpanCopier(t *testing.T) {
	env := func(kv map[string]string) func(string) (string, bool) {
		return func(k string) (string, bool) { v, ok := kv[k]; return v, ok }
	}
	st, err := NewKVPageSnapshotStoreFromEnv(env(map[string]string{
		"FAK_PREFIX_CACHE_MIB": "16",
		"FAK_PREFIX_MIN":       "12",
	}))
	if err != nil || st == nil || st.CapBytes() != 16<<20 || st.minTokens != 12 {
		t.Fatalf("env store: st=%+v err=%v", st, err)
	}

	g := &fakeGenericKVSpanCopier{}
	c1, ok := compute.NewKVSpanCopier(g)
	if !ok {
		t.Fatal("expected NewKVSpanCopier to accept KVSpanCopier")
	}
	if err := CopyPrefixSpans(c1, []compute.TensorRef{{Off: 1}}, []compute.TensorRef{{Off: 2}}, []int{64}); err != nil {
		t.Fatal(err)
	}
	if g.calls != 1 || len(g.lastN) != 1 || g.lastN[0] != 64 {
		t.Fatalf("unexpected generic copier calls=%d lastN=%v", g.calls, g.lastN)
	}

	a := &fakeInk2SpanAdapterTarget{}
	c2, ok := compute.NewKVSpanCopier(a)
	if !ok {
		t.Fatal("expected NewKVSpanCopier to adapt Ink2CopySpans")
	}
	if err := CopyPrefixSpans(c2, []compute.TensorRef{{Off: 0}}, []compute.TensorRef{{Off: 4}}, []int{32}); err != nil {
		t.Fatal(err)
	}
	if a.calls != 1 {
		t.Fatalf("expected 1 adapted Ink2CopySpans call, got %d", a.calls)
	}
}

func TestKVPageSnapshotStoreTenantTrieIsolation(t *testing.T) {
	layout := kvcache.LayoutDesc{
		Arch:       "qwen3.8",
		Precision:  kvcache.PrecisionNVFP4,
		Layers:     2,
		KVHeads:    4,
		HeadDim:    32,
		Layout:     kvcache.LayoutPaged,
		PageTokens: 16,
	}
	dir := t.TempDir()
	shared := seqTokens(8, 1000)
	sample := makeTestSnapshot(layout, shared, 1)
	st, err := NewKVPageSnapshotStore(KVPageSnapshotStoreConfig{
		CapBytes:     sample.Bytes() * 2,
		MinTokens:    4,
		Layout:       layout,
		DiskDir:      dir,
		DiskCapBytes: 1 << 20,
	})
	if err != nil {
		t.Fatalf("NewKVPageSnapshotStore: %v", err)
	}
	defer st.Close()

	snapA := makeTestSnapshot(layout, shared, 11)
	snapA.Tenant = "tenant-a"
	st.Put(snapA)

	query := append(append([]int(nil), shared...), 999)
	if got := st.LookupForTenant("tenant-a", query); got == nil || len(got.Tokens) != len(shared) || got.Tenant != "tenant-a" {
		t.Fatalf("tenant-a lookup = %+v, want len %d", got, len(shared))
	}
	if got := st.LookupForTenant("tenant-b", query); got != nil {
		t.Fatalf("tenant-b must not hit tenant-a entry: %+v", got)
	}
	if got := st.Lookup(query); got != nil {
		t.Fatalf("default tenant must not hit tenant-a entry: %+v", got)
	}

	branchPrompt := append(append([]int(nil), shared[:6]...), 777, 888)
	if b := st.BranchForTenant("tenant-a", branchPrompt, 0, nil, -1); b != 6 {
		t.Fatalf("tenant-a Branch = %d, want 6", b)
	}
	if b := st.BranchForTenant("tenant-b", branchPrompt, 0, nil, -1); b != 0 {
		t.Fatalf("tenant-b Branch = %d, want 0", b)
	}

	snapADup := makeTestSnapshot(layout, shared, 12)
	snapADup.Tenant = "tenant-a"
	st.Put(snapADup)
	if stats := st.Stats(); stats.Entries != 1 {
		t.Fatalf("dedup entries = %d, want 1", stats.Entries)
	}

	snapB1 := makeTestSnapshot(layout, seqTokens(8, 2000), 21)
	snapB1.Tenant = "tenant-b"
	snapB2 := makeTestSnapshot(layout, seqTokens(8, 3000), 22)
	snapB2.Tenant = "tenant-b"
	st.Put(snapB1)
	st.Put(snapB2)

	if got := st.LookupForTenant("tenant-b", query); got != nil {
		t.Fatalf("tenant-b must not hit spilled tenant-a disk entry: %+v", got)
	}
	if got := st.LookupForTenant("tenant-a", query); got == nil || got.Tenant != "tenant-a" {
		t.Fatalf("tenant-a disk reload failed: %+v", got)
	}
	if stats := st.Stats(); stats.DiskHits != 1 {
		t.Fatalf("DiskHits = %d, want 1", stats.DiskHits)
	}
}

func TestKVPageSnapshotStoreTrieScale2000(t *testing.T) {
	layout := kvcache.LayoutDesc{
		Arch:       "qwen3.8",
		Precision:  kvcache.PrecisionNVFP4,
		Layers:     2,
		KVHeads:    4,
		HeadDim:    32,
		Layout:     kvcache.LayoutPaged,
		PageTokens: 16,
	}
	const totalEntries = 2400
	wantEntries := totalEntries + totalEntries/3
	sample := makeTestSnapshot(layout, seqTokens(12, 1), 1)
	st, err := NewKVPageSnapshotStore(KVPageSnapshotStoreConfig{
		CapBytes:  sample.Bytes() * int64(wantEntries+64),
		MinTokens: 4,
		Layout:    layout,
	})
	if err != nil {
		t.Fatalf("NewKVPageSnapshotStore: %v", err)
	}

	tenants := []string{"t0", "t1", "t2", "t3"}
	for i := 0; i < totalEntries; i++ {
		toks := []int{1, 2, 3, 4, i / 100, i % 100, 10000 + i, 20000 + i}
		snap := makeTestSnapshot(layout, toks, byte(i))
		snap.Tenant = tenants[i%len(tenants)]
		st.Put(snap)
		if i%3 == 0 {
			longToks := append(append([]int(nil), toks...), 30000+i, 40000+i)
			longSnap := makeTestSnapshot(layout, longToks, byte(i+1))
			longSnap.Tenant = snap.Tenant
			st.Put(longSnap)
		}
	}

	if got := st.Stats().Entries; got != wantEntries {
		t.Fatalf("Entries = %d, want %d", got, wantEntries)
	}

	for i := 0; i < totalEntries; i += 37 {
		tenant := tenants[i%len(tenants)]
		otherTenant := tenants[(i+1)%len(tenants)]
		base := []int{1, 2, 3, 4, i / 100, i % 100, 10000 + i, 20000 + i}
		query := append(append([]int(nil), base...), 30000+i, 40000+i, 99999)
		hit := st.LookupForTenant(tenant, query)
		wantLen := 8
		if i%3 == 0 {
			wantLen = 10
		}
		if hit == nil || len(hit.Tokens) != wantLen {
			t.Fatalf("i=%d tenant=%s lookup len=%v, want %d", i, tenant, hit, wantLen)
		}
		if cross := st.LookupForTenant(otherTenant, query); cross != nil {
			t.Fatalf("i=%d cross-tenant hit from %s into %s", i, otherTenant, tenant)
		}
		branchQuery := append(append([]int(nil), base[:6]...), 88888, 77777)
		if b := st.BranchForTenant(tenant, branchQuery, 0, nil, -1); b != 6 {
			t.Fatalf("i=%d tenant=%s Branch = %d, want 6", i, tenant, b)
		}
	}

	st.capBytes = sample.Bytes() * 16
	st.evictRAMToCap()
	post := st.Stats()
	if post.HeldBytes > st.capBytes || post.Entries >= wantEntries {
		t.Fatalf("post-eviction stats = %+v, cap=%d", post, st.capBytes)
	}
}
