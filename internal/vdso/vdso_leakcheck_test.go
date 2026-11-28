package vdso

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/leakcheck"
)

type vdsoFakeTB struct {
	failed bool
	msgs   []string
}

func (f *vdsoFakeTB) Helper() {}
func (f *vdsoFakeTB) Errorf(format string, args ...any) {
	f.failed = true
	f.msgs = append(f.msgs, fmt.Sprintf(format, args...))
}
func (f *vdsoFakeTB) Fatalf(format string, args ...any) {
	f.failed = true
	f.msgs = append(f.msgs, fmt.Sprintf(format, args...))
}

// fak-test:runtime fast est=15ms lane=default
func TestLeakCheck_VDSOCachesAndLedgersBoundedSize(t *testing.T) {
	ctx := context.Background()
	const capLimit = 16
	const steps = 400

	v := New(capLimit)
	v.SetGranularity(Resource)
	v.SetNodeEpochLimit(capLimit)
	v.SetRevokedWitnessLimit(capLimit)

	// 1. Tier-2 LRU cache stays bounded by capLimit across steps distinct fills.
	leakcheck.BoundedSize(t, steps, capLimit, func(i int) {
		call := &abi.ToolCall{
			Tool: "search_direct_flight",
			Args: abi.Ref{
				Kind:   abi.RefInline,
				Inline: []byte(fmt.Sprintf(`{"origin":"SFO","destination":"JFK","day":%d}`, i)),
			},
			Meta: map[string]string{
				"readOnlyHint":   "true",
				"idempotentHint": "true",
				"witness":        fmt.Sprintf("wit-%04d", i),
			},
		}
		res := &abi.Result{
			Call:    call,
			Status:  abi.StatusOK,
			Payload: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"flights":[]}`)},
		}
		_, err := v.StoreResult(ctx, call, res)
		if err != nil {
			t.Fatalf("step %d: StoreResult failed: %v", i, err)
		}
	}, func() int {
		return v.Tier2State().Occupancy
	})

	// 2. Scoped node-epoch table stays bounded by NodeEpochLimit across distinct entity writes.
	leakcheck.BoundedSize(t, steps, capLimit, func(i int) {
		writeCall := &abi.ToolCall{
			Tool: "book_flight",
			Args: abi.Ref{
				Kind:   abi.RefInline,
				Inline: []byte(fmt.Sprintf(`{"origin":"SFO","destination":"DST%04d"}`, i)),
			},
		}
		v.Emit(abi.Event{
			Kind:   abi.EvComplete,
			Call:   writeCall,
			Result: &abi.Result{Call: writeCall, Status: abi.StatusOK},
		})
	}, v.NodeEpochs)

	// 3. Revoked-witness ledger stays bounded by RevokedWitnessLimit across distinct revocations.
	leakcheck.BoundedSize(t, steps, capLimit, func(i int) {
		v.Revoke(fmt.Sprintf("wit-revoke-%04d", i))
	}, v.RevokedWitnesses)

	// 4. Tier-2 SearchCache stays bounded by capacity across distinct search queries.
	sc := NewSearchCache(capLimit)
	leakcheck.BoundedSize(t, steps, capLimit, func(i int) {
		args := []byte(fmt.Sprintf(`{"pattern":"needle_%04d","path":"dir_%02d"}`, i, i%8))
		call := &abi.ToolCall{
			Tool: "Grep",
			Args: abi.Ref{Kind: abi.RefInline, Inline: args},
		}
		res := &abi.Result{
			Call:    call,
			Status:  abi.StatusOK,
			Payload: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"matches":[]}`)},
		}
		sc.Put(call, args, res, fmt.Sprintf("swit-%04d", i))
	}, sc.Len)

	// Positive control: an unbounded cache map fires BoundedSize on overflow.
	unbounded := make(map[string]struct{})
	f := &vdsoFakeTB{}
	leakcheck.BoundedSize(f, steps, capLimit, func(i int) {
		unbounded[fmt.Sprintf("key-%04d", i)] = struct{}{}
	}, func() int { return len(unbounded) })
	if !f.failed {
		t.Fatal("positive control: BoundedSize must fail when cache entries grow past cap without eviction")
	}
}

// fak-test:runtime fast est=25ms lane=default
func TestLeakCheck_VDSOInProcessReadAndSubscriptionsStable(t *testing.T) {
	tmpDir := t.TempDir()
	fileA := filepath.Join(tmpDir, "a.txt")
	fileB := filepath.Join(tmpDir, "b.txt")
	if err := os.WriteFile(fileA, []byte("alpha\nbeta\n"), 0o644); err != nil {
		t.Fatalf("write fileA: %v", err)
	}
	if err := os.WriteFile(fileB, []byte("gamma\ndelta\n"), 0o644); err != nil {
		t.Fatalf("write fileB: %v", err)
	}

	v := New(32)
	leakcheck.Stable(t, leakcheck.StableOpts{
		Iters:  30,
		Warmup: 2,
		Slack:  4,
		Settle: 500 * time.Millisecond,
	}, func(i int) {
		cancelMut := v.Subscribe(func(Mutation) {})
		cancelRev := v.SubscribeRevocations(func(Revocation) {})
		spec := &ShellReadSpec{
			Op:         "compound",
			Connectors: []string{"&&"},
			SubSpecs: []*ShellReadSpec{
				{Op: "cat", FilePath: fileA},
				{Op: "head", FilePath: fileB, Lines: 1, HasLines: true},
			},
		}
		res := ExecuteInProcessRead(spec, tmpDir)
		if res.ExitCode != 0 {
			t.Fatalf("iter %d: ExecuteInProcessRead exit=%d stderr=%q", i, res.ExitCode, res.Stderr)
		}
		v.Revoke(fmt.Sprintf("stable-wit-%d", i))
		cancelMut()
		cancelRev()
	})

	// Positive control: a leaked background goroutine per read fires Stable.
	release := make(chan struct{})
	defer close(release)
	f := &vdsoFakeTB{}
	leakcheck.Stable(f, leakcheck.StableOpts{
		Iters:  12,
		Warmup: 1,
		Slack:  2,
		Settle: 100 * time.Millisecond,
	}, func(i int) {
		go func() { <-release }()
	})
	if !f.failed {
		t.Fatal("positive control: Stable must fail when compound read leaks a goroutine")
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestLeakCheck_VDSOLookupAllocScaling(t *testing.T) {
	ctx := context.Background()

	// Per-lookup allocation must remain O(1) regardless of how many entries reside in the Tier-2 cache.
	setup := func(size int) func() {
		v := New(size + 16)
		for i := 0; i < size; i++ {
			c := &abi.ToolCall{
				Tool: "search_direct_flight",
				Args: abi.Ref{
					Kind:   abi.RefInline,
					Inline: []byte(fmt.Sprintf(`{"origin":"SFO","destination":"JFK","day":%d}`, i)),
				},
				Meta: map[string]string{
					"readOnlyHint":   "true",
					"idempotentHint": "true",
				},
			}
			r := &abi.Result{
				Call:    c,
				Status:  abi.StatusOK,
				Payload: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{"flights":["F1"]}`)},
			}
			_, _ = v.StoreResult(ctx, c, r)
		}
		targetCall := &abi.ToolCall{
			Tool: "search_direct_flight",
			Args: abi.Ref{
				Kind:   abi.RefInline,
				Inline: []byte(`{"origin":"SFO","destination":"JFK","day":0}`),
			},
			Meta: map[string]string{
				"readOnlyHint":   "true",
				"idempotentHint": "true",
			},
		}
		return func() {
			res, hit := v.Lookup(ctx, targetCall)
			if !hit || res == nil {
				t.Fatal("expected tier-2 vDSO cache hit")
			}
		}
	}

	ratio := leakcheck.AllocScaling(t, leakcheck.ScalingOpts{
		Small:    16,
		Large:    1024,
		Iters:    64,
		Warmup:   32,
		MaxRatio: 2.0,
	}, setup)
	if ratio > 2.0 {
		t.Fatalf("vDSO Lookup allocation scaled with cache occupancy: ratio=%.2f", ratio)
	}

	// Positive control: an operation that scans/copies O(occupancy) per lookup fires AllocScaling.
	f := &vdsoFakeTB{}
	leakcheck.AllocScaling(f, leakcheck.ScalingOpts{
		Small:    16,
		Large:    2048,
		Iters:    32,
		Warmup:   16,
		MaxRatio: 2.0,
	}, func(size int) func() {
		return func() {
			s := make([]int, size)
			s[0] = 1
			_ = s
		}
	})
	if !f.failed {
		t.Fatal("positive control: AllocScaling must fail when per-lookup allocation scales linearly with occupancy")
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestFileWitnessesCleanedOnEvictAndRevoke(t *testing.T) {
	v := New(2)
	v.mu.Lock()
	v.recordFileWitnessLocked("pkg/a/file1.go", "dir:w1")
	v.lru.PushFront(&entry{key: "k1", filePath: "pkg/a/file1.go", witness: "dir:w1"})
	v.cache["k1"] = v.lru.Front()

	v.recordFileWitnessLocked("pkg/b/file2.go", "dir:w2")
	v.lru.PushFront(&entry{key: "k2", filePath: "pkg/b/file2.go", witness: "dir:w2"})
	v.cache["k2"] = v.lru.Front()
	v.mu.Unlock()

	// Evict k1 via LRU: fileWitnesses must drop pkg/a/file1.go, pkg/a, and dir:w1 from ".".
	v.mu.Lock()
	back := v.lru.Back()
	e1 := back.Value.(*entry)
	v.lru.Remove(back)
	delete(v.cache, e1.key)
	v.untrackFileWitnessLocked(e1.filePath, e1.witness)
	if _, ok := v.fileWitnesses["pkg/a/file1.go"]; ok {
		v.mu.Unlock()
		t.Fatal("expected pkg/a/file1.go to be untracked after eviction")
	}
	if _, ok := v.fileWitnesses["pkg/a"]; ok {
		v.mu.Unlock()
		t.Fatal("expected directory pkg/a to be untracked after eviction of dir:w1")
	}
	if dot := v.fileWitnesses["."]; dot != nil {
		if _, hasW1 := dot["dir:w1"]; hasW1 {
			v.mu.Unlock()
			t.Fatal("expected dir:w1 to be removed from '.' after eviction")
		}
	}
	v.mu.Unlock()

	// Revoke dir:w2: fileWitnesses must become completely empty.
	if evicted := v.Revoke("dir:w2"); evicted != 1 {
		t.Fatalf("Revoke(dir:w2) evicted = %d, want 1", evicted)
	}
	v.mu.Lock()
	rem := len(v.fileWitnesses)
	v.mu.Unlock()
	if rem != 0 {
		t.Fatalf("expected fileWitnesses to be empty after eviction + revoke, got %d keys", rem)
	}
}
