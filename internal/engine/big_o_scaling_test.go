package engine

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/strmatch"
)

func makeScalingPrompt(seed, length, shared int) []int {
	p := make([]int, length)
	for i := 0; i < shared && i < length; i++ {
		p[i] = i + 1
	}
	for i := shared; i < length; i++ {
		p[i] = (seed+1)*100000 + i
	}
	return p
}

func BenchmarkTokenPrefixLRULongestOverlapScaling(b *testing.B) {
	sizes := []int{16, 128, 1024}
	for _, n := range sizes {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			lru := newTokenPrefixLRU(n)
			for i := 0; i < n; i++ {
				lru.admit(makeScalingPrompt(i, 64, 32))
			}
			query := makeScalingPrompt(n/2, 64, 32)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if got := lru.longestOverlap(query); got != 64 {
					b.Fatalf("longestOverlap = %d, want 64", got)
				}
			}
		})
	}
}

func BenchmarkTokenPrefixLRUAdmitEvictScaling(b *testing.B) {
	sizes := []int{16, 128, 1024}
	for _, n := range sizes {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			lru := newTokenPrefixLRU(n)
			for i := 0; i < n; i++ {
				lru.admit(makeScalingPrompt(i, 64, 32))
			}
			pool := make([][]int, 256)
			for i := range pool {
				pool[i] = makeScalingPrompt(n+i, 64, 32)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				lru.admit(pool[i&255])
			}
		})
	}
}

func BenchmarkTryPromoteWaitingScaling(b *testing.B) {
	sizes := []int{16, 128, 1024}
	for _, n := range sizes {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			slots := make([]*Slot, n)
			for i := range slots {
				slots[i] = &Slot{Index: i, State: SlotStateEmpty}
			}
			reqs := make([]*SubagentRequest, n)
			for i := range reqs {
				reqs[i] = &SubagentRequest{
					SessionID:    fmt.Sprintf("s-%d", i),
					PromptTokens: []int{1},
					TargetTokens: 1,
				}
			}
			cb := &ContinuousBatcher{
				cfg: ContinuousBatcherConfig{
					MaxSlots:        n,
					KVBytesPerToken: 1024,
					MaxKVCacheBytes: 1 << 40,
				},
				slots:      slots,
				sessionMap: make(map[string]*Slot, n),
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				b.StopTimer()
				for j := range cb.slots {
					cb.slots[j].State = SlotStateEmpty
					cb.slots[j].KVCacheBytes = 0
				}
				clear(cb.sessionMap)
				cb.waitingQueue = append(cb.waitingQueue[:0], reqs...)
				cb.waitingHead = 0
				b.StartTimer()
				promoted := cb.tryPromoteWaitingLocked()
				if len(promoted) != n {
					b.Fatalf("promoted = %d, want %d", len(promoted), n)
				}
			}
		})
	}
}

type refTokenPrefixLRU struct {
	capacity int
	entries  [][]int
}

func (r *refTokenPrefixLRU) longestOverlap(prompt []int) int {
	if len(prompt) == 0 {
		return 0
	}
	best := 0
	for _, held := range r.entries {
		if n := strmatch.CommonSlicePrefixLen(held, prompt); n > best {
			best = n
		}
	}
	return best
}

func (r *refTokenPrefixLRU) admit(prompt []int) {
	if len(prompt) == 0 {
		return
	}
	for i, held := range r.entries {
		if len(held) == len(prompt) && strmatch.CommonSlicePrefixLen(held, prompt) == len(prompt) {
			r.entries = append(r.entries[:i], r.entries[i+1:]...)
			r.entries = append(r.entries, held)
			return
		}
	}
	if len(r.entries) >= r.capacity {
		r.entries = r.entries[1:]
	}
	r.entries = append(r.entries, append([]int(nil), prompt...))
}

func countTrieNodes(n *prefixRadixNode) int {
	if n == nil {
		return 0
	}
	total := 1
	for _, c := range n.children {
		total += countTrieNodes(c)
	}
	return total
}

func TestTokenPrefixLRUParityAndBoundedRetention(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	vocab := make([][]int, 24)
	for i := range vocab {
		shared := rng.Intn(4) * 3
		length := 1 + rng.Intn(12)
		vocab[i] = makeScalingPrompt(i%6, length, shared)
	}
	vocab = append(vocab, []int{1, 2}, []int{1, 2, 3, 4}, []int{1, 2, 3}, []int{1})

	for _, capVal := range []int{1, 4, 16} {
		t.Run(fmt.Sprintf("cap=%d", capVal), func(t *testing.T) {
			got := newTokenPrefixLRU(capVal)
			ref := &refTokenPrefixLRU{capacity: capVal}

			for step := 0; step < 500; step++ {
				p := vocab[rng.Intn(len(vocab))]
				if rng.Intn(2) == 0 {
					got.admit(p)
					ref.admit(p)
				} else {
					g := got.longestOverlap(p)
					w := ref.longestOverlap(p)
					if g != w {
						t.Fatalf("step %d: longestOverlap(%v) = %d, want %d", step, p, g, w)
					}
				}
				if got.len() != len(ref.entries) {
					t.Fatalf("step %d: len = %d, want %d", step, got.len(), len(ref.entries))
				}
				if got.len() > capVal {
					t.Fatalf("step %d: len = %d exceeds cap %d", step, got.len(), capVal)
				}
			}

			maxExpectedNodes := 1 + 2*capVal
			if nodes := countTrieNodes(got.root); nodes > maxExpectedNodes {
				t.Fatalf("trie nodes = %d, want <= %d", nodes, maxExpectedNodes)
			}
		})
	}
}

func TestContinuousBatcherWaitingQueueBoundedRetention(t *testing.T) {
	cb, err := NewContinuousBatcher(ContinuousBatcherConfig{
		MaxSlots:        4,
		KVBytesPerToken: 1024,
		MaxKVCacheBytes: 1024 * 1024,
	})
	if err != nil {
		t.Fatalf("NewContinuousBatcher: %v", err)
	}
	defer cb.Close()

	for i := 0; i < 4; i++ {
		if _, err := cb.Submit(&SubagentRequest{
			SessionID:    fmt.Sprintf("active-%d", i),
			PromptTokens: []int{1, 2},
			TargetTokens: 100,
		}); err != nil {
			t.Fatalf("Submit active-%d: %v", i, err)
		}
	}

	for i := 0; i < 500; i++ {
		id := fmt.Sprintf("wait-%d", i)
		if _, err := cb.Submit(&SubagentRequest{
			SessionID:    id,
			PromptTokens: []int{1, 2},
			TargetTokens: 4,
		}); err != nil {
			t.Fatalf("Submit %s: %v", id, err)
		}
	}
	if got := cb.WaitingQueueLength(); got != 500 {
		t.Fatalf("WaitingQueueLength = %d, want 500", got)
	}

	for i := 0; i < 200; i++ {
		if err := cb.Cancel(fmt.Sprintf("wait-%d", i)); err != nil {
			t.Fatalf("Cancel wait-%d: %v", i, err)
		}
	}
	if got := cb.WaitingQueueLength(); got != 300 {
		t.Fatalf("WaitingQueueLength after cancels = %d, want 300", got)
	}

	cb.mu.Lock()
	if cb.waitingHead >= 64 && cb.waitingHead*2 >= len(cb.waitingQueue) {
		cb.mu.Unlock()
		t.Fatalf("waitingQueue did not compact: head=%d len=%d", cb.waitingHead, len(cb.waitingQueue))
	}
	for i := 0; i < cb.waitingHead; i++ {
		if cb.waitingQueue[i] != nil {
			cb.mu.Unlock()
			t.Fatalf("leaked pointer at waitingQueue[%d]", i)
		}
	}
	cb.mu.Unlock()

	for i := 0; i < 4; i++ {
		if err := cb.Cancel(fmt.Sprintf("active-%d", i)); err != nil {
			t.Fatalf("Cancel active-%d: %v", i, err)
		}
	}

	for cb.WaitingQueueLength() > 0 {
		cb.mu.Lock()
		for i := range cb.slots {
			if cb.slots[i].State != SlotStateEmpty {
				delete(cb.sessionMap, cb.slots[i].SessionID)
				cb.slots[i] = &Slot{Index: i, State: SlotStateEmpty}
			}
		}
		cb.tryPromoteWaitingLocked()
		cb.mu.Unlock()
	}

	cb.mu.Lock()
	if cb.waitingHead != 0 || len(cb.waitingQueue) != 0 {
		cb.mu.Unlock()
		t.Fatalf("after drain: head=%d len=%d, want 0, 0", cb.waitingHead, len(cb.waitingQueue))
	}
	cb.mu.Unlock()
}
