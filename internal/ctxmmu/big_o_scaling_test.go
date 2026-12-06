package ctxmmu

import (
	"fmt"
	"testing"
)

func TestExpertLRURingReinsertBoundedOrderState(t *testing.T) {
	const capacity = 8
	ring := newExpertLRURing(int64(capacity * 100))

	for i := 0; i < capacity; i++ {
		ring.insert(expertResidencyKey{layer: 0, expert: i}, ExpertDescriptor{
			Layer:  0,
			Expert: i,
			Bytes:  100,
		})
	}

	hotKey := expertResidencyKey{layer: 0, expert: 0}
	for iter := 0; iter < 5000; iter++ {
		evicted := ring.insert(hotKey, ExpertDescriptor{
			Layer:  0,
			Expert: 0,
			Bytes:  100,
		})
		if len(evicted) != 0 {
			t.Fatalf("iter %d: unexpected eviction %v", iter, evicted)
		}
	}

	if ring.len() != capacity {
		t.Fatalf("ring.len()=%d, want %d", ring.len(), capacity)
	}
	if len(ring.nodes) > capacity {
		t.Fatalf("len(ring.nodes)=%d exceeds capacity=%d", len(ring.nodes), capacity)
	}
	if len(ring.free) > capacity {
		t.Fatalf("len(ring.free)=%d exceeds capacity=%d", len(ring.free), capacity)
	}

	evicted := ring.insert(expertResidencyKey{layer: 0, expert: capacity}, ExpertDescriptor{
		Layer:  0,
		Expert: capacity,
		Bytes:  100,
	})
	if len(evicted) != 1 || evicted[0] != (expertResidencyKey{layer: 0, expert: 1}) {
		t.Fatalf("evicted=%v, want [(0,1)]", evicted)
	}
}

func TestExpertLRURingParityAndOrder(t *testing.T) {
	ring := newExpertLRURing(300)
	k1 := expertResidencyKey{layer: 1, expert: 1}
	k2 := expertResidencyKey{layer: 1, expert: 2}
	k3 := expertResidencyKey{layer: 1, expert: 3}
	k4 := expertResidencyKey{layer: 1, expert: 4}

	if _, ok := ring.evictsOnInsert(100); ok {
		t.Fatal("empty ring should not report eviction")
	}

	ring.insert(k1, ExpertDescriptor{Layer: 1, Expert: 1, Bytes: 100})
	ring.insert(k2, ExpertDescriptor{Layer: 1, Expert: 2, Bytes: 100})
	ring.insert(k3, ExpertDescriptor{Layer: 1, Expert: 3, Bytes: 100})

	if v, ok := ring.evictsOnInsert(100); !ok || v != k1 {
		t.Fatalf("evictsOnInsert=(%v,%v), want (%v,true)", v, ok, k1)
	}

	if d, ok := ring.touch(k1); !ok || d.Expert != 1 {
		t.Fatalf("touch(k1)=(%v,%v), want expert 1", d, ok)
	}

	if v, ok := ring.evictsOnInsert(100); !ok || v != k2 {
		t.Fatalf("evictsOnInsert after touch(k1)=(%v,%v), want (%v,true)", v, ok, k2)
	}

	if d, ok := ring.get(k2); !ok || d.Expert != 2 {
		t.Fatalf("get(k2)=(%v,%v), want expert 2", d, ok)
	}

	if v, ok := ring.evictsOnInsert(100); !ok || v != k2 {
		t.Fatalf("get(k2) should not change recency: got (%v,%v), want (%v,true)", v, ok, k2)
	}

	if d, ok := ring.remove(k2); !ok || d.Expert != 2 {
		t.Fatalf("remove(k2)=(%v,%v), want expert 2", d, ok)
	}
	if ring.has(k2) || ring.len() != 2 || ring.used != 200 {
		t.Fatalf("after remove(k2): has=%v len=%d used=%d", ring.has(k2), ring.len(), ring.used)
	}

	ring.insert(k2, ExpertDescriptor{Layer: 1, Expert: 2, Bytes: 100})
	ev := ring.insert(k4, ExpertDescriptor{Layer: 1, Expert: 4, Bytes: 100})
	if len(ev) != 1 || ev[0] != k3 {
		t.Fatalf("evicted=%v, want [%v]", ev, k3)
	}

	ev = ring.insert(k1, ExpertDescriptor{Layer: 1, Expert: 1, Bytes: 250})
	if len(ev) != 2 || ev[0] != k2 || ev[1] != k4 {
		t.Fatalf("evicted on resize=%v, want [%v %v]", ev, k2, k4)
	}
	if ring.len() != 1 || ring.used != 250 {
		t.Fatalf("after resize: len=%d used=%d, want 1, 250", ring.len(), ring.used)
	}
}

func TestSlidingWindowEnforceHeadroomParity(t *testing.T) {
	sw := NewSlidingWindow(NewCompactor(CompactorConfig{WindowSizeK: 2}))
	sw.AddPrefixSystem([]byte("system prompt"))
	for turn := 1; turn <= 10; turn++ {
		payload := make([]byte, 200)
		for i := range payload {
			payload[i] = byte('a' + (turn % 26))
		}
		sw.AddToolResult(turn, fmt.Sprintf("tool_%d", turn), payload)
	}
	sw.AddUserTurn(11, []byte("latest user"))
	sw.AddAssistantTurn(12, []byte("latest assistant"))

	before := sw.TotalTokens()
	_, report, err := sw.EnforceHeadroom(before/2, DefaultHeadroomPolicy())
	if err != nil {
		t.Fatalf("EnforceHeadroom: %v", err)
	}
	if report.TombstonesCreated == 0 {
		t.Fatalf("expected tombstones created > 0, got %+v", report)
	}
	if report.AfterTokens >= report.BeforeTokens {
		t.Fatalf("expected AfterTokens < BeforeTokens, got %d >= %d", report.AfterTokens, report.BeforeTokens)
	}
	if report.TokensReclaimed != report.BeforeTokens-report.AfterTokens {
		t.Fatalf("TokensReclaimed=%d != %d-%d", report.TokensReclaimed, report.BeforeTokens, report.AfterTokens)
	}
}

func BenchmarkExpertLRURingTouchScaling(b *testing.B) {
	for _, n := range []int{16, 128, 1024} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			ring := newExpertLRURing(int64(n * 100))
			keys := make([]expertResidencyKey, n)
			for i := 0; i < n; i++ {
				keys[i] = expertResidencyKey{layer: 0, expert: i}
				ring.insert(keys[i], ExpertDescriptor{Layer: 0, Expert: i, Bytes: 100})
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				ring.touch(keys[i%n])
			}
		})
	}
}

func BenchmarkExpertLRURingInsertEvictScaling(b *testing.B) {
	for _, n := range []int{16, 128, 1024} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			ring := newExpertLRURing(int64(n * 100))
			for i := 0; i < n; i++ {
				ring.insert(expertResidencyKey{layer: 0, expert: i}, ExpertDescriptor{Layer: 0, Expert: i, Bytes: 100})
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				k := expertResidencyKey{layer: 1, expert: i}
				ring.insert(k, ExpertDescriptor{Layer: 1, Expert: i, Bytes: 100})
			}
		})
	}
}

func BenchmarkExpertLRURingReinsertSameKeyScaling(b *testing.B) {
	for _, n := range []int{16, 128, 1024} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			ring := newExpertLRURing(int64(n * 100))
			for i := 0; i < n; i++ {
				ring.insert(expertResidencyKey{layer: 0, expert: i}, ExpertDescriptor{Layer: 0, Expert: i, Bytes: 100})
			}
			hot := expertResidencyKey{layer: 0, expert: 0}
			desc := ExpertDescriptor{Layer: 0, Expert: 0, Bytes: 100}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				ring.insert(hot, desc)
			}
		})
	}
}

func BenchmarkSlidingWindowEnforceHeadroomScaling(b *testing.B) {
	for _, n := range []int{16, 128, 1024} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			template := make([]TokenPage, 0, n+3)
			template = append(template, TokenPage{
				ID: 1, TurnIndex: 0, Kind: PageKindPrefixSystem, Role: "system",
				Content: []byte("system"), Tokens: 2, Resident: true, Pinned: true,
			})
			payload := make([]byte, 256)
			for i := range payload {
				payload[i] = 'x'
			}
			for i := 0; i < n; i++ {
				cp := append([]byte(nil), payload...)
				template = append(template, TokenPage{
					ID: uint64(i + 2), TurnIndex: i + 1, Kind: PageKindToolResult, Role: "tool",
					ToolName: "read", Content: cp, Tokens: 64, Resident: true,
				})
			}
			template = append(template, TokenPage{
				ID: uint64(n + 2), TurnIndex: n + 1, Kind: PageKindUser, Role: "user",
				Content: []byte("u"), Tokens: 1, Resident: true,
			})
			template = append(template, TokenPage{
				ID: uint64(n + 3), TurnIndex: n + 2, Kind: PageKindAssistant, Role: "assistant",
				Content: []byte("a"), Tokens: 1, Resident: true,
			})
			comp := NewCompactor(CompactorConfig{WindowSizeK: 2})
			policy := DefaultHeadroomPolicy()
			targetCap := n * 32

			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				b.StopTimer()
				pages := make([]TokenPage, len(template))
				for j := range template {
					pages[j] = template[j]
					pages[j].Content = append([]byte(nil), template[j].Content...)
				}
				sw := &SlidingWindow{compactor: comp, freelist: comp.freelist, pages: pages, nextID: uint64(n + 3)}
				b.StartTimer()
				if _, _, err := sw.EnforceHeadroom(targetCap, policy); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
