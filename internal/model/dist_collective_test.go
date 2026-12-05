package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"net"
	"sync"
	"testing"
)

func distAssertExact(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len = %d, want %d", label, len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s [%d] = %v, want %v (not bit-exact vs the in-process collective)", label, i, got[i], want[i])
		}
	}
}

func runGroup(t *testing.T, size int, fn func(g *DistComm) ([]float32, error)) ([][]float32, []error) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	defer ln.Close()
	addr := ln.Addr().String()

	results := make([][]float32, size)
	errs := make([]error, size)
	var wg sync.WaitGroup

	wg.Add(1)
	go func() {
		defer wg.Done()
		g, cerr := Coordinate(ln, size)
		if cerr != nil {
			errs[0] = cerr
			return
		}
		defer g.Close()
		results[0], errs[0] = fn(g)
	}()

	for r := 1; r < size; r++ {
		wg.Add(1)
		go func(rank int) {
			defer wg.Done()
			conn, derr := net.Dial("tcp", addr)
			if derr != nil {
				errs[rank] = derr
				return
			}
			g, jerr := Join(conn, rank, size)
			if jerr != nil {
				conn.Close()
				errs[rank] = jerr
				return
			}
			defer g.Close()
			results[rank], errs[rank] = fn(g)
		}(r)
	}
	wg.Wait()
	return results, errs
}

func runGroupBytes(t *testing.T, size int, fn func(g *DistComm) ([]byte, error)) ([][]byte, []error) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	defer ln.Close()
	addr := ln.Addr().String()

	results := make([][]byte, size)
	errs := make([]error, size)
	var wg sync.WaitGroup

	wg.Add(1)
	go func() {
		defer wg.Done()
		g, cerr := Coordinate(ln, size)
		if cerr != nil {
			errs[0] = cerr
			return
		}
		defer g.Close()
		results[0], errs[0] = fn(g)
	}()

	for r := 1; r < size; r++ {
		wg.Add(1)
		go func(rank int) {
			defer wg.Done()
			conn, derr := net.Dial("tcp", addr)
			if derr != nil {
				errs[rank] = derr
				return
			}
			g, jerr := Join(conn, rank, size)
			if jerr != nil {
				conn.Close()
				errs[rank] = jerr
				return
			}
			defer g.Close()
			results[rank], errs[rank] = fn(g)
		}(r)
	}
	wg.Wait()
	return results, errs
}

func TestDistCommBroadcastFromRootMatches(t *testing.T) {
	for _, size := range []int{1, 2, 3, 5} {
		want := []byte(fmt.Sprintf("nccl-unique-id-fixture-size-%d-01234567890123456789012345678901", size))
		results, errs := runGroupBytes(t, size, func(g *DistComm) ([]byte, error) {
			if g.Rank() == 0 {
				return g.BroadcastFromRoot(want)
			}
			return g.BroadcastFromRoot(nil)
		})
		for r := 0; r < size; r++ {
			if errs[r] != nil {
				t.Fatalf("size=%d rank %d BroadcastFromRoot: %v", size, r, errs[r])
			}
			if string(results[r]) != string(want) {
				t.Fatalf("size=%d rank %d BroadcastFromRoot = %q, want %q", size, r, results[r], want)
			}
		}
	}
}

func TestDistCommFailsClosedBroadcastOpDesync(t *testing.T) {
	const size = 2
	_, errsFloat := (func() ([][]float32, []error) {
		return runGroup(t, size, func(g *DistComm) ([]float32, error) {
			if g.Rank() == 0 {
				return g.AllReduceSum([]float32{1, 2, 3})
			}
			_, err := g.BroadcastFromRoot(nil)
			return nil, err
		})
	})()
	for r := 0; r < size; r++ {
		if errsFloat[r] == nil {
			t.Fatalf("rank %d: broadcast/allreduce op desync should fail closed, got nil error", r)
		}
	}
}

func TestDistCommAllReduceSumMatchesLocal(t *testing.T) {
	rng := rand.New(rand.NewSource(7411))
	for _, size := range []int{1, 2, 3, 5} {
		const n = 17 // a non-round length exercises fdot's tail
		parts := make([][]float32, size)
		for r := range parts {
			parts[r] = bridgeRandVec(rng, n)
		}
		want, err := LocalCollective{}.AllReduceSum(parts)
		if err != nil {
			t.Fatalf("local AllReduceSum size=%d: %v", size, err)
		}
		results, errs := runGroup(t, size, func(g *DistComm) ([]float32, error) {
			return g.AllReduceSum(parts[g.Rank()])
		})
		for r := 0; r < size; r++ {
			if errs[r] != nil {
				t.Fatalf("size=%d rank %d AllReduceSum: %v", size, r, errs[r])
			}
			distAssertExact(t, fmt.Sprintf("AllReduceSum size=%d rank=%d", size, r), results[r], want)
		}
	}
}

func TestDistCommAllGatherMatchesLocal(t *testing.T) {
	rng := rand.New(rand.NewSource(919))
	for _, size := range []int{1, 2, 3, 5} {
		dim := 6*size + 1 // > size and rarely divisible, so shards are uneven
		plan, err := NewTPPlan(dim, size)
		if err != nil {
			t.Fatalf("NewTPPlan(%d,%d): %v", dim, size, err)
		}
		parts := make([][]float32, size)
		for r, s := range plan.Shards {
			parts[r] = bridgeRandVec(rng, s.Width())
		}
		want, err := LocalCollective{}.AllGather(parts, plan)
		if err != nil {
			t.Fatalf("local AllGather size=%d: %v", size, err)
		}
		results, errs := runGroup(t, size, func(g *DistComm) ([]float32, error) {
			return g.AllGather(parts[g.Rank()], plan)
		})
		for r := 0; r < size; r++ {
			if errs[r] != nil {
				t.Fatalf("size=%d rank %d AllGather: %v", size, r, errs[r])
			}
			distAssertExact(t, fmt.Sprintf("AllGather size=%d rank=%d", size, r), results[r], want)
		}
	}
}

func TestDistCommAllReduceEqualsRankOrderSpec(t *testing.T) {
	rng := rand.New(rand.NewSource(13))
	const size, n = 4, 9
	parts := make([][]float32, size)
	for r := range parts {
		parts[r] = bridgeRandVec(rng, n)
	}
	want := sumPartialsRankOrder(parts)
	results, errs := runGroup(t, size, func(g *DistComm) ([]float32, error) {
		return g.AllReduceSum(parts[g.Rank()])
	})
	for r := 0; r < size; r++ {
		if errs[r] != nil {
			t.Fatalf("rank %d AllReduceSum: %v", r, errs[r])
		}
		distAssertExact(t, fmt.Sprintf("rank=%d vs sumPartialsRankOrder", r), results[r], want)
	}
}

func TestDistCommFailsClosedRaggedAllReduce(t *testing.T) {
	const size = 3
	_, errs := runGroup(t, size, func(g *DistComm) ([]float32, error) {
		return g.AllReduceSum(make([]float32, g.Rank()+2)) // lengths 2,3,4 — ragged
	})
	for r := 0; r < size; r++ {
		if errs[r] == nil {
			t.Fatalf("rank %d: ragged AllReduceSum should fail closed, got nil error", r)
		}
	}
}

func TestDistCommFailsClosedMisWidthAllGather(t *testing.T) {
	const size = 3
	plan, err := NewTPPlan(9, size) // shard widths 3,3,3
	if err != nil {
		t.Fatalf("NewTPPlan: %v", err)
	}
	_, errs := runGroup(t, size, func(g *DistComm) ([]float32, error) {
		w := plan.Shards[g.Rank()].Width()
		if g.Rank() == size-1 {
			w++ // last rank sends one element too many
		}
		return g.AllGather(make([]float32, w), plan)
	})
	for r := 0; r < size; r++ {
		if errs[r] == nil {
			t.Fatalf("rank %d: mis-width AllGather should fail closed, got nil error", r)
		}
	}
}

func TestDistCommFailsClosedOpDesync(t *testing.T) {
	const size = 2
	plan, err := NewTPPlan(3, 1)
	if err != nil {
		t.Fatalf("NewTPPlan: %v", err)
	}
	_, errs := runGroup(t, size, func(g *DistComm) ([]float32, error) {
		if g.Rank() == 0 {
			return g.AllReduceSum([]float32{1, 2, 3})
		}
		return g.AllGather([]float32{4, 5, 6}, plan)
	})
	for r := 0; r < size; r++ {
		if errs[r] == nil {
			t.Fatalf("rank %d: op desync should fail closed, got nil error", r)
		}
	}
}

func distAssertBitsEqual(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len = %d, want %d", label, len(got), len(want))
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s [%d]: bits %#x != %#x", label, i, math.Float32bits(got[i]), math.Float32bits(want[i]))
		}
	}
}

func TestDistCommF32CodecPreservesBits(t *testing.T) {
	adversarial := []float32{
		0,
		float32(math.Copysign(0, -1)),    // -0.0
		float32(math.Inf(1)),             // +Inf
		float32(math.Inf(-1)),            // -Inf
		math.MaxFloat32,                  // largest finite
		math.SmallestNonzeroFloat32,      // smallest denormal
		math.Float32frombits(0x7fc00000), // quiet NaN
		math.Float32frombits(0x7fa00000), // NaN, non-canonical payload
		math.Float32frombits(0xffc00001), // negative NaN with payload
	}

	for _, v := range [][]float32{adversarial, {}} {
		got, used, err := decodeF32(encodeF32(v))
		if err != nil {
			t.Fatalf("decodeF32(encodeF32(len=%d)): %v", len(v), err)
		}
		if want := 4 + len(v)*4; used != want {
			t.Fatalf("decodeF32 consumed %d bytes, want %d", used, want)
		}
		distAssertBitsEqual(t, fmt.Sprintf("codec round-trip len=%d", len(v)), got, v)
	}

	plan, err := NewTPPlan(len(adversarial), 2)
	if err != nil {
		t.Fatalf("NewTPPlan: %v", err)
	}
	w0 := plan.Shards[0].Width()
	parts := [][]float32{adversarial[:w0], adversarial[w0:]}
	want, err := LocalCollective{}.AllGather(parts, plan)
	if err != nil {
		t.Fatalf("local AllGather: %v", err)
	}
	results, errs := runGroup(t, 2, func(g *DistComm) ([]float32, error) {
		return g.AllGather(parts[g.Rank()], plan)
	})
	for r := 0; r < 2; r++ {
		if errs[r] != nil {
			t.Fatalf("rank %d AllGather adversarial: %v", r, errs[r])
		}
		distAssertBitsEqual(t, fmt.Sprintf("AllGather adversarial rank=%d", r), results[r], want)
	}
}

func TestDistCommConstructionFailsClosed(t *testing.T) {
	if _, err := Coordinate(nil, 0); err == nil {
		t.Fatal("Coordinate(size=0) should fail closed")
	}
	c1, c2 := net.Pipe()
	defer c1.Close()
	defer c2.Close()
	for _, tc := range []struct {
		name       string
		rank, size int
		conn       net.Conn
	}{
		{"rank 0 is the coordinator", 0, 2, c1},
		{"size 1 has no workers", 1, 1, c1},
		{"rank >= size", 3, 2, c1},
		{"nil connection", 1, 2, nil},
	} {
		if _, err := Join(tc.conn, tc.rank, tc.size); err == nil {
			t.Fatalf("Join(%s) should fail closed", tc.name)
		}
	}
}

func TestDistCommCoordinateRejectsBadAnnounce(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	defer ln.Close()
	go func() {
		conn, derr := net.Dial("tcp", ln.Addr().String())
		if derr != nil {
			return
		}
		defer conn.Close()
		var hb [4]byte
		binary.LittleEndian.PutUint32(hb[:], 5) // out of range for a size-2 group
		conn.Write(hb[:])
		readFrame(conn) // block until the coordinator closes us
	}()
	if _, err := Coordinate(ln, 2); err == nil {
		t.Fatal("Coordinate should reject an out-of-range announced rank")
	}
}
