//go:build cuda && cgo

package compute

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

// fak-test:runtime integration est=2s lane=optin
func TestCUDAInk2CertifiedQ5Rescore(t *testing.T) {
	cb, ok := Pick("cuda").(*cudaBackend)
	if !ok {
		t.Fatal("CUDA backend required")
	}
	const in, vocab, active, rows, stride = 2304, 48, 37, 8, 48
	const offset = 4
	const rowBytes = (in / 256) * 176
	rng := rand.New(rand.NewSource(248))
	rawW := make([]byte, vocab*rowBytes)
	if _, err := rng.Read(rawW); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < len(rawW); i += 176 {
		binary.LittleEndian.PutUint16(rawW[i:], 0x3800)
		binary.LittleEndian.PutUint16(rawW[i+2:], 0x2801)
	}
	// Token 9 has the same codes as token 10 with half the scale.
	copy(rawW[10*rowBytes:11*rowBytes], rawW[9*rowBytes:10*rowBytes])
	for i := 9 * rowBytes; i < 10*rowBytes; i += 176 {
		binary.LittleEndian.PutUint16(rawW[i:], 0x3400)
		binary.LittleEndian.PutUint16(rawW[i+2:], 0)
		binary.LittleEndian.PutUint16(rawW[i+rowBytes+2:], 0)
	}
	weight := cb.Upload(NewQ5K(Default(), []int{vocab, in}, rawW), Q5_K)
	defer cb.Free(weight)
	if weight.Buf() == nil {
		t.Fatal("failed to upload packed weights")
	}

	alloc := func(n int) Tensor {
		t.Helper()
		b, err := cb.Ink2Alloc(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { cb.Free(b) })
		return b
	}
	write := func(b Ink2Ref, values []float32) {
		t.Helper()
		if err := cb.Ink2Write(b, values); err != nil {
			t.Fatal(err)
		}
	}
	read := func(b Ink2Ref, n int) []float32 {
		t.Helper()
		values, err := cb.Ink2Read(b, n)
		if err != nil {
			t.Fatal(err)
		}
		return values
	}
	ints := func(b Ink2Ref, n int) []int32 {
		t.Helper()
		values, err := cb.Ink2ReadInts(b, n)
		if err != nil {
			t.Fatal(err)
		}
		return values
	}
	x, dense, ids, counts, winners, raw := alloc(offset+rows*in), alloc(rows*vocab), alloc(offset+rows*stride),
		alloc(offset+rows), alloc(offset+rows), alloc(offset+rows*stride+1)
	values := make([]float32, rows*in)
	for i := range values {
		switch i / in {
		case 3:
			values[i] = 0
		case 5:
			values[i] = 1
		default:
			values[i] = rng.Float32() - 0.5
		}
	}
	write(Ink2At(x, offset), values)
	start := 0
	for _, n := range []int{1, 2, 5} {
		use, err := cb.Ink2VRows(weight, Ink2At(x, offset+start*in), Ink2At(dense, start*vocab), n)
		if !use || err != nil {
			t.Fatalf("native exact rows %d returned (%v,%v)", n, use, err)
		}
		start += n
	}
	full := read(Ink2At(dense, 0), rows*vocab)
	for _, cap := range []float32{0, 0.25} {
		write(Ink2At(dense, 0), full)
		arg := alloc(rows * 4)
		if err := cb.Ink2BSoftcapArgmax(Ink2At(dense, 0), active, vocab, cap, Ink2At(arg, 0), rows); err != nil {
			t.Fatal(err)
		}
		capped := read(Ink2At(dense, 0), rows*vocab)
		wantOrd := ints(Ink2At(arg, 0), rows*4)
		lists := [rows][]int{
			nil,
			{3},
			{int(wantOrd[8]), 36, 2, 20, 2, 9, 8, 7, 6, 6, 1, 0, 11},
			{35, 4},
			nil,
			{10, 9},
			{3, active},
			nil,
		}
		for i := active - 1; i >= 0; i-- {
			lists[4] = append(lists[4], i)
		}
		table, count := make([]float32, rows*stride), make([]float32, rows)
		for i := range table {
			table[i] = math.Float32frombits(^uint32(0))
		}
		for row, list := range lists {
			count[row] = math.Float32frombits(uint32(len(list)))
			for slot, id := range list {
				table[row*stride+slot] = math.Float32frombits(uint32(id))
			}
		}
		count[7] = math.Float32frombits(stride + 1)
		write(Ink2At(ids, offset), table)
		write(Ink2At(counts, offset), count)
		poison := make([]float32, raw.Numel())
		for i := range poison {
			poison[i] = math.Float32frombits(0x7fc0007f)
		}
		write(Ink2At(raw, 0), poison)
		probe := func(dst Ink2Ref) {
			t.Helper()
			if err := cb.Ink2CertifiedQ5Rescore(weight, Ink2At(x, offset), Ink2At(ids, offset), Ink2At(counts, offset),
				Ink2At(winners, offset), dst, rows, stride, active, cap); err != nil {
				t.Fatal(err)
			}
		}
		probe(Ink2At(raw, offset))
		got := ints(Ink2At(winners, offset), rows)
		rawGot := read(Ink2At(raw, 0), len(poison))
		probe(Ink2Ref{})
		noRaw := ints(Ink2At(winners, offset), rows)
		order := func(f float32) uint32 {
			b := math.Float32bits(f)
			if b&0x80000000 != 0 {
				return ^b
			}
			return b | 0x80000000
		}
		for row, list := range lists {
			chosen := -1
			var best uint32
			for slot, id := range list {
				if id >= active {
					chosen = -1
					break
				}
				expect := full[row*vocab+id]
				actual := rawGot[offset+row*stride+slot]
				if math.Float32bits(expect) != math.Float32bits(actual) {
					t.Fatalf("cap=%g row=%d slot=%d ID=%d raw bits %08x want %08x", cap, row, slot, id, math.Float32bits(actual), math.Float32bits(expect))
				}
				key := order(capped[row*vocab+id])
				if chosen < 0 || key > best || (key == best && id < chosen) {
					chosen, best = id, key
				}
			}
			for slot := len(list); slot < stride; slot++ {
				if math.Float32bits(rawGot[offset+row*stride+slot]) != 0x7fc0007f {
					t.Fatalf("overwrote unused slot row=%d slot=%d", row, slot)
				}
			}
			if got[row] != int32(chosen) || noRaw[row] != got[row] {
				t.Fatalf("cap=%g row=%d got=%d no-raw=%d want=%d", cap, row, got[row], noRaw[row], chosen)
			}
		}
		wantSaturation := int32(9)
		if cap == 0 {
			wantSaturation = 10
		}
		if got[3] != 4 || got[4] != wantOrd[16] || got[5] != wantSaturation ||
			!(full[5*vocab+10] > full[5*vocab+9]) ||
			(cap != 0 && capped[5*vocab+9] != capped[5*vocab+10]) {
			t.Fatalf("expected raw tie, full-head match and softcap tie; cap=%g IDs=%v", cap, got)
		}
		for _, i := range []int{0, offset - 1, len(rawGot) - 1} {
			if math.Float32bits(rawGot[i]) != 0x7fc0007f {
				t.Fatalf("overwrote raw guard %d", i)
			}
		}
	}
}
