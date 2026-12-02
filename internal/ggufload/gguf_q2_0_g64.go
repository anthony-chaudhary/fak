package ggufload

import "sort"

// GGUF type id 42 names two Q2_0 layouts: PrismML's group-128 (34-byte blocks, the
// Bonsai GGUFs this loader first read) and upstream ggml's group-64 (QK2_0 = 64,
// 18-byte blocks, used by the Ora Inkling-2-Mini GGUFs). Both decode y = (code-1)*d;
// only the group differs, and the header does not say which. The tensor directory does:
// each tensor's on-disk extent (next tensor's offset, or the end of the data blob)
// holds whole blocks of exactly one layout.

// retypeQ2_0Group64 retags every type-42 tensor whose extent holds group-64 blocks as
// TensorQ2_0G64. A writer pads each tensor to align bytes, so a group-128 tensor's extent
// is below want128+align; an extent at or past want64 that also clears that bound can
// only be group-64. dataBytes is the tensor-data blob size (<= 0 when unknown). A tensor
// the extent does not decide (the last one with an unknown blob size, or a tiny one
// where the two sizes differ by less than align) follows the file's decided type-42
// tensors, defaulting to group-128.
func retypeQ2_0Group64(tensors []TensorInfo, dataBytes int64, align uint64) {
	order := make([]int, 0, len(tensors))
	for i := range tensors {
		order = append(order, i)
	}
	sort.SliceStable(order, func(a, b int) bool { return tensors[order[a]].Offset < tensors[order[b]].Offset })
	var undecided []int
	g64, g128 := 0, 0
	for k, i := range order {
		t := &tensors[i]
		if t.Type != TensorQ2_0 {
			continue
		}
		elems, err := tensorElems(*t)
		if err != nil || elems%64 != 0 {
			continue
		}
		if elems%128 != 0 {
			t.Type = TensorQ2_0G64
			g64++
			continue
		}
		extent := int64(-1)
		if k+1 < len(order) {
			extent = int64(tensors[order[k+1]].Offset - t.Offset)
		} else if dataBytes > 0 {
			extent = dataBytes - int64(t.Offset)
		}
		want128 := int64(elems / 128 * blockQ2_0Bytes)
		want64 := int64(elems / 64 * blockQ2_0G64Bytes)
		switch {
		case extent < 0:
			undecided = append(undecided, i)
		case extent < want64:
			g128++
		case extent >= want128+int64(align):
			t.Type = TensorQ2_0G64
			g64++
		default:
			undecided = append(undecided, i)
		}
	}
	if g64 > 0 && g128 == 0 {
		for _, i := range undecided {
			tensors[i].Type = TensorQ2_0G64
		}
	}
}

// ggufWireType is the on-disk GGUF type id of t: internal retags map back to the id
// they were read from.
func ggufWireType(t TensorType) TensorType {
	if t == TensorQ2_0G64 {
		return TensorQ2_0
	}
	return t
}
