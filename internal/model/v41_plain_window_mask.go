package model

func v41PlainWindowKeys(q, w int) []int32 {
	if q < 0 {
		return nil
	}
	lo := 0
	if w > 0 {
		lo = q - w + 1
		if lo < 0 {
			lo = 0
		}
	}
	keys := make([]int32, 0, q-lo+1)
	for i := lo; i <= q; i++ {
		keys = append(keys, int32(i))
	}
	return keys
}

func v41PlainWindowIndexList(keys []int32) []int32 {
	idx := make([]int32, len(keys)+1)
	for i := range keys {
		idx[i] = int32(i)
	}
	idx[len(keys)] = -1
	return idx
}
