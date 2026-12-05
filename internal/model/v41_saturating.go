package model

func v41SatMul(bound int64, vals ...int64) int64 {
	acc := int64(1)
	for _, v := range vals {
		if v == 0 {
			return 0
		}
		if acc > 0 && v > 0 && acc > bound/v {
			return bound
		}
		acc *= v
	}
	return acc
}

func v41SatAdd(bound int64, vals ...int64) int64 {
	acc := int64(0)
	for _, v := range vals {
		if v < 0 || acc > bound-v {
			return bound
		}
		acc += v
	}
	return acc
}
