package model

func q4kDecodeXSum(x []float32, nblk int) []float32 {
	n := nblk * 8
	xsum := make([]float32, n)
	for j := 0; j < n; j++ {
		xs := x[j*32 : j*32+32]
		var s float32
		for i := 0; i < 32; i++ {
			s += xs[i]
		}
		xsum[j] = s
	}
	return xsum
}
