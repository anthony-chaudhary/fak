package model

func quantizeRowQ8scalar(x []float32, q []int8, d []float32, nblk int) {
	for b := 0; b < nblk; b++ {
		blk := x[b*qBlk : b*qBlk+qBlk]
		var amax float32
		for _, v := range blk {
			a := v
			if a < 0 {
				a = -a
			}
			if a > amax {
				amax = a
			}
		}
		dd := amax / 127
		d[b] = dd
		base := b * qBlk
		if dd == 0 {
			for i := 0; i < qBlk; i++ {
				q[base+i] = 0 // reused buffer: clear, don't leak prior codes
			}
			continue
		}
		inv := float32(1.0) / dd
		for i := 0; i < qBlk; i++ {
			q[base+i] = q8round(blk[i] * inv)
		}
	}
}
