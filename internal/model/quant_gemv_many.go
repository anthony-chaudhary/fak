package model

type qMatTarget struct {
	qt  *q8Tensor
	dst []float32
}

func qMatRowsIntoMany(qv q8Vec, targets ...qMatTarget) {
	total := 0
	for _, tg := range targets {
		total += tg.qt.out
	}
	if total == 0 {
		return
	}
	body := func(lo, hi int) {
		base := 0
		for _, tg := range targets {
			end := base + tg.qt.out
			a, b := lo, hi
			if a < base {
				a = base
			}
			if b > end {
				b = end
			}
			if a < b {
				qMatRowsRange(tg.qt, qv, tg.dst[:tg.qt.out], a-base, b-base)
			}
			base = end
		}
	}
	workers := q8DecodeWorkers()
	if workers <= 1 || total*targets[0].qt.in < parThreshold {
		body(0, total)
		return
	}
	parFor(total, workers, body)
}
