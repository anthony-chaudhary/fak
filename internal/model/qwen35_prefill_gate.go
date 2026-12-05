package model

func qwen35PrefillGateDisjoint(out, gate []float32, rows, width int) {
	if rows <= 0 || width <= 0 || len(out)%width != 0 || len(out)/width != rows || len(gate) != len(out) {
		for i := range out {
			out[i] *= sigmoidf(gate[i])
		}
		return
	}
	parForRange(rows, len(out), func(lo, hi int) {
		for row := lo; row < hi; row++ {
			start := row * width // admitted by the division-first shape check
			for i := start; i < start+width; i++ {
				out[i] *= sigmoidf(gate[i])
			}
		}
	})
}
