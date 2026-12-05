package model

import (
	"math"
	"os"
	"sync"
)

func attnDecodeBatch(attnOut, Q []float32, caches []*KVCache, l, B, nH, hd, w, grp, W int, scale float32, scoreDot func(a, b []float32) float32, scoreDot3 func(a, b, c, x []float32) (float32, float32, float32), scoreScratch [][]float32, obs AttnObserver) [][]float32 {
	nKV := nH / grp
	units := B * nKV
	maxPos := 0
	for b := 0; b < B; b++ {
		if n := caches[b].kvLen(l); n > maxPos {
			maxPos = n
		}
	}
	useSaxpy3SIMD := B >= attnSaxpy3SIMDMinBatch
	nw := currentWorkerCount()
	if nw > units {
		nw = units
	}
	if nw <= 0 {
		return scoreScratch
	}
	scoreScratch = grow2D(scoreScratch, nw*grp, maxPos)
	work := func(wkr, nw int) {
		for u := wkr; u < units; u += nw {
			b := u / nKV
			kvh := u % nKV
			c := caches[b]
			Kl, Vl := c.attentionRows(l)
			nPos := c.kvLen(l)
			j0 := windowLoContig(nPos, nPos-1, W)
			visible := nPos - j0
			if attnGQAFuse && grp == 3 && scoreDot3 != nil {
				h0 := kvh * grp
				q0, q1, q2 := packedHead3(Q, b, nH*hd, h0, hd)
				sc0, sc1, sc2 := scoreScratchHead3(scoreScratch, wkr, grp, visible)
				fillSoftmaxAttentionScores3(sc0, sc1, sc2, q0, q1, q2, Kl, j0, nPos, w, kvh, hd, scale, scoreDot3)
				if obs != nil { // #852: query is the just-appended row at abs pos nPos-1
					emitAttnRow(obs, l, nPos-1, h0+0, j0, sc0)
					emitAttnRow(obs, l, nPos-1, h0+1, j0, sc1)
					emitAttnRow(obs, l, nPos-1, h0+2, j0, sc2)
				}
			} else {
				for g := 0; g < grp; g++ {
					h := kvh*grp + g
					qh := packedHead(Q, b, nH*hd, h, hd)
					sc := scoreScratchHead(scoreScratch, wkr, grp, g, visible)
					fillSoftmaxAttentionScores(sc, qh, Kl, j0, nPos, w, kvh, hd, scale, scoreDot)
					if obs != nil { // #852: query is the just-appended row at abs pos nPos-1
						emitAttnRow(obs, l, nPos-1, h, j0, sc)
					}
				}
			}
			zeroPackedHeads(attnOut, b, nH*hd, kvh*grp, grp, hd)
			if grp == 3 {
				h0 := kvh * grp
				sc0, sc1, sc2 := scoreScratchHead3(scoreScratch, wkr, grp, visible)
				accumulatePackedAttentionValues3(attnOut, b, nH*hd, h0, hd, Vl, sc0, sc1, sc2, j0, nPos, w, kvh,
					useSaxpy3SIMD && visible >= attnSaxpy3SIMDMinPos)
				continue
			}
			accumulateAttentionGroup(attnOut, b, nH*hd, kvh*grp, grp, hd, Vl, scoreScratch, wkr*grp, j0, nPos, w, kvh)
		}
	}

	if nw <= 1 {
		work(0, 1)
		return scoreScratch
	}
	parFor(nw, nw, func(lo, hi int) {
		for k := lo; k < hi; k++ {
			work(k, nw)
		}
	})
	return scoreScratch
}

func attnPrefillMultiInto(attnOut, Q []float32, caches []*KVCache, baseB []int, layer, P, nH, hd, w, grp, W int, scale float32, scoreDot func(a, b []float32) float32, scoreScratch [][]float32) [][]float32 {
	return attnPrefillMultiReadMode(attnOut, Q, caches, baseB, layer, P, nH, hd, w, grp, W, scale, scoreDot, scoreScratch, false)
}

func attnPrefillMultiBuiltinInto(attnOut, Q []float32, caches []*KVCache, baseB []int, layer, P, nH, hd, w, grp, W int, scale float32, scoreScratch [][]float32) [][]float32 {
	return attnPrefillMultiReadMode(attnOut, Q, caches, baseB, layer, P, nH, hd, w, grp, W, scale, dot, scoreScratch, true)
}

func attnPrefillMultiReadMode(attnOut, Q []float32, caches []*KVCache, baseB []int, layer, P, nH, hd, w, grp, W int, scale float32, scoreDot func(a, b []float32) float32, scoreScratch [][]float32, reuseBuiltinKV bool) [][]float32 {
	B := len(caches)
	units := B * P * nH
	maxPos := 0
	for b := 0; b < B; b++ {
		if n := baseB[b] + P; n > maxPos {
			maxPos = n
		}
	}
	nw := currentWorkerCount()
	if nw > units {
		nw = units
	}
	if nw <= 0 {
		return scoreScratch
	}
	scoreScratch = grow2D(scoreScratch, nw, maxPos)

	work := func(wkr, nw int) {
		scores := scoreScratch[wkr][:maxPos]
		lastBatch := -1
		var Kl, Vl []float32
		for u := wkr; u < units; u += nw {
			row := u / nH
			h := u % nH
			b := row / P
			t := row % P
			c := caches[b]
			if !reuseBuiltinKV || lastBatch != b {
				Kl, Vl = nil, nil
				Kl, Vl = c.attentionRows(layer)
				lastBatch = b
			}
			nPos := baseB[b] + t + 1
			j0 := windowLoContig(nPos, baseB[b]+t, W)
			kvh := h / grp
			qh := packedHead(Q, row, nH*hd, h, hd)
			sc := scores[:nPos-j0]
			fillAttentionScores(sc, qh, Kl, j0, nPos, w, kvh, hd, scale, scoreDot)
			softmaxInPlace(sc)
			out := packedHead(attnOut, row, nH*hd, h, hd)
			accumulateAttentionValues(out, Vl, sc, j0, nPos, w, kvh, hd)
		}
	}

	if nw == 1 {
		work(0, 1)
		return scoreScratch
	}
	var wg sync.WaitGroup
	for k := 0; k < nw; k++ {
		wg.Add(1)
		go func(k int) {
			defer wg.Done()
			work(k, nw)
		}(k)
	}
	wg.Wait()
	return scoreScratch
}

func attnPrefillMultiGQAInto(attnOut, Q []float32, caches []*KVCache, baseB []int, layer, P, nH, hd, w, grp, W int, scale float32, scoreDot func(a, b []float32) float32, scoreDot3 func(a, b, c, x []float32) (float32, float32, float32), scoreScratch [][]float32) [][]float32 {
	return attnPrefillMultiGQAReadMode(attnOut, Q, caches, baseB, layer, P, nH, hd, w, grp, W, scale, scoreDot, scoreDot3, scoreScratch, false, nil, nil)
}

func attnPrefillMultiGQABuiltinInto(attnOut, Q []float32, caches []*KVCache, baseB []int, layer, P, nH, hd, w, grp, W int, scale float32, scoreScratch [][]float32) [][]float32 {
	return attnPrefillMultiGQALoanedInto(attnOut, Q, nil, nil, caches, baseB, layer, P, nH, hd, w, grp, W, scale, scoreScratch)
}

func attnPrefillMultiGQALoanedInto(attnOut, Q, keyLoan, valueLoan []float32, caches []*KVCache, baseB []int, layer, P, nH, hd, w, grp, W int, scale float32, scoreScratch [][]float32) [][]float32 {
	scoreDot3 := fdot3scalar
	if attnFdot3SIMD && len(caches) >= attnFdot3SIMDMinBatch {
		scoreDot3 = fdot3SIMD
	}
	if !prepareRectPrefillKVLoan(keyLoan, valueLoan, caches, baseB, layer, P, w) {
		keyLoan, valueLoan = nil, nil
	}
	return attnPrefillMultiGQAReadMode(attnOut, Q, caches, baseB, layer, P, nH, hd, w, grp, W, scale, fdot, scoreDot3, scoreScratch, true, keyLoan, valueLoan)
}

func prepareRectPrefillKVLoan(keys, values []float32, caches []*KVCache, baseB []int, layer, P, w int) bool {
	B := len(caches)
	if B == 0 || len(baseB) != B || layer < 0 || P <= 0 || w <= 0 ||
		B > len(keys)/P/w || B > len(values)/P/w {
		return false
	}
	rowElements := P * w // B*P*w is bounded by both admitted loan lengths.
	groups := rowElements / kvQ8_0GroupSize
	if rowElements%kvQ8_0GroupSize != 0 {
		groups++
	}
	hasQ8 := false
	for b, c := range caches {
		if c == nil || baseB[b] != 0 || c.kvStride() != w {
			return false
		}
		if c.quantized() {
			if layer >= len(c.kQ8) || layer >= len(c.vQ8) {
				return false
			}
			for _, rows := range [2]*kvPackedRow{&c.kQ8[layer], &c.vQ8[layer]} {
				if rows.width != w || len(rows.codes) != rowElements || len(rows.scales) < groups {
					return false
				}
			}
			hasQ8 = true
		} else if layer >= len(c.K) || layer >= len(c.V) || len(c.K[layer]) != rowElements || len(c.V[layer]) != rowElements {
			return false
		}
	}
	if !hasQ8 {
		return false
	}
	work := B * rowElements
	maxInt := int(^uint(0) >> 1)
	if work > maxInt/2 {
		work = maxInt
	} else {
		work *= 2 // Scheduling estimate only: one K and one V row.
	}
	parForRange(B*P, work, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			c, pos := caches[row/P], row%P
			c.decodeRowInto(layer, pos, true, keys[row*w:(row+1)*w])
			c.decodeRowInto(layer, pos, false, values[row*w:(row+1)*w])
		}
	})
	return true
}

func attnPrefillMultiGQAReadMode(attnOut, Q []float32, caches []*KVCache, baseB []int, layer, P, nH, hd, w, grp, W int, scale float32, scoreDot func(a, b []float32) float32, scoreDot3 func(a, b, c, x []float32) (float32, float32, float32), scoreScratch [][]float32, reuseBuiltinKV bool, preparedK, preparedV []float32) [][]float32 {
	B := len(caches)
	nKV := nH / grp
	units := B * P * nKV
	maxPos := 0
	for b := 0; b < B; b++ {
		if n := baseB[b] + P; n > maxPos {
			maxPos = n
		}
	}
	nw := currentWorkerCount()
	if nw > units {
		nw = units
	}
	if nw <= 0 {
		return scoreScratch
	}
	scoreScratch = grow2D(scoreScratch, nw*grp, maxPos)
	useSaxpy3SIMD := B >= attnSaxpy3SIMDMinBatch

	work := func(wkr, nw int) {
		lastBatch := -1
		var Kl, Vl []float32
		for u := wkr; u < units; u += nw {
			row := u / nKV
			kvh := u % nKV
			b := row / P
			t := row % P
			c := caches[b]
			if preparedK != nil {
				start, end := b*P*w, (b+1)*P*w
				Kl, Vl = preparedK[start:end:end], preparedV[start:end:end]
			} else if !reuseBuiltinKV || lastBatch != b {
				Kl, Vl = nil, nil
				Kl, Vl = c.attentionRows(layer)
				lastBatch = b
			}
			nPos := baseB[b] + t + 1
			j0 := windowLoContig(nPos, baseB[b]+t, W)
			span := nPos - j0
			if attnGQAFuse && grp == 3 && scoreDot3 != nil {
				h0 := kvh * grp
				q0, q1, q2 := packedHead3(Q, row, nH*hd, h0, hd)
				sc0, sc1, sc2 := scoreScratchHead3(scoreScratch, wkr, grp, span)
				fillSoftmaxAttentionScores3(sc0, sc1, sc2, q0, q1, q2, Kl, j0, nPos, w, kvh, hd, scale, scoreDot3)
			} else {
				for g := 0; g < grp; g++ {
					h := kvh*grp + g
					qh := packedHead(Q, row, nH*hd, h, hd)
					sc := scoreScratchHead(scoreScratch, wkr, grp, g, span)
					fillSoftmaxAttentionScores(sc, qh, Kl, j0, nPos, w, kvh, hd, scale, scoreDot)
				}
			}
			if grp == 3 {
				h0 := kvh * grp
				sc0, sc1, sc2 := scoreScratchHead3(scoreScratch, wkr, grp, span)
				accumulatePackedAttentionValues3(attnOut, row, nH*hd, h0, hd, Vl, sc0, sc1, sc2, j0, nPos, w, kvh,
					useSaxpy3SIMD && span >= attnSaxpy3SIMDMinPos)
				continue
			}
			accumulateAttentionGroup(attnOut, row, nH*hd, kvh*grp, grp, hd, Vl, scoreScratch, wkr*grp, j0, nPos, w, kvh)
		}
	}

	if nw == 1 {
		work(0, 1)
		return scoreScratch
	}
	var wg sync.WaitGroup
	for k := 0; k < nw; k++ {
		wg.Add(1)
		go func(k int) {
			defer wg.Done()
			work(k, nw)
		}(k)
	}
	wg.Wait()
	return scoreScratch
}

var decodeSplitKEnabled = initDecodeSplitK()

func initDecodeSplitK() bool {
	switch os.Getenv("FAK_DECODE_SPLITK") {
	case "0", "false", "False", "FALSE", "off", "OFF":
		return false
	default:
		return true
	}
}

var decodeSplitKMinPos = envIntMin("FAK_DECODE_SPLITK_MINPOS", 1, 256)

var decodeSplitKMinChunk = envIntMin("FAK_DECODE_SPLITK_MINCHUNK", 8, 64)

const decodeSplitKOversub = 4

type decodeKVRows struct {
	c      *KVCache
	l      int
	w, hd  int
	q8     bool
	kf, vf []float32
}

func newDecodeKVRows(c *KVCache, l, w, hd int) decodeKVRows {
	r := decodeKVRows{c: c, l: l, w: w, hd: hd, q8: c.quantized()}
	if !r.q8 {
		r.kf, r.vf = c.K[l], c.V[l]
	}
	return r
}

func (r decodeKVRows) head(j, kvh int, k bool, dst []float32) []float32 {
	if !r.q8 {
		src := r.vf
		if k {
			src = r.kf
		}
		off := j*r.w + kvh*r.hd
		return src[off : off+r.hd]
	}
	rows := &r.c.vQ8[r.l]
	if k {
		rows = &r.c.kQ8[r.l]
	}
	rows.decodeRangeInto(dst, j, kvh*r.hd, r.hd)
	return dst[:r.hd]
}

// decodeAttnStepArgs is the per-layer shape and score policy of one decode attend.
type decodeAttnStepArgs struct {
	l, lo, nPos, qpos int
	nH, hd, grp       int
	scale, softcap    float32
	cfg               *Config
	sinks             []float32
	obs               AttnObserver
	nw                int
}

// splitKDecodeScratch is attnDecodeStep's reusable per-session scratch.
type splitKDecodeScratch struct {
	part    []float32 // [unit][g][hd] unnormalized partial outputs (split-K only)
	mx, sum []float32 // [unit][g] chunk max / exp-sum (split-K only)
	rows    []float32 // [unit][2*hd] q8 dequant rows (K then V)
}

func attnDecodeStep(attnOut, q, scores []float32, rows decodeKVRows, a decodeAttnStepArgs, sc *splitKDecodeScratch) []float32 {
	nKV := a.nH / a.grp
	span := a.nPos - a.lo
	if span <= 0 || nKV <= 0 {
		return scores
	}
	nw := a.nw
	if nw < 1 || a.obs != nil || a.nH*span*a.hd < parThreshold {
		nw = 1
	}
	if decodeSplitKEnabled && nw > 1 && a.obs == nil && !a.cfg.Alibi && span >= decodeSplitKMinPos {
		chunksPerHead := (nw*decodeSplitKOversub + nKV - 1) / nKV
		chunk := (span + chunksPerHead - 1) / chunksPerHead
		if chunk < decodeSplitKMinChunk {
			chunk = decodeSplitKMinChunk
		}
		if nChunks := (span + chunk - 1) / chunk; nChunks > 1 {
			return attnDecodeSplitK(attnOut, q, scores, rows, a, sc, nw, chunk, nChunks)
		}
	}
	return attnDecodeExact(attnOut, q, scores, rows, a, sc, nw)
}

func attnDecodeExact(attnOut, q, scores []float32, rows decodeKVRows, a decodeAttnStepArgs, sc *splitKDecodeScratch, nw int) []float32 {
	nKV, grp, hd := a.nH/a.grp, a.grp, a.hd
	span := a.nPos - a.lo
	scores = grow(scores, nKV*grp*span)
	if rows.q8 {
		sc.rows = grow(sc.rows, nKV*2*hd)
	}
	unit := func(kvh int) {
		var kbuf, vbuf []float32
		if rows.q8 {
			kbuf = sc.rows[kvh*2*hd : kvh*2*hd+hd]
			vbuf = sc.rows[kvh*2*hd+hd : (kvh+1)*2*hd]
		}
		base := kvh * grp * span
		for j := a.lo; j < a.nPos; j++ {
			kh := rows.head(j, kvh, true, kbuf)
			for g := 0; g < grp; g++ {
				h := kvh*grp + g
				scores[base+g*span+j-a.lo] = dot(q[h*hd:(h+1)*hd], kh)*a.scale + a.cfg.alibiScoreBias(h, j, a.nPos)
			}
		}
		for g := 0; g < grp; g++ {
			h := kvh*grp + g
			s := scores[base+g*span : base+(g+1)*span]
			softcapInPlace(s, a.softcap)
			softmaxWithSink(s, a.sinks, h)
			if a.obs != nil { // #852: emit the post-softmax row (copy-out, math untouched)
				emitAttnRow(a.obs, a.l, a.qpos, h, a.lo, s)
			}
		}
		for j := a.lo; j < a.nPos; j++ {
			vh := rows.head(j, kvh, false, vbuf)
			for g := 0; g < grp; g++ {
				h := kvh*grp + g
				saxpy(attnOut[h*hd:(h+1)*hd], vh, scores[base+g*span+j-a.lo])
			}
		}
	}
	runDecodeUnits(nKV, nw, unit)
	return scores
}

func attnDecodeSplitK(attnOut, q, scores []float32, rows decodeKVRows, a decodeAttnStepArgs, sc *splitKDecodeScratch, nw, chunk, nChunks int) []float32 {
	nKV, grp, hd := a.nH/a.grp, a.grp, a.hd
	units := nKV * nChunks
	scores = grow(scores, units*grp*chunk)
	sc.part = grow(sc.part, units*grp*hd)
	sc.mx = grow(sc.mx, units*grp)
	sc.sum = grow(sc.sum, units*grp)
	if rows.q8 {
		sc.rows = grow(sc.rows, units*2*hd)
	}
	unit := func(u int) {
		kvh, c := u/nChunks, u%nChunks
		j0 := a.lo + c*chunk
		j1 := j0 + chunk
		if j1 > a.nPos {
			j1 = a.nPos
		}
		n := j1 - j0
		var kbuf, vbuf []float32
		if rows.q8 {
			kbuf = sc.rows[u*2*hd : u*2*hd+hd]
			vbuf = sc.rows[u*2*hd+hd : (u+1)*2*hd]
		}
		base := u * grp * chunk
		for j := j0; j < j1; j++ {
			kh := rows.head(j, kvh, true, kbuf)
			for g := 0; g < grp; g++ {
				h := kvh*grp + g
				scores[base+g*chunk+j-j0] = fdot(q[h*hd:(h+1)*hd], kh) * a.scale
			}
		}
		for g := 0; g < grp; g++ {
			s := scores[base+g*chunk : base+g*chunk+n]
			softcapInPlace(s, a.softcap)
			mx := s[0]
			for _, v := range s {
				if v > mx {
					mx = v
				}
			}
			var sum float32
			for i, v := range s {
				e := float32(math.Exp(float64(v - mx)))
				s[i] = e
				sum += e
			}
			sc.mx[u*grp+g], sc.sum[u*grp+g] = mx, sum
			clear(sc.part[(u*grp+g)*hd : (u*grp+g+1)*hd])
		}
		for j := j0; j < j1; j++ {
			vh := rows.head(j, kvh, false, vbuf)
			g := 0
			for ; g+3 <= grp; g += 3 {
				saxpy3scalar(
					sc.part[(u*grp+g)*hd:(u*grp+g+1)*hd],
					sc.part[(u*grp+g+1)*hd:(u*grp+g+2)*hd],
					sc.part[(u*grp+g+2)*hd:(u*grp+g+3)*hd],
					vh,
					scores[base+g*chunk+j-j0],
					scores[base+(g+1)*chunk+j-j0],
					scores[base+(g+2)*chunk+j-j0])
			}
			for ; g < grp; g++ {
				saxpy(sc.part[(u*grp+g)*hd:(u*grp+g+1)*hd], vh, scores[base+g*chunk+j-j0])
			}
		}
	}
	runDecodeUnits(units, nw, unit)

	for h := 0; h < a.nH; h++ {
		kvh, g := h/grp, h%grp
		mxAll := float32(math.Inf(-1))
		sink, hasSink := sinkFor(a.sinks, h)
		if hasSink {
			mxAll = sink
		}
		for c := 0; c < nChunks; c++ {
			if m := sc.mx[(kvh*nChunks+c)*grp+g]; m > mxAll {
				mxAll = m
			}
		}
		var den float32
		if hasSink {
			den = float32(math.Exp(float64(sink - mxAll)))
		}
		for c := 0; c < nChunks; c++ {
			i := (kvh*nChunks+c)*grp + g
			den += float32(math.Exp(float64(sc.mx[i]-mxAll))) * sc.sum[i]
		}
		out := attnOut[h*hd : (h+1)*hd]
		for c := 0; c < nChunks; c++ {
			i := (kvh*nChunks+c)*grp + g
			wc := float32(math.Exp(float64(sc.mx[i]-mxAll))) / den
			saxpy(out, sc.part[i*hd:(i+1)*hd], wc)
		}
	}
	return scores
}

// runDecodeUnits runs unit(0..n-1) once each, across up to nw parFor workers.
func runDecodeUnits(n, nw int, unit func(int)) {
	body := func(lo, hi int) {
		for u := lo; u < hi; u++ {
			unit(u)
		}
	}
	if nw <= 1 || n <= 1 {
		body(0, n)
		return
	}
	parFor(n, nw, body)
}

func sinkFor(sinks []float32, h int) (float32, bool) {
	if h < 0 || h >= len(sinks) {
		return 0, false
	}
	return sinks[h], true
}

func softmaxWithSink(s, sinks []float32, h int) {
	if sink, ok := sinkFor(sinks, h); ok {
		softmaxDropSinkInPlace(s, sink)
		return
	}
	softmaxInPlace(s)
}
