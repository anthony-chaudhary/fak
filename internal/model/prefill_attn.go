package model

import (
	"sync"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

func appendLayerKV(cache *KVCache, layer int, rawKey, key, value []float32) ([]float32, []float32) {
	cache.Kraw[layer] = append(cache.Kraw[layer], rawKey...)
	w := cache.kvStride()
	rows := 0
	if len(key) > 0 && len(value) == len(key) && w > 0 && len(key)%w == 0 {
		rows = len(key) / w
	}
	if rows > 0 {
		cache.appendBatchedKV(layer, key, value, rows, w)
	} else if !cache.quantized() {
		cache.K[layer] = append(cache.K[layer], key...)
		cache.V[layer] = append(cache.V[layer], value...)
	}
	return cache.attentionRows(layer)
}

func preparePrefillAttention(cache *KVCache, layer int, rawKey, key, value []float32, cfg Config, rows, heads, headDim int) (keys, values []float32, window int, output []float32) {
	keys, values = appendLayerKV(cache, layer, rawKey, key, value)
	window = cfg.windowForLayer(layer)
	output = make([]float32, rows*heads*headDim)
	return
}

func attnPrefillInto(attnOut, Q, Kl, Vl []float32, P, base, nH, hd, w, grp, W, layer int, scale, attnCap float32, scoreDot func(a, b []float32) float32, obs AttnObserver) {
	units := P * nH
	maxPos := base + P
	scoreWidth := maxPos - windowLoContig(maxPos, maxPos-1, W)

	work := func(wkr, nw int) {
		scores := make([]float32, scoreWidth) // one scratch per worker, resliced per unit
		for u := wkr; u < units; u += nw {
			t := u / nH
			h := u % nH
			nPos := base + t + 1
			j0 := windowLoContig(nPos, base+t, W)
			kvh := h / grp
			qh := packedHead(Q, t, nH*hd, h, hd)
			sc := scores[:nPos-j0]
			fillAttentionScores(sc, qh, Kl, j0, nPos, w, kvh, hd, scale, scoreDot)
			softcapInPlace(sc, attnCap)
			softmaxInPlace(sc)
			if obs != nil { // #852: prefill token t sits at absolute position base+t
				emitAttnRow(obs, layer, base+t, h, j0, sc)
			}
			out := packedHead(attnOut, t, nH*hd, h, hd)
			accumulateAttentionValues(out, Vl, sc, j0, nPos, w, kvh, hd)
		}
	}

	nw := currentWorkerCount()
	if nw > units {
		nw = units
	}
	if nw <= 1 {
		work(0, 1)
		return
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
}

func attnPrefillGQA3FDotInto(attnOut, Q, Kl, Vl, scratch []float32, P, base, nH, hd, w, grp, W int, scale, attnCap float32, obs AttnObserver) bool {
	if obs != nil || P <= 0 || base < 0 || nH <= 0 || hd <= 0 || grp < 3 || nH%grp != 0 || W == 0 {
		return false
	}
	maxInt := int(^uint(0) >> 1)
	if base > maxInt-P || nH > maxInt/hd || P > maxInt/nH {
		return false
	}
	nKV := nH / grp
	// nKV <= nH, so the head-width guard also bounds nKV*hd.
	if w != nKV*hd {
		return false
	}
	rowWidth := nH * hd
	maxPos := base + P
	if P > len(Q)/rowWidth || P > len(attnOut)/rowWidth || maxPos > len(Kl)/w || maxPos > len(Vl)/w {
		return false
	}
	scoreWidth := maxPos - windowLoContig(maxPos, maxPos-1, W)
	nw := currentWorkerCount()
	if units := P * nH; nw > units {
		nw = units
	}
	chunks := grp / 3
	if grp%3 != 0 {
		chunks++
	}
	// chunks <= grp, so both products are bounded by the checked P*nH.
	perToken := nKV * chunks
	units := P * perToken
	if nw < 1 || units < nw || scoreWidth <= 0 || nw > len(scratch)/scoreWidth/3 {
		return false
	}
	workerWidth := 3 * scoreWidth
	work := func(wkr int) {
		buf := scratch[wkr*workerWidth : (wkr+1)*workerWidth]
		for u := wkr; u < units; u += nw {
			t, slot := u/perToken, u%perToken
			kvh, chunk := slot/chunks, slot%chunks
			h0 := kvh*grp + chunk*3
			nPos := base + t + 1
			j0 := windowLoContig(nPos, base+t, W)
			span := nPos - j0
			if grp-chunk*3 >= 3 {
				q0, q1, q2 := packedHead3(Q, t, rowWidth, h0, hd)
				sc0 := buf[:span]
				sc1 := buf[scoreWidth : scoreWidth+span]
				sc2 := buf[2*scoreWidth : 2*scoreWidth+span]
				fillAttentionScores3(sc0, sc1, sc2, q0, q1, q2, Kl, j0, nPos, w, kvh, hd, scale, prefillIndependentFDot3)
				softcapInPlace(sc0, attnCap)
				softmaxInPlace(sc0)
				softcapInPlace(sc1, attnCap)
				softmaxInPlace(sc1)
				softcapInPlace(sc2, attnCap)
				softmaxInPlace(sc2)
				accumulatePackedAttentionValues3(attnOut, t, rowWidth, h0, hd, Vl, sc0, sc1, sc2, j0, nPos, w, kvh, false)
				continue
			}
			// A final one/two-head tail never crosses into the next KV group.
			for h := h0; h < (kvh+1)*grp; h++ {
				sc := buf[:span]
				fillAttentionScores(sc, packedHead(Q, t, rowWidth, h, hd), Kl, j0, nPos, w, kvh, hd, scale, fdot)
				softcapInPlace(sc, attnCap)
				softmaxInPlace(sc)
				accumulateAttentionValues(packedHead(attnOut, t, rowWidth, h, hd), Vl, sc, j0, nPos, w, kvh, hd)
			}
		}
	}
	if nw == 1 {
		work(0)
		return true
	}
	var wg sync.WaitGroup
	for k := 0; k < nw; k++ {
		wg.Add(1)
		go func(k int) {
			defer wg.Done()
			work(k)
		}(k)
	}
	wg.Wait()
	return true
}

func prefillIndependentFDot3(q0, q1, q2, key []float32) (float32, float32, float32) {
	return fdot(q0, key), fdot(q1, key), fdot(q2, key)
}

const prefillAttnDeviceMinRows = 8

func (s *Session) attnPrefillDispatch(device bool, attnOut, Q, Kl, Vl []float32, P, base, nH, hd, w, grp, W, layer int, scale, attnCap float32, scoreDot func(a, b []float32) float32, obs AttnObserver) {
	if device && obs == nil && attnCap == 0 && W != 0 && P >= prefillAttnDeviceMinRows && hd > 0 && w%hd == 0 && grp > 0 {
		nKV, kvLen := w/hd, base+P
		if nKV*grp == nH && len(Kl) >= kvLen*w && len(Vl) >= kvLen*w && metalgemm.PrefillAttentionSupported(hd, nH, nKV) {
			if _, err := metalgemm.PrefillAttention(attnOut, Q, Kl[:kvLen*w], Vl[:kvLen*w], P, kvLen, nH, nKV, hd, W, scale); err == nil {
				return
			}
			s.recordMetalFallback(MetalFallbackPrefillAttentionCPU)
		}
	}
	attnPrefillInto(attnOut, Q, Kl, Vl, P, base, nH, hd, w, grp, W, layer, scale, attnCap, scoreDot, obs)
}

func saxpy(out, x []float32, a float32) {
	n := len(out)
	i := 0
	for ; i+8 <= n; i += 8 {
		out[i] += a * x[i]
		out[i+1] += a * x[i+1]
		out[i+2] += a * x[i+2]
		out[i+3] += a * x[i+3]
		out[i+4] += a * x[i+4]
		out[i+5] += a * x[i+5]
		out[i+6] += a * x[i+6]
		out[i+7] += a * x[i+7]
	}
	for ; i < n; i++ {
		out[i] += a * x[i]
	}
}

func packedHead(panel []float32, row, rowWidth, head, headDim int) []float32 {
	start := row*rowWidth + head*headDim
	return panel[start : start+headDim]
}

func vectorHead(vector []float32, head, headDim int) []float32 {
	return packedHead(vector, 0, len(vector), head, headDim)
}

func packedHead3(panel []float32, row, rowWidth, firstHead, headDim int) ([]float32, []float32, []float32) {
	return packedHead(panel, row, rowWidth, firstHead, headDim),
		packedHead(panel, row, rowWidth, firstHead+1, headDim),
		packedHead(panel, row, rowWidth, firstHead+2, headDim)
}

func zeroPackedHeads(panel []float32, row, rowWidth, firstHead, heads, headDim int) {
	for head := firstHead; head < firstHead+heads; head++ {
		clear(packedHead(panel, row, rowWidth, head, headDim))
	}
}

func scoreScratchHead(scratch [][]float32, worker, groupSize, groupHead, n int) []float32 {
	return scratch[worker*groupSize+groupHead][:n]
}

func scoreScratchHead3(scratch [][]float32, worker, groupSize, n int) ([]float32, []float32, []float32) {
	return scoreScratchHead(scratch, worker, groupSize, 0, n),
		scoreScratchHead(scratch, worker, groupSize, 1, n),
		scoreScratchHead(scratch, worker, groupSize, 2, n)
}

func fillAttentionScores(scores, query, keys []float32, first, end, rowWidth, kvHead, headDim int, scale float32, scoreDot func(a, b []float32) float32) {
	for pos := first; pos < end; pos++ {
		scores[pos-first] = scoreDot(query, packedHead(keys, pos, rowWidth, kvHead, headDim)) * scale
	}
}

func fillAttentionScores3(scores0, scores1, scores2, query0, query1, query2, keys []float32, first, end, rowWidth, kvHead, headDim int, scale float32, scoreDot3 func(a, b, c, x []float32) (float32, float32, float32)) {
	for pos := first; pos < end; pos++ {
		s0, s1, s2 := scoreDot3(query0, query1, query2, packedHead(keys, pos, rowWidth, kvHead, headDim))
		i := pos - first
		scores0[i], scores1[i], scores2[i] = s0*scale, s1*scale, s2*scale
	}
}

func fillSoftmaxAttentionScores(scores, query, keys []float32, first, end, rowWidth, kvHead, headDim int, scale float32, scoreDot func(a, b []float32) float32) {
	fillAttentionScores(scores, query, keys, first, end, rowWidth, kvHead, headDim, scale, scoreDot)
	softmaxInPlace(scores)
}

func fillSoftmaxAttentionScores3(scores0, scores1, scores2, query0, query1, query2, keys []float32, first, end, rowWidth, kvHead, headDim int, scale float32, scoreDot3 func(a, b, c, x []float32) (float32, float32, float32)) {
	fillAttentionScores3(scores0, scores1, scores2, query0, query1, query2, keys, first, end, rowWidth, kvHead, headDim, scale, scoreDot3)
	softmaxInPlace(scores0)
	softmaxInPlace(scores1)
	softmaxInPlace(scores2)
}

func accumulateAttentionValues(out, values, scores []float32, first, end, rowWidth, kvHead, headDim int) {
	for pos := first; pos < end; pos++ {
		saxpy(out, packedHead(values, pos, rowWidth, kvHead, headDim), scores[pos-first])
	}
}

func accumulateAttentionGroup(outPanel []float32, outRow, outRowWidth, firstHead, groupSize, headDim int, values []float32, scores [][]float32, scoreBase, first, end, valueRowWidth, kvHead int) {
	for pos := first; pos < end; pos++ {
		value := packedHead(values, pos, valueRowWidth, kvHead, headDim)
		i := pos - first
		for dim, x := range value {
			for groupHead := 0; groupHead < groupSize; groupHead++ {
				out := packedHead(outPanel, outRow, outRowWidth, firstHead+groupHead, headDim)
				out[dim] += scores[scoreBase+groupHead][i] * x
			}
		}
	}
}

func accumulateAttentionValues3(out0, out1, out2, values, scores0, scores1, scores2 []float32, first, end, rowWidth, kvHead, headDim int, useSIMD bool) {
	for pos := first; pos < end; pos++ {
		value := packedHead(values, pos, rowWidth, kvHead, headDim)
		i := pos - first
		if useSIMD {
			saxpy3(out0, out1, out2, value, scores0[i], scores1[i], scores2[i])
		} else {
			saxpy3scalar(out0, out1, out2, value, scores0[i], scores1[i], scores2[i])
		}
	}
}

func accumulatePackedAttentionValues3(outPanel []float32, outRow, outRowWidth, firstHead, headDim int, values, scores0, scores1, scores2 []float32, first, end, valueRowWidth, kvHead int, useSIMD bool) {
	out0, out1, out2 := packedHead3(outPanel, outRow, outRowWidth, firstHead, headDim)
	accumulateAttentionValues3(out0, out1, out2, values, scores0, scores1, scores2, first, end, valueRowWidth, kvHead, headDim, useSIMD)
}

func saxpy3(out0, out1, out2, x []float32, a0, a1, a2 float32) {
	if saxpy3Fast(out0, out1, out2, x, a0, a1, a2) {
		return
	}
	saxpy3scalar(out0, out1, out2, x, a0, a1, a2)
}

func saxpy3scalar(out0, out1, out2, x []float32, a0, a1, a2 float32) {
	n := len(out0)
	i := 0
	for ; i+8 <= n; i += 8 {
		x0, x1, x2, x3 := x[i], x[i+1], x[i+2], x[i+3]
		x4, x5, x6, x7 := x[i+4], x[i+5], x[i+6], x[i+7]
		out0[i] += a0 * x0
		out1[i] += a1 * x0
		out2[i] += a2 * x0
		out0[i+1] += a0 * x1
		out1[i+1] += a1 * x1
		out2[i+1] += a2 * x1
		out0[i+2] += a0 * x2
		out1[i+2] += a1 * x2
		out2[i+2] += a2 * x2
		out0[i+3] += a0 * x3
		out1[i+3] += a1 * x3
		out2[i+3] += a2 * x3
		out0[i+4] += a0 * x4
		out1[i+4] += a1 * x4
		out2[i+4] += a2 * x4
		out0[i+5] += a0 * x5
		out1[i+5] += a1 * x5
		out2[i+5] += a2 * x5
		out0[i+6] += a0 * x6
		out1[i+6] += a1 * x6
		out2[i+6] += a2 * x6
		out0[i+7] += a0 * x7
		out1[i+7] += a1 * x7
		out2[i+7] += a2 * x7
	}
	for ; i < n; i++ {
		v := x[i]
		out0[i] += a0 * v
		out1[i] += a1 * v
		out2[i] += a2 * v
	}
}
