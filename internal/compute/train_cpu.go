package compute

import (
	"fmt"
	"math"
)

var _ TrainBackend = (*cpuBackend)(nil)

func (c *cpuBackend) MatMulTransposeA(a, b Tensor, m, k, n int) Tensor {
	af, bf := c.f32(a), c.f32(b)
	if len(af) < k*m || len(bf) < k*n {
		panic(fmt.Sprintf("compute: MatMulTransposeA invalid geometry: len(a)=%d len(b)=%d m=%d k=%d n=%d", len(af), len(bf), m, k, n))
	}
	out := make([]float32, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var sum float64
			for p := 0; p < k; p++ {
				sum += float64(af[p*m+i]) * float64(bf[p*n+j])
			}
			out[i*n+j] = float32(sum)
		}
	}
	return c.result([]int{m, n}, out)
}

func (c *cpuBackend) MatMulTransposeB(a, b Tensor, m, k, n int) Tensor {
	af, bf := c.f32(a), c.f32(b)
	if len(af) < m*k || len(bf) < n*k {
		panic(fmt.Sprintf("compute: MatMulTransposeB invalid geometry: len(a)=%d len(b)=%d m=%d k=%d n=%d", len(af), len(bf), m, k, n))
	}
	out := make([]float32, m*n)
	for i := 0; i < m; i++ {
		aRow := af[i*k : (i+1)*k]
		for j := 0; j < n; j++ {
			bRow := bf[j*k : (j+1)*k]
			var sum float64
			for p := 0; p < k; p++ {
				sum += float64(aRow[p]) * float64(bRow[p])
			}
			out[i*n+j] = float32(sum)
		}
	}
	return c.result([]int{m, n}, out)
}

func (c *cpuBackend) RMSNormBackward(dy, x, weight Tensor, eps float32) (dx, dweight Tensor) {
	dyf, xf, wf := c.f32(dy), c.f32(x), c.f32(weight)
	wLen := len(wf)
	if wLen == 0 || len(xf) == 0 || len(xf)%wLen != 0 || len(dyf) != len(xf) {
		panic(fmt.Sprintf("compute: RMSNormBackward invalid geometry: len(dy)=%d len(x)=%d len(w)=%d", len(dyf), len(xf), wLen))
	}
	nRows := len(xf) / wLen
	dxData := make([]float32, len(xf))
	dwData := make([]float32, wLen)

	for r := 0; r < nRows; r++ {
		off := r * wLen
		var ss float32
		for i := 0; i < wLen; i++ {
			v := xf[off+i]
			ss += v * v
		}
		inv := float32(1.0 / math.Sqrt(float64(ss/float32(wLen)+eps)))
		var dotMXHat float64
		for i := 0; i < wLen; i++ {
			xHat := xf[off+i] * inv
			m := dyf[off+i] * wf[i]
			dotMXHat += float64(m) * float64(xHat)
			dwData[i] += dyf[off+i] * xHat
		}
		c1 := float32(dotMXHat / float64(wLen))
		for i := 0; i < wLen; i++ {
			xHat := xf[off+i] * inv
			m := dyf[off+i] * wf[i]
			dxData[off+i] = inv * (m - xHat*c1)
		}
	}

	dx = c.result(append([]int(nil), x.Shape...), dxData)
	dweight = c.result(append([]int(nil), weight.Shape...), dwData)
	return dx, dweight
}

func (c *cpuBackend) RoPEBackward(dy Tensor, pos, nHeads, headDim int, theta float64) Tensor {
	dyf := c.f32(dy)
	if headDim%2 != 0 || len(dyf) < nHeads*headDim {
		panic(fmt.Sprintf("compute: RoPEBackward invalid geometry: len(dy)=%d nHeads=%d headDim=%d", len(dyf), nHeads, headDim))
	}
	dxData := append([]float32(nil), dyf...)
	cos, sin := cpuRefRopeTables.row(theta, headDim, pos)
	half := headDim / 2
	for h := 0; h < nHeads; h++ {
		hv := dxData[h*headDim : (h+1)*headDim]
		for j := 0; j < half; j++ {
			a, b := hv[j], hv[j+half]
			hv[j] = float32(a*cos[j]) + float32(b*sin[j])
			hv[j+half] = float32(b*cos[j]) - float32(a*sin[j])
		}
	}
	return c.result(append([]int(nil), dy.Shape...), dxData)
}

func (c *cpuBackend) SwiGLUBackward(dy, gate, up Tensor) (dgate, dup Tensor) {
	dyf, gf, uf := c.f32(dy), c.f32(gate), c.f32(up)
	if len(dyf) != len(gf) || len(gf) != len(uf) {
		panic(fmt.Sprintf("compute: SwiGLUBackward length mismatch: dy=%d gate=%d up=%d", len(dyf), len(gf), len(uf)))
	}
	dgData := make([]float32, len(gf))
	duData := make([]float32, len(uf))
	for i := range gf {
		g := gf[i]
		sig := float32(1.0 / (1.0 + math.Exp(float64(-g))))
		siluG := g * sig
		dsilu := sig * (1.0 + g*(1.0-sig))
		duData[i] = dyf[i] * siluG
		dgData[i] = dyf[i] * uf[i] * dsilu
	}
	dgate = c.result(append([]int(nil), gate.Shape...), dgData)
	dup = c.result(append([]int(nil), up.Shape...), duData)
	return dgate, dup
}

func (c *cpuBackend) AttentionBackward(dqOut, q, k, v, out, lse Tensor, causal bool, grp int, scale float32) (dq, dk, dv Tensor) {
	dOutF := c.f32(dqOut)
	qf := c.f32(q)
	kf := c.f32(k)
	vf := c.f32(v)
	outF := c.f32(out)

	if grp <= 0 {
		grp = 1
	}

	seqQ := 1
	if len(q.Shape) >= 2 {
		seqQ = q.Shape[0]
	}
	seqKV := 1
	if len(k.Shape) >= 2 {
		seqKV = k.Shape[0]
	}
	if seqQ <= 0 || seqKV <= 0 || len(qf)%seqQ != 0 || len(kf)%seqKV != 0 {
		panic(fmt.Sprintf("compute: AttentionBackward invalid seq geometry: seqQ=%d len(q)=%d seqKV=%d len(k)=%d", seqQ, len(qf), seqKV, len(kf)))
	}

	dimQ := len(qf) / seqQ
	dimKV := len(kf) / seqKV
	if dimKV == 0 || dimQ != dimKV*grp {
		panic(fmt.Sprintf("compute: AttentionBackward GQA mismatch: dimQ=%d dimKV=%d grp=%d", dimQ, dimKV, grp))
	}

	var lseF []float32
	if lse.buf != nil {
		lseF = c.f32(lse)
	}

	nH := 0
	lseHeadMajor := false
	if len(q.Shape) >= 3 {
		nH = q.Shape[1]
	} else if len(lse.Shape) == 2 {
		if lse.Shape[0] == seqQ {
			nH = lse.Shape[1]
		} else if lse.Shape[1] == seqQ {
			nH = lse.Shape[0]
			lseHeadMajor = true
		}
	} else if len(lseF) > 0 && len(lseF)%seqQ == 0 {
		nH = len(lseF) / seqQ
	}
	if nH <= 0 {
		nH = grp
	}
	if dimQ%nH != 0 || nH%grp != 0 {
		panic(fmt.Sprintf("compute: AttentionBackward head geometry invalid: dimQ=%d nH=%d grp=%d", dimQ, nH, grp))
	}
	hd := dimQ / nH

	dqData := make([]float32, len(qf))
	dkData := make([]float32, len(kf))
	dvData := make([]float32, len(vf))

	scores := make([]float32, seqKV)
	probs := make([]float32, seqKV)
	kvOffset := seqKV - seqQ

	for h := 0; h < nH; h++ {
		kvh := h / grp
		for i := 0; i < seqQ; i++ {
			kvLimit := seqKV - 1
			if causal {
				kvLimit = kvOffset + i
				if kvLimit >= seqKV {
					kvLimit = seqKV - 1
				}
			}
			if kvLimit < 0 {
				continue
			}

			qRow := qf[i*dimQ+h*hd : i*dimQ+(h+1)*hd]
			dOutRow := dOutF[i*dimQ+h*hd : i*dimQ+(h+1)*hd]
			outRow := outF[i*dimQ+h*hd : i*dimQ+(h+1)*hd]
			dqRow := dqData[i*dimQ+h*hd : i*dimQ+(h+1)*hd]

			var dScalar float64
			for d := 0; d < hd; d++ {
				dScalar += float64(dOutRow[d]) * float64(outRow[d])
			}

			maxScore := float32(math.Inf(-1))
			for j := 0; j <= kvLimit; j++ {
				kRow := kf[j*dimKV+kvh*hd : j*dimKV+(kvh+1)*hd]
				s := dot(qRow, kRow) * scale
				scores[j] = s
				if s > maxScore {
					maxScore = s
				}
			}

			var lseVal float64
			if len(lseF) == seqQ*nH {
				if lseHeadMajor {
					lseVal = float64(lseF[h*seqQ+i])
				} else {
					lseVal = float64(lseF[i*nH+h])
				}
			} else {
				var sumExp float64
				for j := 0; j <= kvLimit; j++ {
					sumExp += math.Exp(float64(scores[j] - maxScore))
				}
				lseVal = float64(maxScore) + math.Log(sumExp)
			}

			for j := 0; j <= kvLimit; j++ {
				probs[j] = float32(math.Exp(float64(scores[j]) - lseVal))
			}

			for j := 0; j <= kvLimit; j++ {
				p := probs[j]
				vRow := vf[j*dimKV+kvh*hd : j*dimKV+(kvh+1)*hd]
				dvRow := dvData[j*dimKV+kvh*hd : j*dimKV+(kvh+1)*hd]
				kRow := kf[j*dimKV+kvh*hd : j*dimKV+(kvh+1)*hd]
				dkRow := dkData[j*dimKV+kvh*hd : j*dimKV+(kvh+1)*hd]

				var dP float64
				for d := 0; d < hd; d++ {
					dvRow[d] += p * dOutRow[d]
					dP += float64(dOutRow[d]) * float64(vRow[d])
				}
				dS := float32(float64(p) * (dP - dScalar))
				scaledDS := dS * scale
				for d := 0; d < hd; d++ {
					dqRow[d] += scaledDS * kRow[d]
					dkRow[d] += scaledDS * qRow[d]
				}
			}
		}
	}

	dq = c.result(append([]int(nil), q.Shape...), dqData)
	dk = c.result(append([]int(nil), k.Shape...), dkData)
	dv = c.result(append([]int(nil), v.Shape...), dvData)
	return dq, dk, dv
}

func (c *cpuBackend) ChunkedCrossEntropyBackward(hidden, lmHeadWeight Tensor, targets []int, cfg ChunkedCEConfig) (loss float32, dHidden, dLMHead Tensor) {
	hf := c.f32(hidden)
	wf := c.f32(lmHeadWeight)
	nTok := len(targets)
	if nTok == 0 || len(wf) == 0 || len(hf)%nTok != 0 {
		panic(fmt.Sprintf("compute: ChunkedCrossEntropyBackward invalid geometry: len(hidden)=%d nTargets=%d len(lmHead)=%d", len(hf), nTok, len(wf)))
	}
	H := len(hf) / nTok
	if len(wf)%H != 0 {
		panic(fmt.Sprintf("compute: ChunkedCrossEntropyBackward weight dim mismatch: len(lmHead)=%d H=%d", len(wf), H))
	}
	V := len(wf) / H

	validCount := 0
	for _, tgt := range targets {
		if tgt != cfg.IgnoreIndex && tgt >= 0 && tgt < V {
			validCount++
		}
	}

	dHiddenData := make([]float32, len(hf))
	dLMHeadData := make([]float32, len(wf))
	if validCount == 0 {
		return 0, c.result(append([]int(nil), hidden.Shape...), dHiddenData), c.result(append([]int(nil), lmHeadWeight.Shape...), dLMHeadData)
	}

	chunkSize := cfg.ChunkSize
	if chunkSize <= 0 || chunkSize > nTok {
		chunkSize = nTok
	}

	invValid := 1.0 / float64(validCount)
	var totalLoss float64
	logits := make([]float64, chunkSize*V)
	dLogits := make([]float32, chunkSize*V)

	for start := 0; start < nTok; start += chunkSize {
		end := start + chunkSize
		if end > nTok {
			end = nTok
		}
		cur := end - start

		for r := 0; r < cur; r++ {
			tgt := targets[start+r]
			if tgt == cfg.IgnoreIndex || tgt < 0 || tgt >= V {
				for v := 0; v < V; v++ {
					dLogits[r*V+v] = 0
				}
				continue
			}

			hRow := hf[(start+r)*H : (start+r+1)*H]
			lRow := logits[r*V : (r+1)*V]
			maxL := math.Inf(-1)
			for v := 0; v < V; v++ {
				wRow := wf[v*H : (v+1)*H]
				var s float64
				for d := 0; d < H; d++ {
					s += float64(hRow[d]) * float64(wRow[d])
				}
				lRow[v] = s
				if s > maxL {
					maxL = s
				}
			}

			var sumExp float64
			for v := 0; v < V; v++ {
				sumExp += math.Exp(lRow[v] - maxL)
			}
			logZ := maxL + math.Log(sumExp)
			totalLoss += logZ - lRow[tgt]

			dlRow := dLogits[r*V : (r+1)*V]
			for v := 0; v < V; v++ {
				p := math.Exp(lRow[v] - logZ)
				if v == tgt {
					p -= 1.0
				}
				dlRow[v] = float32(p * invValid)
			}
		}

		for r := 0; r < cur; r++ {
			tgt := targets[start+r]
			if tgt == cfg.IgnoreIndex || tgt < 0 || tgt >= V {
				continue
			}
			dlRow := dLogits[r*V : (r+1)*V]
			dhRow := dHiddenData[(start+r)*H : (start+r+1)*H]
			hRow := hf[(start+r)*H : (start+r+1)*H]
			for v := 0; v < V; v++ {
				dl := dlRow[v]
				if dl == 0 {
					continue
				}
				wRow := wf[v*H : (v+1)*H]
				dwRow := dLMHeadData[v*H : (v+1)*H]
				for d := 0; d < H; d++ {
					dhRow[d] += dl * wRow[d]
					dwRow[d] += dl * hRow[d]
				}
			}
		}
	}

	loss = float32(totalLoss * invValid)
	dHidden = c.result(append([]int(nil), hidden.Shape...), dHiddenData)
	dLMHead = c.result(append([]int(nil), lmHeadWeight.Shape...), dLMHeadData)
	return loss, dHidden, dLMHead
}

func (c *cpuBackend) AdamWStep(param, grad, m, v Tensor, cfg AdamWConfig) {
	pf, gf, mf, vf := c.f32(param), c.f32(grad), c.f32(m), c.f32(v)
	n := len(pf)
	if len(gf) != n || len(mf) != n || len(vf) != n {
		panic(fmt.Sprintf("compute: AdamWStep length mismatch: p=%d g=%d m=%d v=%d", n, len(gf), len(mf), len(vf)))
	}

	gradScale := 1.0
	if cfg.GradClip > 0 {
		var sqSum float64
		for i := 0; i < n; i++ {
			g := float64(gf[i])
			sqSum += g * g
		}
		norm := math.Sqrt(sqSum)
		if norm > float64(cfg.GradClip) && norm > 0 {
			gradScale = float64(cfg.GradClip) / norm
		}
	}

	step := cfg.Step
	if step <= 0 {
		step = 1
	}
	b1 := float64(cfg.Beta1)
	b2 := float64(cfg.Beta2)
	bc1 := 1.0 - math.Pow(b1, float64(step))
	bc2 := 1.0 - math.Pow(b2, float64(step))
	lr := float64(cfg.LR)
	wd := float64(cfg.WeightDecay)
	eps := float64(cfg.Eps)

	for i := 0; i < n; i++ {
		g := float64(gf[i]) * gradScale
		mVal := b1*float64(mf[i]) + (1.0-b1)*g
		vVal := b2*float64(vf[i]) + (1.0-b2)*g*g
		mf[i] = float32(mVal)
		vf[i] = float32(vVal)

		mHat := mVal / bc1
		vHat := vVal / bc2
		pVal := float64(pf[i])*(1.0-lr*wd) - lr*mHat/(math.Sqrt(vHat)+eps)
		pf[i] = float32(pVal)
	}
}
