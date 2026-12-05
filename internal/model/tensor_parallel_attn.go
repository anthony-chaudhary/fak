package model

import "fmt"

type attnHeadBand struct {
	KVLo, KVHi int
	QLo, QHi   int
}

func attnBandForShard(s TPShard, grp int) attnHeadBand {
	return attnHeadBand{KVLo: s.Lo, KVHi: s.Hi, QLo: s.Lo * grp, QHi: s.Hi * grp}
}

func headCausalAttention(qSeq, kSeq, vSeq [][]float32, headDim int, scale float32) [][]float32 {
	seq := len(qSeq)
	out := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		scores := make([]float32, t+1)
		for j := 0; j <= t; j++ {
			scores[j] = dot(qSeq[t], kSeq[j]) * scale
		}
		softmaxInPlace(scores)
		o := make([]float32, headDim)
		for j := 0; j <= t; j++ {
			wj := scores[j]
			vh := vSeq[j]
			for d := 0; d < headDim; d++ {
				o[d] += wj * vh[d]
			}
		}
		out[t] = o
	}
	return out
}

func attentionOutputBand(qW, kW, vW []float32, X [][]float32, band attnHeadBand, grp, hidden, headDim int, scale float32) [][]float32 {
	seq := len(X)
	// Project the band's q heads and kv heads at every position (column-parallel slices).
	qProj := make([][]float32, seq) // [seq][(QHi-QLo)*headDim]
	kProj := make([][]float32, seq) // [seq][(KVHi-KVLo)*headDim]
	vProj := make([][]float32, seq)
	qRows := (band.QHi - band.QLo) * headDim
	kvRows := (band.KVHi - band.KVLo) * headDim
	qSlice := shardWeightRows(qW, hidden, band.QLo*headDim, band.QHi*headDim)
	kSlice := shardWeightRows(kW, hidden, band.KVLo*headDim, band.KVHi*headDim)
	vSlice := shardWeightRows(vW, hidden, band.KVLo*headDim, band.KVHi*headDim)
	for t := 0; t < seq; t++ {
		qProj[t] = matRows(qSlice, X[t], qRows, hidden)
		kProj[t] = matRows(kSlice, X[t], kvRows, hidden)
		vProj[t] = matRows(vSlice, X[t], kvRows, hidden)
	}
	// Per-head causal attention over the band; query head h (global) uses kv head h/grp.
	out := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		out[t] = make([]float32, qRows)
	}
	nQ := band.QHi - band.QLo
	for hl := 0; hl < nQ; hl++ {
		gh := band.QLo + hl               // global query head
		localKV := (gh / grp) - band.KVLo // local kv-head index within this band
		qSeq := make([][]float32, seq)
		kSeq := make([][]float32, seq)
		vSeq := make([][]float32, seq)
		for t := 0; t < seq; t++ {
			qSeq[t] = qProj[t][hl*headDim : (hl+1)*headDim]
			kSeq[t] = kProj[t][localKV*headDim : (localKV+1)*headDim]
			vSeq[t] = vProj[t][localKV*headDim : (localKV+1)*headDim]
		}
		ho := headCausalAttention(qSeq, kSeq, vSeq, headDim, scale)
		for t := 0; t < seq; t++ {
			copy(out[t][hl*headDim:(hl+1)*headDim], ho[t])
		}
	}
	return out
}

func TensorParallelAttention(qW, kW, vW, oW []float32, X [][]float32, hidden, nH, nKV, headDim int, scale float32, plan TPPlan, coll Collective) ([][]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	if nH <= 0 || nKV <= 0 || headDim <= 0 || hidden <= 0 {
		return nil, fmt.Errorf("model: TensorParallelAttention bad dims nH=%d nKV=%d headDim=%d hidden=%d", nH, nKV, headDim, hidden)
	}
	if nH%nKV != 0 {
		return nil, fmt.Errorf("model: TensorParallelAttention nH=%d not a multiple of nKV=%d (GQA grouping)", nH, nKV)
	}
	if plan.Dim != nKV {
		return nil, fmt.Errorf("model: TensorParallelAttention plan.Dim = %d, want nKV = %d (shard whole KV-head groups)", plan.Dim, nKV)
	}
	qHeadDim := nH * headDim
	if len(qW) != qHeadDim*hidden {
		return nil, fmt.Errorf("model: TensorParallelAttention qW len = %d, want nH*headDim*hidden = %d", len(qW), qHeadDim*hidden)
	}
	if len(kW) != nKV*headDim*hidden || len(vW) != nKV*headDim*hidden {
		return nil, fmt.Errorf("model: TensorParallelAttention kW/vW len = %d/%d, want nKV*headDim*hidden = %d", len(kW), len(vW), nKV*headDim*hidden)
	}
	if len(oW) != hidden*qHeadDim {
		return nil, fmt.Errorf("model: TensorParallelAttention oW len = %d, want hidden*nH*headDim = %d", len(oW), hidden*qHeadDim)
	}
	for t := range X {
		if len(X[t]) != hidden {
			return nil, fmt.Errorf("model: TensorParallelAttention X row %d len = %d, want hidden %d", t, len(X[t]), hidden)
		}
	}
	if coll == nil {
		coll = LocalCollective{}
	}
	seq := len(X)
	rankPartials := tensorParallelAttentionPartials(qW, kW, vW, oW, X, hidden, nH, nKV, headDim, scale, plan)
	out := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		parts := gatherRankPartialsAt(rankPartials, plan.Shards, t)
		reduced, err := coll.AllReduceSum(parts)
		if err != nil {
			return nil, fmt.Errorf("model: TensorParallelAttention o_proj AllReduce at position %d: %w", t, err)
		}
		out[t] = reduced
	}
	return out, nil
}

func tensorParallelAttentionPartials(qW, kW, vW, oW []float32, X [][]float32, hidden, nH, nKV, headDim int, scale float32, plan TPPlan) [][][]float32 {
	grp := nH / nKV
	qHeadDim := nH * headDim
	seq := len(X)
	rankPartials := make([][][]float32, len(plan.Shards)) // [rank][seq][hidden]
	for r, s := range plan.Shards {
		band := attnBandForShard(s, grp)
		attnOut := attentionOutputBand(qW, kW, vW, X, band, grp, hidden, headDim, scale)
		oCols := shardWeightColumns(oW, hidden, qHeadDim, band.QLo*headDim, band.QHi*headDim)
		part := make([][]float32, seq)
		for t := 0; t < seq; t++ {
			part[t] = matRows(oCols, attnOut[t], hidden, (band.QHi-band.QLo)*headDim)
		}
		rankPartials[r] = part
	}
	return rankPartials
}

func TensorParallelAttentionReference(qW, kW, vW, oW []float32, X [][]float32, hidden, nH, nKV, headDim int, scale float32, plan TPPlan) ([][]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	if nH <= 0 || nKV <= 0 || headDim <= 0 || hidden <= 0 || nH%nKV != 0 || plan.Dim != nKV {
		return nil, fmt.Errorf("model: TensorParallelAttentionReference bad dims/plan (nH=%d nKV=%d headDim=%d hidden=%d planDim=%d)", nH, nKV, headDim, hidden, plan.Dim)
	}
	rankPartials := tensorParallelAttentionPartials(qW, kW, vW, oW, X, hidden, nH, nKV, headDim, scale, plan)
	seq := len(X)
	out := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		out[t] = sumPartialsRankOrder(gatherRankPartialsAt(rankPartials, plan.Shards, t))
	}
	return out, nil
}

func gatherRankPartialsAt(rankPartials [][][]float32, shards []TPShard, t int) [][]float32 {
	parts := make([][]float32, len(shards))
	for r := range shards {
		parts[r] = rankPartials[r][t]
	}
	return parts
}

func referenceAttentionBandSlice(qW, kW, vW []float32, X [][]float32, hidden, nH, nKV, headDim int, scale float32) [][]float32 {
	grp := nH / nKV
	return attentionOutputBand(qW, kW, vW, X, attnHeadBand{KVLo: 0, KVHi: nKV, QLo: 0, QHi: nH}, grp, hidden, headDim, scale)
}

func referenceAttention(qW, kW, vW, oW []float32, X [][]float32, hidden, nH, nKV, headDim int, scale float32) [][]float32 {
	attnOut := referenceAttentionBandSlice(qW, kW, vW, X, hidden, nH, nKV, headDim, scale)
	seq := len(X)
	qHeadDim := nH * headDim
	out := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		out[t] = matRows(oW, attnOut[t], hidden, qHeadDim)
	}
	return out
}
