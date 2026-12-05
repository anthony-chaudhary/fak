package model

import (
	"errors"
	"fmt"
	"math"
	"strconv"
)

const (
	KimiK31LayerTypeKDA = "kda" // Kimi Delta Attention (this file)
	KimiK31LayerTypeDSA = "dsa" // Gated DeepSeek Sparse Attention (leaf L6)
)

func (c Config) IsKimiK31KDALayer(l int) bool {
	return l >= 0 && l < len(c.LayerTypes) && c.LayerTypes[l] == KimiK31LayerTypeKDA
}

func (c Config) IsKimiK31DSALayer(l int) bool {
	return l >= 0 && l < len(c.LayerTypes) && c.LayerTypes[l] == KimiK31LayerTypeDSA
}

type KimiK31KDAWeightNames struct {
	QProj, KProj, VProj string
	QConv, KConv, VConv string
	FAProj, FBProj      string
	BetaProj            string
	ALog                string
	DTBias              string
	// GateProj is the full-rank output gate (use_full_rank_gate: true).
	GateProj string
	ONorm    string
	OProj    string
}

func KimiK31KDAWeightNamesFor(layer int) KimiK31KDAWeightNames {
	p := "model.layers." + strconv.Itoa(layer) + ".self_attn."
	return KimiK31KDAWeightNames{
		QProj:    p + "q_proj.weight",
		KProj:    p + "k_proj.weight",
		VProj:    p + "v_proj.weight",
		QConv:    p + "q_conv1d.weight",
		KConv:    p + "k_conv1d.weight",
		VConv:    p + "v_conv1d.weight",
		FAProj:   p + "f_a_proj.weight",
		FBProj:   p + "f_b_proj.weight",
		BetaProj: p + "b_proj.weight",
		ALog:     p + "A_log",
		DTBias:   p + "dt_bias",
		GateProj: p + "g_proj.weight",
		ONorm:    p + "o_norm",
		OProj:    p + "o_proj.weight",
	}
}

type KimiK31KDAParams struct {
	NumHeads   int
	HeadDim    int
	ConvKernel int
	HiddenSize int

	Wq             []float32 // [dInner * HiddenSize]
	Wk             []float32 // [dInner * HiddenSize]
	Wv             []float32 // [dInner * HiddenSize]
	ConvQ          *GLM5NextKDAConvFilter
	ConvK          *GLM5NextKDAConvFilter
	ConvV          *GLM5NextKDAConvFilter
	WFA            []float32 // [HeadDim * HiddenSize] (f_a_proj)
	WFB            []float32 // [dInner * HeadDim]     (f_b_proj)
	DTBias         []float32 // [dInner]
	AFolded        []float32 // [NumHeads]
	WBeta          []float32 // [NumHeads * HiddenSize] (b_proj)
	GateLowerBound float32
	WGate          []float32 // [dInner * HiddenSize] (g_proj, full-rank gate)
	ONorm          []float32 // [HeadDim]             (o_norm, RMSNorm weight)
	WO             []float32 // [HiddenSize * dInner] (o_proj)
	RMSEps         float32   // 1e-5 for K3.1
}

var ErrKimiK31KDAParamShape = errors.New("model: kimi-k31 KDA param shape mismatch")

func ValidateKimiK31KDAParams(p *KimiK31KDAParams) error {
	if p == nil {
		return fmt.Errorf("%w: nil params", ErrKimiK31KDAParamShape)
	}
	if p.NumHeads <= 0 || p.HeadDim <= 0 || p.ConvKernel <= 0 || p.HiddenSize <= 0 {
		return fmt.Errorf("%w: bad geometry (heads=%d dim=%d conv=%d hidden=%d)",
			ErrKimiK31KDAParamShape, p.NumHeads, p.HeadDim, p.ConvKernel, p.HiddenSize)
	}
	if p.RMSEps <= 0 {
		return fmt.Errorf("%w: RMSEps %v must be > 0", ErrKimiK31KDAParamShape, p.RMSEps)
	}
	dInner := p.NumHeads * p.HeadDim
	if len(p.Wq) != dInner*p.HiddenSize {
		return fmt.Errorf("%w: Wq len %d != dInner*hidden %d", ErrKimiK31KDAParamShape, len(p.Wq), dInner*p.HiddenSize)
	}
	if len(p.Wk) != dInner*p.HiddenSize {
		return fmt.Errorf("%w: Wk len %d != dInner*hidden %d", ErrKimiK31KDAParamShape, len(p.Wk), dInner*p.HiddenSize)
	}
	if len(p.Wv) != dInner*p.HiddenSize {
		return fmt.Errorf("%w: Wv len %d != dInner*hidden %d", ErrKimiK31KDAParamShape, len(p.Wv), dInner*p.HiddenSize)
	}
	if len(p.WFA) != p.HeadDim*p.HiddenSize {
		return fmt.Errorf("%w: WFA len %d != headDim*hidden %d", ErrKimiK31KDAParamShape, len(p.WFA), p.HeadDim*p.HiddenSize)
	}
	if len(p.WFB) != dInner*p.HeadDim {
		return fmt.Errorf("%w: WFB len %d != dInner*headDim %d", ErrKimiK31KDAParamShape, len(p.WFB), dInner*p.HeadDim)
	}
	if len(p.DTBias) != dInner {
		return fmt.Errorf("%w: DTBias len %d != dInner %d", ErrKimiK31KDAParamShape, len(p.DTBias), dInner)
	}
	if len(p.AFolded) != p.NumHeads {
		return fmt.Errorf("%w: AFolded len %d != numHeads %d", ErrKimiK31KDAParamShape, len(p.AFolded), p.NumHeads)
	}
	for i, a := range p.AFolded {
		if a >= 0 {
			return fmt.Errorf("%w: AFolded[%d]=%v must be < 0 (stored ssm.a is the converter-folded -exp(A_log))",
				ErrKimiK31KDAParamShape, i, a)
		}
	}
	if len(p.WBeta) != p.NumHeads*p.HiddenSize {
		return fmt.Errorf("%w: WBeta len %d != numHeads*hidden %d", ErrKimiK31KDAParamShape, len(p.WBeta), p.NumHeads*p.HiddenSize)
	}
	if len(p.WGate) != dInner*p.HiddenSize {
		return fmt.Errorf("%w: WGate len %d != dInner*hidden %d", ErrKimiK31KDAParamShape, len(p.WGate), dInner*p.HiddenSize)
	}
	if len(p.ONorm) != p.HeadDim {
		return fmt.Errorf("%w: ONorm len %d != headDim %d", ErrKimiK31KDAParamShape, len(p.ONorm), p.HeadDim)
	}
	if len(p.WO) != p.HiddenSize*dInner {
		return fmt.Errorf("%w: WO len %d != hidden*dInner %d", ErrKimiK31KDAParamShape, len(p.WO), p.HiddenSize*dInner)
	}
	convCheck := func(name string, f *GLM5NextKDAConvFilter) error {
		if f == nil {
			return fmt.Errorf("%w: %s is nil", ErrKimiK31KDAParamShape, name)
		}
		if f.Dim != dInner || f.FilterWidth != p.ConvKernel || len(f.Weight) != dInner*p.ConvKernel {
			return fmt.Errorf("%w: %s dims (%d,%d,len %d) != (dInner %d, kernel %d)",
				ErrKimiK31KDAParamShape, name, f.Dim, f.FilterWidth, len(f.Weight), dInner, p.ConvKernel)
		}
		return nil
	}
	if err := convCheck("ConvQ", p.ConvQ); err != nil {
		return err
	}
	if err := convCheck("ConvK", p.ConvK); err != nil {
		return err
	}
	if err := convCheck("ConvV", p.ConvV); err != nil {
		return err
	}
	return nil
}

func ForwardKimiK31KDAStep(st *GLM5NextKDALayerState, p *KimiK31KDAParams, x []float32) []float32 {
	if st == nil || p == nil {
		panic("model: kimik31 kda step: nil state or params")
	}
	if len(x) != p.HiddenSize {
		panic(fmt.Sprintf("model: kimik31 kda step: input length %d != HiddenSize %d", len(x), p.HiddenSize))
	}
	if st.NumHeads != p.NumHeads || st.HeadDim != p.HeadDim || st.ConvWindow != p.ConvKernel {
		panic(fmt.Sprintf("model: kimik31 kda step: state geometry (%d,%d,%d) != params (%d,%d,%d)",
			st.NumHeads, st.HeadDim, st.ConvWindow, p.NumHeads, p.HeadDim, p.ConvKernel))
	}

	d := p.HeadDim
	dInner := p.NumHeads * d
	hid := p.HiddenSize

	// 1. Projections.
	qRaw := kdaMatVecMul(p.Wq, x, dInner, hid)
	kRaw := kdaMatVecMul(p.Wk, x, dInner, hid)
	vRaw := kdaMatVecMul(p.Wv, x, dInner, hid)
	fa := kdaMatVecMul(p.WFA, x, d, hid)
	fRaw := kdaMatVecMul(p.WFB, fa, dInner, d)
	for i := range fRaw {
		fRaw[i] += p.DTBias[i]
	}
	betaRaw := kdaMatVecMul(p.WBeta, x, p.NumHeads, hid)
	gateRaw := kdaMatVecMul(p.WGate, x, dInner, hid)

	qc := p.ConvQ.Step(qRaw, st.ConvQ)
	kc := p.ConvK.Step(kRaw, st.ConvK)
	vc := p.ConvV.Step(vRaw, st.ConvV)

	// 3-6. Per-head gates, delta-rule step, gated readout.
	out := make([]float32, dInner)
	od := make([]float32, d)
	alpha := make([]float32, d)
	qn := make([]float32, d)
	kn := make([]float32, d)
	qScale := float32(1.0 / math.Sqrt(float64(d)))

	for h := 0; h < p.NumHeads; h++ {
		base := h * d

		// 4. L2-normalize q/k per head, then the 1/sqrt(d) query scale.
		l2normInto(qn, qc[base:base+d], p.RMSEps)
		l2normInto(kn, kc[base:base+d], p.RMSEps)
		for i := range qn {
			qn[i] *= qScale
		}

		// 3. Decay log-gates -> alphas, per value channel.
		if p.GateLowerBound != 0 {
			lb := p.GateLowerBound
			expAlog := -p.AFolded[h]
			for c := 0; c < d; c++ {
				alpha[c] = float32(math.Exp(float64(lb * sigmoidf(expAlog*fRaw[base+c]))))
			}
		} else {
			// Key-absent form (kimi-linear): g = -exp(A_log) * softplus(raw).
			aFold := p.AFolded[h]
			for c := 0; c < d; c++ {
				alpha[c] = float32(math.Exp(float64(aFold * softplus(fRaw[base+c]))))
			}
		}

		beta := sigmoidf(betaRaw[h])

		// 5. Delta-rule step on S[h] (row-major S[i*d+c]).
		kimiK31KDAHeadStep(st.HeadMatrix(h), d, qn, kn, vc[base:base+d], alpha, beta, od)

		// 6. Gated RMSNorm readout: y = o_norm * rmsnorm(o, eps) * sigmoid(gateRaw).
		var ss float32
		for _, v := range od {
			ss += v * v
		}
		inv := float32(1.0 / math.Sqrt(float64(ss)/float64(d)+float64(p.RMSEps)))
		for c := 0; c < d; c++ {
			out[base+c] = od[c] * inv * p.ONorm[c] * sigmoidf(gateRaw[base+c])
		}
	}

	return kdaMatVecMul(p.WO, out, hid, dInner)
}

func ForwardKimiK31KDAPrefillSeq(st *GLM5NextKDALayerState, p *KimiK31KDAParams, xSeq []float32, T int) []float32 {
	if len(xSeq) != T*p.HiddenSize {
		panic(fmt.Sprintf("model: kimik31 kda prefill: xSeq length %d != T*HiddenSize %d", len(xSeq), T*p.HiddenSize))
	}
	hid := p.HiddenSize
	out := make([]float32, T*hid)
	for t := 0; t < T; t++ {
		o := ForwardKimiK31KDAStep(st, p, xSeq[t*hid:(t+1)*hid])
		copy(out[t*hid:(t+1)*hid], o)
	}
	return out
}

func kimiK31KDAHeadStep(S []float32, d int, q, k, v, alpha []float32, beta float32, od []float32) {
	// 1. Decay.
	for i := 0; i < d; i++ {
		row := i * d
		for c := 0; c < d; c++ {
			S[row+c] *= alpha[c]
		}
	}
	// 2. Predict + 3. delta.
	kv := make([]float32, d)
	for i := 0; i < d; i++ {
		ki := k[i]
		if ki == 0 {
			continue
		}
		row := i * d
		for c := 0; c < d; c++ {
			kv[c] += S[row+c] * ki
		}
	}
	dl := make([]float32, d)
	for c := 0; c < d; c++ {
		dl[c] = beta * (v[c] - kv[c])
	}
	// 4. Rank-1 update.
	for i := 0; i < d; i++ {
		ki := k[i]
		if ki == 0 {
			continue
		}
		row := i * d
		for c := 0; c < d; c++ {
			S[row+c] += ki * dl[c]
		}
	}
	// 5. Readout.
	for c := range od {
		od[c] = 0
	}
	for i := 0; i < d; i++ {
		qi := q[i]
		if qi == 0 {
			continue
		}
		row := i * d
		for c := 0; c < d; c++ {
			od[c] += S[row+c] * qi
		}
	}
}
