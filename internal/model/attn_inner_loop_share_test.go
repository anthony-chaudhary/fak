package model

import (
	"math"
	"os"
	"strings"
	"testing"
)

const attnInnerLoopShareProfileEnv = "FAK_ATTN_SHARE_MEASURE"

const (
	routineAttnSharePrefillLen   = 16
	routineAttnShareDecodePrompt = 16
	routineAttnShareDecodeSteps  = 2

	explicitAttnSharePrefillLen   = 384
	explicitAttnShareDecodePrompt = 384
	explicitAttnShareDecodeSteps  = 24
)

type attnInnerLoopShareWorkload struct {
	prefillLen   int
	decodePrompt int
	decodeSteps  int
	isExplicit   bool
	skip         bool
	skipReason   string
}

func resolveAttnInnerLoopShareWorkload(envVal string, short bool) attnInnerLoopShareWorkload {
	norm := strings.ToLower(strings.TrimSpace(envVal))
	isExplicit := false
	switch norm {
	case "1", "true", "yes", "on":
		isExplicit = true
	}

	if isExplicit {
		if short {
			return attnInnerLoopShareWorkload{
				prefillLen:   explicitAttnSharePrefillLen,
				decodePrompt: explicitAttnShareDecodePrompt,
				decodeSteps:  explicitAttnShareDecodeSteps,
				isExplicit:   true,
				skip:         true,
				skipReason:   "skipping explicit long CPU attention profiling workload under -short",
			}
		}
		return attnInnerLoopShareWorkload{
			prefillLen:   explicitAttnSharePrefillLen,
			decodePrompt: explicitAttnShareDecodePrompt,
			decodeSteps:  explicitAttnShareDecodeSteps,
			isExplicit:   true,
		}
	}

	return attnInnerLoopShareWorkload{
		prefillLen:   routineAttnSharePrefillLen,
		decodePrompt: routineAttnShareDecodePrompt,
		decodeSteps:  routineAttnShareDecodeSteps,
		isExplicit:   false,
	}
}

const attnBenchHeadDim = 128

func makeAttnHeadVecs(hd, nKeys int) (qh []float32, keys [][]float32) {
	qh = make([]float32, hd)
	for d := 0; d < hd; d++ {
		qh[d] = float32(math.Sin(float64(d)*0.13+0.4)) * 0.7
	}
	keys = make([][]float32, nKeys)
	for j := 0; j < nKeys; j++ {
		kh := make([]float32, hd)
		for d := 0; d < hd; d++ {
			kh[d] = float32(math.Cos(float64(d)*0.071+float64(j)*0.017)) * 0.9
		}
		keys[j] = kh
	}
	return qh, keys
}

func opShare(p *Profile, class string) (timePct float64, macs int64, found bool) {
	for i := range p.Stats {
		if p.Stats[i].Class == class {
			return p.Stats[i].TimePct, p.Stats[i].MACs, true
		}
	}
	return 0, 0, false
}

func attnShareModel() *Model {
	return NewSynthetic(Config{
		HiddenSize:       512,
		NumLayers:        4,
		NumHeads:         8,
		NumKVHeads:       2,
		HeadDim:          64,
		IntermediateSize: 1376,
		VocabSize:        2048,
		RMSNormEps:       1e-5,
		RopeTheta:        10000,
		EOSTokenID:       -1,
	})
}

func TestAttnInnerLoopShareIsMeasured(t *testing.T) {
	wl := resolveAttnInnerLoopShareWorkload(os.Getenv(attnInnerLoopShareProfileEnv), testing.Short())
	if wl.skip {
		t.Skip(wl.skipReason)
	}

	m := attnShareModel()

	pp := m.ProfilePrefill(wl.prefillLen)
	attnPctP, attnMACsP, okP := opShare(pp, opAttn)
	if !okP {
		t.Fatalf("prefill profile did not attribute the %q op-class — attention share unmeasured", opAttn)
	}
	if attnMACsP <= 0 {
		t.Fatalf("prefill attn MACs = %d, want > 0 (the inner loop must do real work to have a share)", attnMACsP)
	}
	if attnPctP < 0 || attnPctP > 100 {
		t.Fatalf("prefill attn time share = %.2f%%, outside [0,100] — profiler attribution broken", attnPctP)
	}

	pd := m.ProfileDecode(wl.decodePrompt, wl.decodeSteps)
	attnPctD, attnMACsD, okD := opShare(pd, opAttn)
	if !okD {
		t.Fatalf("decode profile did not attribute the %q op-class — attention share unmeasured", opAttn)
	}
	if attnMACsD <= 0 {
		t.Fatalf("decode attn MACs = %d, want > 0", attnMACsD)
	}
	if attnPctD < 0 || attnPctD > 100 {
		t.Fatalf("decode attn time share = %.2f%%, outside [0,100]", attnPctD)
	}

	macFrac := func(macs int64, total int64) float64 {
		if total == 0 {
			return 0
		}
		return 100 * float64(macs) / float64(total)
	}
	oprojP, _, _ := opShare(pp, opOProj)
	qkvP, _, _ := opShare(pp, opQKVProj)
	t.Logf("#1129 MEASURE prefill P=%d: attn MAC=%.1f%% time=%.1f%% (MACs=%d) | qkv_proj time=%.1f%% o_proj time=%.1f%% bottleneck=%q",
		wl.prefillLen, macFrac(attnMACsP, pp.TotalMACs), attnPctP, attnMACsP, qkvP, oprojP, pp.Bottleneck)
	t.Logf("#1129 MEASURE decode  P=%d steps=%d: attn MAC=%.1f%% time=%.1f%% (MACs=%d) bottleneck=%q",
		wl.decodePrompt, wl.decodeSteps, macFrac(attnMACsD, pd.TotalMACs), attnPctD, attnMACsD, pd.Bottleneck)
	if !wl.isExplicit {
		t.Logf("routine bounded witness executed (prefill=%d, decodePrompt=%d, decodeSteps=%d); set %s=1 to run full measurement",
			wl.prefillLen, wl.decodePrompt, wl.decodeSteps, attnInnerLoopShareProfileEnv)
	}
	t.Logf("#1129 AUTHORITATIVE real-model shares (MODEL-BASELINE-RESULTS.md Act 5, SmolLM2-135M, WSL-16t): attn ~23-27%% of PREFILL; ~1.2%% of DECODE (L2-resident KV → latency-bound, not a compute cliff)")
	t.Logf("#1129 VERDICT: leave the scalar f32 default; Go-ILP/fdot is marginal + spends bit-exact tolerance; flash-tiling is the real lever → its own algorithm issue. See file header.")
}

func TestAttnScoreDotFdotWithinOracleTol(t *testing.T) {
	const nKeys = 512
	qh, keys := makeAttnHeadVecs(attnBenchHeadDim, nKeys)

	var maxAbs float64
	var anyDiff bool
	var dotSS, fSS, cross float64 // for cosine between the two score vectors
	for j := 0; j < nKeys; j++ {
		sScalar := dot(qh, keys[j])
		sILP := fdot(qh, keys[j])
		d := math.Abs(float64(sScalar - sILP))
		if d > maxAbs {
			maxAbs = d
		}
		if sScalar != sILP {
			anyDiff = true
		}
		dotSS += float64(sScalar) * float64(sScalar)
		fSS += float64(sILP) * float64(sILP)
		cross += float64(sScalar) * float64(sILP)
	}
	cos := cross / (math.Sqrt(dotSS) * math.Sqrt(fSS))

	if maxAbs >= 0.05 {
		t.Fatalf("fdot score-dot drifts max|Δ|=%.3e from scalar dot — NOT inside the <0.05 oracle tolerance", maxAbs)
	}
	if cos < 0.999999 {
		t.Fatalf("fdot vs scalar score-vector cosine=%.8f < 0.999999 — reassociation changed the scores materially", cos)
	}
	t.Logf("#1129 Go-ILP score-dot: fdot vs scalar dot over %d keys (hd=%d): cosine=%.8f max|Δ|=%.3e not-bit-exact=%v",
		nKeys, attnBenchHeadDim, cos, maxAbs, anyDiff)
}

func BenchmarkAttnScoreDotScalar(b *testing.B) {
	const nKeys = 512
	qh, keys := makeAttnHeadVecs(attnBenchHeadDim, nKeys)
	b.ResetTimer()
	var sink float32
	for i := 0; i < b.N; i++ {
		for j := 0; j < nKeys; j++ {
			sink += dot(qh, keys[j])
		}
	}
	_ = sink
}

func BenchmarkAttnScoreDotILP(b *testing.B) {
	const nKeys = 512
	qh, keys := makeAttnHeadVecs(attnBenchHeadDim, nKeys)
	b.ResetTimer()
	var sink float32
	for i := 0; i < b.N; i++ {
		for j := 0; j < nKeys; j++ {
			sink += fdot(qh, keys[j])
		}
	}
	_ = sink
}

func BenchmarkAttnWeightedSum(b *testing.B) {
	const nKeys = 512
	hd := attnBenchHeadDim
	_, vals := makeAttnHeadVecs(hd, nKeys)
	weights := make([]float32, nKeys)
	for j := range weights {
		weights[j] = float32(1.0 / float64(nKeys)) // post-softmax-ish
	}
	o := make([]float32, hd)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for d := range o {
			o[d] = 0
		}
		for j := 0; j < nKeys; j++ {
			w := weights[j]
			vh := vals[j]
			for d := 0; d < hd; d++ {
				o[d] += w * vh[d]
			}
		}
	}
	_ = o
}

func TestAttnInnerLoopShareWorkloadRouting(t *testing.T) {
	cases := []struct {
		name         string
		envVal       string
		short        bool
		wantPrefill  int
		wantPrompt   int
		wantSteps    int
		wantExplicit bool
		wantSkip     bool
		wantReason   string
	}{
		{
			name:         "default empty env non-short",
			envVal:       "",
			short:        false,
			wantPrefill:  routineAttnSharePrefillLen,
			wantPrompt:   routineAttnShareDecodePrompt,
			wantSteps:    routineAttnShareDecodeSteps,
			wantExplicit: false,
			wantSkip:     false,
		},
		{
			name:         "default empty env short",
			envVal:       "",
			short:        true,
			wantPrefill:  routineAttnSharePrefillLen,
			wantPrompt:   routineAttnShareDecodePrompt,
			wantSteps:    routineAttnShareDecodeSteps,
			wantExplicit: false,
			wantSkip:     false,
		},
		{
			name:         "explicit 1 non-short",
			envVal:       "1",
			short:        false,
			wantPrefill:  explicitAttnSharePrefillLen,
			wantPrompt:   explicitAttnShareDecodePrompt,
			wantSteps:    explicitAttnShareDecodeSteps,
			wantExplicit: true,
			wantSkip:     false,
		},
		{
			name:         "explicit 1 short",
			envVal:       "1",
			short:        true,
			wantPrefill:  explicitAttnSharePrefillLen,
			wantPrompt:   explicitAttnShareDecodePrompt,
			wantSteps:    explicitAttnShareDecodeSteps,
			wantExplicit: true,
			wantSkip:     true,
			wantReason:   "skipping explicit long CPU attention profiling workload under -short",
		},
		{
			name:         "truthy variant true",
			envVal:       "true",
			short:        false,
			wantPrefill:  explicitAttnSharePrefillLen,
			wantPrompt:   explicitAttnShareDecodePrompt,
			wantSteps:    explicitAttnShareDecodeSteps,
			wantExplicit: true,
			wantSkip:     false,
		},
		{
			name:         "truthy variant YES with whitespace",
			envVal:       "  YES  ",
			short:        false,
			wantPrefill:  explicitAttnSharePrefillLen,
			wantPrompt:   explicitAttnShareDecodePrompt,
			wantSteps:    explicitAttnShareDecodeSteps,
			wantExplicit: true,
			wantSkip:     false,
		},
		{
			name:         "truthy variant On",
			envVal:       "On",
			short:        false,
			wantPrefill:  explicitAttnSharePrefillLen,
			wantPrompt:   explicitAttnShareDecodePrompt,
			wantSteps:    explicitAttnShareDecodeSteps,
			wantExplicit: true,
			wantSkip:     false,
		},
		{
			name:         "falsy 0",
			envVal:       "0",
			short:        false,
			wantPrefill:  routineAttnSharePrefillLen,
			wantPrompt:   routineAttnShareDecodePrompt,
			wantSteps:    routineAttnShareDecodeSteps,
			wantExplicit: false,
			wantSkip:     false,
		},
		{
			name:         "falsy false",
			envVal:       "false",
			short:        false,
			wantPrefill:  routineAttnSharePrefillLen,
			wantPrompt:   routineAttnShareDecodePrompt,
			wantSteps:    routineAttnShareDecodeSteps,
			wantExplicit: false,
			wantSkip:     false,
		},
		{
			name:         "falsy no",
			envVal:       "no",
			short:        false,
			wantPrefill:  routineAttnSharePrefillLen,
			wantPrompt:   routineAttnShareDecodePrompt,
			wantSteps:    routineAttnShareDecodeSteps,
			wantExplicit: false,
			wantSkip:     false,
		},
		{
			name:         "falsy off",
			envVal:       "off",
			short:        false,
			wantPrefill:  routineAttnSharePrefillLen,
			wantPrompt:   routineAttnShareDecodePrompt,
			wantSteps:    routineAttnShareDecodeSteps,
			wantExplicit: false,
			wantSkip:     false,
		},
		{
			name:         "falsy invalid",
			envVal:       "invalid",
			short:        false,
			wantPrefill:  routineAttnSharePrefillLen,
			wantPrompt:   routineAttnShareDecodePrompt,
			wantSteps:    routineAttnShareDecodeSteps,
			wantExplicit: false,
			wantSkip:     false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			wl := resolveAttnInnerLoopShareWorkload(tc.envVal, tc.short)
			if wl.prefillLen != tc.wantPrefill {
				t.Errorf("prefillLen = %d, want %d", wl.prefillLen, tc.wantPrefill)
			}
			if wl.decodePrompt != tc.wantPrompt {
				t.Errorf("decodePrompt = %d, want %d", wl.decodePrompt, tc.wantPrompt)
			}
			if wl.decodeSteps != tc.wantSteps {
				t.Errorf("decodeSteps = %d, want %d", wl.decodeSteps, tc.wantSteps)
			}
			if wl.isExplicit != tc.wantExplicit {
				t.Errorf("isExplicit = %v, want %v", wl.isExplicit, tc.wantExplicit)
			}
			if wl.skip != tc.wantSkip {
				t.Errorf("skip = %v, want %v", wl.skip, tc.wantSkip)
			}
			if tc.wantReason != "" && wl.skipReason != tc.wantReason {
				t.Errorf("skipReason = %q, want %q", wl.skipReason, tc.wantReason)
			}
		})
	}
}
