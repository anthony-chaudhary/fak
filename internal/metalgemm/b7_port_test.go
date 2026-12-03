package metalgemm

import (
	"math"
	"testing"
)

func TestB7GDNReplayStateEqualityAndLiftedCap(t *testing.T) {
	const (
		heads    = 2
		headDim  = 4
		winToks  = 8 // > legacy 4-token cap
		accepted = 6
	)

	cfgSeq := GDNReplayConfig{
		MaxVerifyTokens:  winToks,
		MaxTapeBytes:     1 << 20,
		StateOnly:        false,
		ReuseWindowGBeta: false,
		AsyncEarlySubmit: false,
	}
	cfgUpgraded := GDNReplayConfig{
		MaxVerifyTokens:  winToks,
		MaxTapeBytes:     1 << 20,
		StateOnly:        true,
		ReuseWindowGBeta: true,
		AsyncEarlySubmit: true,
	}

	q := make([]float32, winToks*heads*headDim)
	k := make([]float32, winToks*heads*headDim)
	v := make([]float32, winToks*heads*headDim)
	rawA := make([]float32, winToks*heads)
	rawB := make([]float32, winToks*heads)
	g := make([]float32, winToks*heads)
	beta := make([]float32, winToks*heads)

	for i := range q {
		q[i] = float32((i%7)-3) * 0.1
		k[i] = float32((i%5)-2) * 0.15
		v[i] = float32((i%9)-4) * 0.12
	}
	for i := range rawA {
		rawA[i] = -0.05 * float32((i%4)+1)
		rawB[i] = 0.3 * float32((i%3)-1)
		g[i] = float32(math.Exp(float64(rawA[i])))
		beta[i] = float32(1.0 / (1.0 + math.Exp(-float64(rawB[i]))))
	}

	win := GDNReplayWindow{
		WindowTokens: winToks,
		Heads:        heads,
		HeadDim:      headDim,
		Q:            q,
		K:            k,
		V:            v,
		G:            g,
		Beta:         beta,
		RawA:         rawA,
		RawB:         rawB,
	}

	baseState := make([]float32, heads*headDim*headDim)
	for i := range baseState {
		baseState[i] = float32(i%5) * 0.05
	}

	seqState := make([]float32, len(baseState))
	seqCore := make([]float32, accepted*heads*headDim)
	rSeq, err := CommitPrefixGDNReplay(cfgSeq, win, accepted, baseState, seqState, seqCore)
	if err != nil {
		t.Fatalf("sequential replay failed: %v", err)
	}
	if rSeq.StateOnly || rSeq.ReusedGBeta || rSeq.AsyncSubmitted {
		t.Fatalf("unexpected flags in sequential receipt: %+v", rSeq)
	}

	upState := make([]float32, len(baseState))
	rUp, err := CommitPrefixGDNReplay(cfgUpgraded, win, accepted, baseState, upState, nil)
	if err != nil {
		t.Fatalf("upgraded state-only replay failed: %v", err)
	}
	if !rUp.StateOnly || !rUp.ReusedGBeta || !rUp.AsyncSubmitted || rUp.AcceptedTokens != accepted {
		t.Fatalf("unexpected upgraded receipt: %+v", rUp)
	}

	for i := range seqState {
		if diff := math.Abs(float64(seqState[i] - upState[i])); diff > 1e-6 {
			t.Fatalf("state mismatch at %d: seq=%v upgraded=%v diff=%v", i, seqState[i], upState[i], diff)
		}
	}
}

func TestB7GDNReplayRejectsBoundsAndTapeBudget(t *testing.T) {
	cfg := DefaultGDNReplayConfig()
	win := GDNReplayWindow{
		WindowTokens: 4,
		Heads:        1,
		HeadDim:      2,
		Q:            make([]float32, 8),
		K:            make([]float32, 8),
		V:            make([]float32, 8),
		G:            make([]float32, 4),
		Beta:         make([]float32, 4),
	}
	base := make([]float32, 4)
	out := make([]float32, 4)

	if _, err := CommitPrefixGDNReplay(cfg, win, 0, base, out, nil); err == nil {
		t.Fatal("expected error for accepted=0")
	}
	if _, err := CommitPrefixGDNReplay(cfg, win, 5, base, out, nil); err == nil {
		t.Fatal("expected error for accepted > WindowTokens")
	}

	tightCfg := cfg
	tightCfg.MaxTapeBytes = 16
	if _, err := CommitPrefixGDNReplay(tightCfg, win, 2, base, out, nil); err == nil {
		t.Fatal("expected error when tape bytes exceed MaxTapeBytes")
	}
}
