package model

import (
	"math"
	"reflect"
	"testing"
)

// fak-test:runtime fast est=5ms lane=default
func TestKeyedUniformLegacyVectors(t *testing.T) {
	for _, tc := range []struct {
		key    uint64
		domain DomainTag
		step   int
		bits   uint32
	}{
		{0, DomainAcceptCoin, 0, 0x3f699ff8},
		{0x123456789abcdef0, DomainBonusToken, 7, 0x3e1ad2c8},
		{^uint64(0), DomainResidual, 31, 0x3f48e466},
	} {
		if got := math.Float32bits(KeyedUniform(tc.key, tc.domain, tc.step)); got != tc.bits {
			t.Fatalf("key %#x domain %#x step %d: bits %#x want %#x", tc.key, tc.domain, tc.step, got, tc.bits)
		}
	}
}

type keyedSampler interface {
	SetRequestKey(requestID string)
	KeyedOn() bool
	VerifyDraftSequenceKeyed(draftTokens []int, pTargets, pDrafts [][]float32) DraftVerificationResult
	VerifyTokenKeyedU(token int, pTarget, pDraft []float32, domain uint64, step int) TokenVerificationResult
	KeyedStepU(domain uint64, step int) (float32, bool)
}

func keyedRequest(t *testing.T, s *RejectionSampler, requestID string) keyedSampler {
	t.Helper()
	ks, ok := any(s).(keyedSampler)
	if !ok {
		t.Fatalf("RejectionSampler does not expose the per-request keyed coin; cannot arm request %q (#13146)", requestID)
	}
	ks.SetRequestKey(requestID)
	if !ks.KeyedOn() {
		t.Fatalf("SetRequestKey(%q) did not arm a keyed stream", requestID)
	}
	return ks
}

const (
	domAccept uint64 = 0x1
	domBonus  uint64 = 0x2
	domResid  uint64 = 0x3
)

func TestKeyedAcceptedTokensSlotInvariant(t *testing.T) {
	draftTokens := []int{1, 2, 3}
	pTargets := [][]float32{
		{0.1, 0.9, 0.0, 0.0}, // pos 0: token 1 alpha 1.0
		{0.0, 0.0, 0.9, 0.1}, // pos 1: token 2 alpha 1.0
		{0.0, 0.0, 0.0, 1.0}, // pos 2: token 3 alpha 1.0
		{0.5, 0.5, 0.0, 0.0}, // bonus distribution
	}
	pDrafts := [][]float32{
		{0.1, 0.9, 0.0, 0.0},
		{0.0, 0.0, 0.9, 0.1},
		{0.0, 0.0, 0.9, 0.1},
	}
	pTargetsReject := [][]float32{
		{0.1, 0.9, 0.0, 0.0},
		{1.0, 0.0, 0.0, 0.0}, // token 2 alpha 0.0 => always rejects
		{0.0, 0.0, 0.0, 1.0},
	}

	runKeyed := func(requestID string, pt [][]float32) DraftVerificationResult {
		s := NewRejectionSampler(nil) // unseeded: identical results prove the key, not luck
		ks := keyedRequest(t, s, requestID)
		return ks.VerifyDraftSequenceKeyed(draftTokens, pt, pDrafts)
	}

	resA := runKeyed("req-abc", pTargetsReject)
	resB := runKeyed("req-abc", pTargetsReject)
	if !reflect.DeepEqual(resA, resB) {
		t.Fatalf("same request key across slots diverged:\n A=%+v\n B=%+v", resA, resB)
	}
	if resA.RejectedAt != 1 || resA.AcceptedCount != 1 {
		t.Fatalf("reject fixture result = %+v, want AcceptedCount 1 / RejectedAt 1", resA)
	}

	allA := runKeyed("req-abc", pTargets)
	allB := runKeyed("req-abc", pTargets)
	if !reflect.DeepEqual(allA, allB) {
		t.Fatalf("all-accepted bonus draw diverged:\n A=%+v\n B=%+v", allA, allB)
	}
	if allA.RejectedAt != -1 || allA.AcceptedCount != 3 {
		t.Fatalf("all-accepted result = %+v, want 3 accepted / RejectedAt -1", allA)
	}

	ksA := keyedRequest(t, NewRejectionSampler(nil), "req-abc")
	uA, okA := ksA.KeyedStepU(domAccept, 0)
	ksX := keyedRequest(t, NewRejectionSampler(nil), "req-xyz")
	uX, okX := ksX.KeyedStepU(domAccept, 0)
	if !okA || !okX {
		t.Fatal("armed sampler reported no keyed step")
	}
	if uA == uX {
		t.Fatal("two distinct request keys produced the same coin at step 0")
	}

	if ks, ok := any(NewRejectionSampler(nil)).(keyedSampler); ok && ks.KeyedOn() {
		t.Fatal("fresh sampler reported KeyedOn() == true")
	}
	clr := keyedRequest(t, NewRejectionSampler(nil), "req-clear")
	if !clr.KeyedOn() {
		t.Fatal("armed sampler reported KeyedOn() == false")
	}
	clr.SetRequestKey("")
	if clr.KeyedOn() {
		t.Fatal("empty request id did not clear the key")
	}
}

func TestKeyedRequestsDoNotCorrelate(t *testing.T) {
	const trials = 20000
	const alpha = 0.5

	draw := func(requestID string, step int) float32 {
		ks := keyedRequest(t, NewRejectionSampler(nil), requestID)
		u, ok := ks.KeyedStepU(domAccept, step)
		if !ok {
			t.Fatalf("sampler for %q reported no keyed step", requestID)
		}
		return u
	}

	if draw("r1", 0) == draw("r2", 0) {
		t.Fatal("two distinct request ids produced the same accept coin at step 0")
	}

	diffSteps := 0
	var accepts1, accepts2 int
	for step := 0; step < trials; step++ {
		u1 := draw("r1", step)
		u2 := draw("r2", step)
		if u1 != u2 {
			diffSteps++
		}
		if u1 <= alpha {
			accepts1++
		}
		if u2 <= alpha {
			accepts2++
		}
	}
	if diffSteps < trials/2 {
		t.Fatalf("only %d/%d steps differed between request keys, want > half", diffSteps, trials)
	}

	rate1 := float64(accepts1) / float64(trials)
	rate2 := float64(accepts2) / float64(trials)
	if rate1 < 0.45 || rate1 > 0.55 {
		t.Fatalf("request r1 accept rate = %g, want within [0.45,0.55] at alpha=0.5", rate1)
	}
	if rate2 < 0.45 || rate2 > 0.55 {
		t.Fatalf("request r2 accept rate = %g, want within [0.45,0.55] at alpha=0.5", rate2)
	}
	if d := rate1 - rate2; d < -0.05 || d > 0.05 {
		t.Fatalf("accept-rate difference = %g, want |rate1-rate2| < 0.05", d)
	}
}

func TestKeyedUniformRangeAndDomains(t *testing.T) {
	for step := 0; step < 1024; step++ {
		ks := keyedRequest(t, NewRejectionSampler(nil), "req-range")
		u, ok := ks.KeyedStepU(domAccept, step)
		if !ok {
			t.Fatal("armed sampler reported no keyed step")
		}
		if u < 0 || u >= 1.0 {
			t.Fatalf("keyed draw step %d = %g, want [0,1)", step, u)
		}
	}
	for step := 0; step < 64; step++ {
		ks := keyedRequest(t, NewRejectionSampler(nil), "req-domain")
		a, _ := ks.KeyedStepU(domAccept, step)
		b, _ := ks.KeyedStepU(domBonus, step)
		c, _ := ks.KeyedStepU(domResid, step)
		if a == b || b == c || a == c {
			t.Fatalf("domain collision at step %d: accept=%g bonus=%g residual=%g", step, a, b, c)
		}
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestKeyedUniform64TargetSampleContract(t *testing.T) {
	keys := []uint64{0, ^uint64(0), 1, 0x123456789abcdef0}
	for _, key := range keys {
		for step := 0; step < 1024; step++ {
			u := KeyedUniform64(key, DomainTargetSample, step)
			if u < 0 || u >= 1 {
				t.Fatalf("key %#x step %d: draw %g outside [0,1)", key, step, u)
			}
			if got := KeyedUniform64(key, DomainTargetSample, step); got != u {
				t.Fatalf("key %#x step %d: replay %g != %g", key, step, got, u)
			}
		}
	}

	const key = uint64(0x71756573742d6b65)
	for step := 0; step < 64; step++ {
		target := KeyedUniform64(key, DomainTargetSample, step)
		for _, domain := range []DomainTag{DomainAcceptCoin, DomainBonusToken, DomainResidual} {
			if target == KeyedUniform64(key, domain, step) {
				t.Fatalf("target-sample domain collided with domain %#x at step %d", domain, step)
			}
		}
	}

	if KeyedUniform64(0, DomainTargetSample, 0) == KeyedUniform64(^uint64(0), DomainTargetSample, 0) {
		t.Fatal("explicit zero and negative-one seed wrapped to the same target-sample draw")
	}
	if got := KeyedUniform64(0xaf55f34f046b4dba, DomainTargetSample, 0); got != 1.0-1.0/9007199254740992.0 {
		t.Fatalf("maximal 53-bit draw = %.17g, want greatest float below one", got)
	}
	if got := KeyedUniform64(key, DomainTargetSample, 0); got == float64(KeyedUniform(key, DomainTargetSample, 0)) {
		t.Fatal("target draw discarded the precision below KeyedUniform's high 24 bits")
	}
}

func TestKeyedSingleTokenResidualsDoNotCollide(t *testing.T) {
	c0 := residualCoin(t, "req-resid", 0)
	c1 := residualCoin(t, "req-resid", 1)
	if c0 == c1 {
		t.Fatalf("residual replacement index for distinct rejected tokens collide: %d == %d", c0, c1)
	}
	if residualCoin(t, "req-resid", 0) != c0 {
		t.Fatal("single-token residual coin not reproducible across samplers with the same key")
	}
}

func residualCoin(t *testing.T, requestID string, token int) int {
	t.Helper()
	ks := keyedRequest(t, NewRejectionSampler(nil), requestID)
	var target, draft []float32
	if token == 0 {
		target = []float32{0.0, 0.5, 0.5}
		draft = []float32{1.0, 0.0, 0.0}
	} else {
		target = []float32{0.5, 0.0, 0.5}
		draft = []float32{0.0, 1.0, 0.0}
	}
	return ks.VerifyTokenKeyedU(token, target, draft, domResid, token).ReplacementToken
}
