package model

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
	"sync"
)

type MTPHead struct {
	Weights map[string][]float32
	FC      []float32
	Norm    []float32
	Layers  map[string][]float32
}

// NewMTPHead constructs an MTPHead from isolated mtp.* weights.
func NewMTPHead(weights map[string][]float32) *MTPHead {
	h := &MTPHead{
		Weights: make(map[string][]float32, len(weights)),
		Layers:  make(map[string][]float32),
	}
	for k, v := range weights {
		copied := append([]float32(nil), v...)
		h.Weights[k] = copied
		if strings.HasPrefix(k, "mtp.layers.") {
			h.Layers[k] = copied
		}
	}
	if fc, ok := h.Weights["mtp.fc.weight"]; ok {
		h.FC = fc
	}
	if norm, ok := h.Weights["mtp.norm.weight"]; ok {
		h.Norm = norm
	}
	return h
}

func IsolateMTPHead(weights map[string][]float32) (*MTPHead, map[string][]float32) {
	mtpWeights := make(map[string][]float32)
	trunkWeights := make(map[string][]float32)
	for k, v := range weights {
		if strings.HasPrefix(k, "mtp.") {
			mtpWeights[k] = v
		} else {
			trunkWeights[k] = v
		}
	}
	return NewMTPHead(mtpWeights), trunkWeights
}

// ExtractMTPHead extracts all "mtp.*" keys from weights into a dedicated MTPHead.
func ExtractMTPHead(weights map[string][]float32) *MTPHead {
	head, _ := IsolateMTPHead(weights)
	return head
}

func InjectMTPHead(trunkWeights map[string][]float32, head *MTPHead) map[string][]float32 {
	headLen := 0
	if head != nil {
		headLen = len(head.Weights)
	}
	out := make(map[string][]float32, len(trunkWeights)+headLen)
	for k, v := range trunkWeights {
		out[k] = append([]float32(nil), v...)
	}
	if head != nil {
		for k, v := range head.Weights {
			out[k] = append([]float32(nil), v...)
		}
	}
	return out
}

// isTrunkNormKey reports whether a weight tensor name belongs to trunk normalization.
func isTrunkNormKey(name string) bool {
	if strings.HasPrefix(name, "mtp.") {
		return false
	}
	lower := strings.ToLower(name)
	if strings.Contains(lower, "norm") {
		return strings.HasSuffix(lower, ".weight") ||
			strings.HasSuffix(lower, "_weight") ||
			!strings.Contains(lower, ".")
	}
	return false
}

func shouldShiftNorm(data []float32) bool {
	if len(data) == 0 {
		return false
	}
	var sum float64
	for _, x := range data {
		sum += float64(x)
	}
	mean := sum / float64(len(data))
	if mean >= 0.6 && mean <= 1.4 {
		return false
	}
	return true
}

func SanitizeTrunkNorms(weights map[string][]float32) map[string][]float32 {
	// 1. Isolate MTP keys to prevent them from interfering with trunk norm sanitization.
	_, trunk := IsolateMTPHead(weights)

	out := make(map[string][]float32, len(trunk))
	for k, v := range trunk {
		copied := append([]float32(nil), v...)
		if isTrunkNormKey(k) {
			if shouldShiftNorm(copied) {
				for i := range copied {
					copied[i] += 1.0
				}
			}
		}
		out[k] = copied
	}
	return out
}

type RejectionSampler struct {
	mu            sync.Mutex
	totalDrafted  int64
	totalAccepted int64
	totalRejected int64
	randSource    func() float32
	requestKey    uint64 // per-request RNG identity; 0 means no key (legacy path)
	keyed         bool   // true when a keyed stream is armed
	keyedDraws    int    // monotonic per-request draw counter for the legacy keyed seam
}

func NewRejectionSampler(randSource func() float32) *RejectionSampler {
	if randSource == nil {
		randSource = rand.Float32
	}
	return &RejectionSampler{
		randSource: randSource,
	}
}

func (s *RejectionSampler) AcceptanceProbability(pTarget, pDraft float32) float32 {
	if pDraft <= 0 {
		if pTarget > 0 {
			return 1.0
		}
		return 0.0
	}
	ratio := pTarget / pDraft
	if ratio > 1.0 {
		return 1.0
	}
	if ratio < 0.0 {
		return 0.0
	}
	return ratio
}

func (s *RejectionSampler) ResidualDistribution(pTarget, pDraft []float32) []float32 {
	n := len(pTarget)
	if len(pDraft) < n {
		n = len(pDraft)
	}
	residual := make([]float32, n)
	var sum float64
	for i := 0; i < n; i++ {
		diff := float64(pTarget[i]) - float64(pDraft[i])
		if diff > 0 {
			residual[i] = float32(diff)
			sum += diff
		} else {
			residual[i] = 0
		}
	}
	if sum <= 1e-12 {
		copyDist := make([]float32, n)
		copy(copyDist, pTarget[:n])
		return copyDist
	}
	invSum := float32(1.0 / sum)
	var checkSum float32
	for i := range residual {
		residual[i] *= invSum
		checkSum += residual[i]
	}
	if len(residual) > 0 && checkSum > 0 && math.Abs(float64(checkSum-1.0)) > 1e-7 {
		residual[len(residual)-1] += (1.0 - checkSum)
	}
	return residual
}

// SampleFromDistribution draws a token index according to dist using r in [0, 1).
func (s *RejectionSampler) SampleFromDistribution(dist []float32, r float32) int {
	if len(dist) == 0 {
		return 0
	}
	if r < 0 {
		r = 0
	}
	if r >= 1.0 {
		r = 0.9999999
	}
	var cum float32
	for i, p := range dist {
		cum += p
		if r < cum {
			return i
		}
	}
	return len(dist) - 1
}

func (s *RejectionSampler) Sample(dist []float32) int {
	key, keyed, step := s.nextKeyedStep()
	if !keyed {
		return s.SampleFromDistribution(dist, s.randSource())
	}
	return s.SampleFromDistribution(dist, KeyedUniform(key, DomainBonusToken, step))
}

// TokenVerificationResult holds the outcome of verifying one draft token.
type TokenVerificationResult struct {
	Accepted         bool
	DraftToken       int
	ReplacementToken int
	AcceptProb       float32
	ResidualDist     []float32
}

func (s *RejectionSampler) VerifyToken(token int, pTarget, pDraft []float32, randVal float32) TokenVerificationResult {
	s.mu.Lock()
	s.totalDrafted++
	s.mu.Unlock()

	if randVal < 0 {
		if key, keyed, step := s.nextKeyedStep(); keyed {
			randVal = KeyedUniform(key, DomainAcceptCoin, step)
		} else {
			randVal = s.randSource()
		}
	}

	pT := float32(0)
	if token >= 0 && token < len(pTarget) {
		pT = pTarget[token]
	}
	pD := float32(0)
	if token >= 0 && token < len(pDraft) {
		pD = pDraft[token]
	}

	alpha := s.AcceptanceProbability(pT, pD)
	if randVal <= alpha {
		s.mu.Lock()
		s.totalAccepted++
		s.mu.Unlock()
		return TokenVerificationResult{
			Accepted:   true,
			DraftToken: token,
			AcceptProb: alpha,
		}
	}

	s.mu.Lock()
	s.totalRejected++
	s.mu.Unlock()

	residual := s.ResidualDistribution(pTarget, pDraft)
	replacement := s.Sample(residual)

	return TokenVerificationResult{
		Accepted:         false,
		DraftToken:       token,
		ReplacementToken: replacement,
		AcceptProb:       alpha,
		ResidualDist:     residual,
	}
}

// DraftVerificationResult summarizes the outcome of verifying a sequence of draft tokens.
type DraftVerificationResult struct {
	AcceptedTokens   []int
	BonusToken       int
	AcceptedCount    int
	TotalDrafted     int
	RejectedAt       int // -1 if all accepted
	ReplacementToken int // valid if RejectedAt >= 0
}

func (s *RejectionSampler) VerifyDraftSequence(
	draftTokens []int,
	pTargets [][]float32,
	pDrafts [][]float32,
	randVals []float32,
) DraftVerificationResult {
	k := len(draftTokens)
	res := DraftVerificationResult{
		AcceptedTokens: make([]int, 0, k),
		RejectedAt:     -1,
		TotalDrafted:   k,
	}

	for i := 0; i < k; i++ {
		r := float32(-1)
		if i < len(randVals) {
			r = randVals[i]
		}
		var targetDist, draftDist []float32
		if i < len(pTargets) {
			targetDist = pTargets[i]
		}
		if i < len(pDrafts) {
			draftDist = pDrafts[i]
		}

		ver := s.VerifyToken(draftTokens[i], targetDist, draftDist, r)
		if ver.Accepted {
			res.AcceptedTokens = append(res.AcceptedTokens, draftTokens[i])
			res.AcceptedCount++
		} else {
			res.RejectedAt = i
			res.ReplacementToken = ver.ReplacementToken
			break
		}
	}

	// If all accepted and an extra target distribution is supplied, sample the bonus token.
	if res.RejectedAt == -1 {
		if len(pTargets) > k {
			res.BonusToken = s.Sample(pTargets[k])
		} else if len(pTargets) > 0 {
			res.BonusToken = s.Sample(pTargets[len(pTargets)-1])
		}
	}

	return res
}

func (s *RejectionSampler) SetRequestKey(requestID string) {
	key := HashRequestID(requestID)
	s.mu.Lock()
	s.requestKey = key
	s.keyed = key != 0
	s.keyedDraws = 0
	s.mu.Unlock()
}

// KeyedOn reports whether a keyed stream is armed.
func (s *RejectionSampler) KeyedOn() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.keyed
}

func (s *RejectionSampler) VerifyDraftSequenceKeyedStep(domain DomainTag, step int) (float32, bool) {
	key, keyed := s.keyState()
	if !keyed {
		return 0, false
	}
	return KeyedUniform(key, domain, step), true
}

func (s *RejectionSampler) KeyedStep(domain DomainTag, step int) (float32, bool) {
	return s.VerifyDraftSequenceKeyedStep(domain, step)
}

func (s *RejectionSampler) KeyedStepU(domain uint64, step int) (float32, bool) {
	return s.VerifyDraftSequenceKeyedStep(DomainTag(domain), step)
}

// VerifyTokenKeyedU is VerifyTokenKeyed taking the domain as a plain uint64.
func (s *RejectionSampler) VerifyTokenKeyedU(token int, pTarget, pDraft []float32, domain uint64, step int) TokenVerificationResult {
	return s.VerifyTokenKeyed(token, pTarget, pDraft, DomainTag(domain), step)
}

// keyState returns the armed key and whether a keyed stream is active.
func (s *RejectionSampler) keyState() (uint64, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.requestKey, s.keyed
}

func (s *RejectionSampler) nextKeyedStep() (uint64, bool, int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.keyed {
		return 0, false, 0
	}
	step := s.keyedDraws
	s.keyedDraws++
	return s.requestKey, true, step
}

func (s *RejectionSampler) SampleKeyed(dist []float32, domain DomainTag, step int) int {
	key, keyed := s.keyState()
	if !keyed {
		return s.Sample(dist)
	}
	return s.SampleFromDistribution(dist, KeyedUniform(key, domain, step))
}

func (s *RejectionSampler) VerifyTokenKeyed(token int, pTarget, pDraft []float32, domain DomainTag, step int) TokenVerificationResult {
	key, keyed := s.keyState()
	if !keyed {
		return s.VerifyToken(token, pTarget, pDraft, -1)
	}
	return s.verifyTokenWithCoin(token, pTarget, pDraft, KeyedUniform(key, domain, step))
}

func (s *RejectionSampler) verifyTokenWithCoin(token int, pTarget, pDraft []float32, coin float32) TokenVerificationResult {
	s.mu.Lock()
	s.totalDrafted++
	s.mu.Unlock()

	pT := float32(0)
	if token >= 0 && token < len(pTarget) {
		pT = pTarget[token]
	}
	pD := float32(0)
	if token >= 0 && token < len(pDraft) {
		pD = pDraft[token]
	}

	alpha := s.AcceptanceProbability(pT, pD)
	if coin <= alpha {
		s.mu.Lock()
		s.totalAccepted++
		s.mu.Unlock()
		return TokenVerificationResult{
			Accepted:   true,
			DraftToken: token,
			AcceptProb: alpha,
		}
	}

	s.mu.Lock()
	s.totalRejected++
	s.mu.Unlock()

	residual := s.ResidualDistribution(pTarget, pDraft)
	replacement := s.SampleFromDistribution(residual, s.nextResidualCoin(token))

	return TokenVerificationResult{
		Accepted:         false,
		DraftToken:       token,
		ReplacementToken: replacement,
		AcceptProb:       alpha,
		ResidualDist:     residual,
	}
}

func (s *RejectionSampler) nextResidualCoin(token int) float32 {
	key, keyed := s.keyState()
	if keyed {
		return KeyedUniform(key, DomainResidual, token+1)
	}
	return s.randSource()
}

func (s *RejectionSampler) VerifyDraftSequenceKeyed(
	draftTokens []int,
	pTargets [][]float32,
	pDrafts [][]float32,
) DraftVerificationResult {
	key, keyed := s.keyState()
	if !keyed {
		return s.VerifyDraftSequence(draftTokens, pTargets, pDrafts, nil)
	}

	k := len(draftTokens)
	res := DraftVerificationResult{
		AcceptedTokens: make([]int, 0, k),
		RejectedAt:     -1,
		TotalDrafted:   k,
	}

	for i := 0; i < k; i++ {
		var targetDist, draftDist []float32
		if i < len(pTargets) {
			targetDist = pTargets[i]
		}
		if i < len(pDrafts) {
			draftDist = pDrafts[i]
		}

		ver := s.verifyTokenWithCoin(draftTokens[i], targetDist, draftDist, KeyedUniform(key, DomainAcceptCoin, i))
		if ver.Accepted {
			res.AcceptedTokens = append(res.AcceptedTokens, draftTokens[i])
			res.AcceptedCount++
		} else {
			res.RejectedAt = i
			res.ReplacementToken = s.SampleKeyed(ver.ResidualDist, DomainResidual, i)
			break
		}
	}

	if res.RejectedAt == -1 {
		if len(pTargets) > k {
			res.BonusToken = s.SampleKeyed(pTargets[k], DomainBonusToken, k)
		} else if len(pTargets) > 0 {
			res.BonusToken = s.SampleKeyed(pTargets[len(pTargets)-1], DomainBonusToken, len(pTargets)-1)
		}
	}

	return res
}

// AcceptanceRate returns the fraction of drafted tokens that were accepted.
func (s *RejectionSampler) AcceptanceRate() float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	total := s.totalAccepted + s.totalRejected
	if total == 0 {
		return 0.0
	}
	return float64(s.totalAccepted) / float64(total)
}

// Stats returns the raw drafted, accepted, and rejected counts alongside acceptance rate.
func (s *RejectionSampler) Stats() (totalDrafted, totalAccepted, totalRejected int64, acceptanceRate float64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	total := s.totalAccepted + s.totalRejected
	var rate float64
	if total > 0 {
		rate = float64(s.totalAccepted) / float64(total)
	}
	return s.totalDrafted, s.totalAccepted, s.totalRejected, rate
}

// Reset clears the acceptance statistics.
func (s *RejectionSampler) Reset() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.totalDrafted = 0
	s.totalAccepted = 0
	s.totalRejected = 0
}

func (s *RejectionSampler) EffectiveDistribution(pTarget, pDraft []float32) []float32 {
	n := len(pTarget)
	if len(pDraft) < n {
		n = len(pDraft)
	}
	effective := make([]float32, n)
	var alphaTotal float64
	for i := 0; i < n; i++ {
		pT := float64(pTarget[i])
		pD := float64(pDraft[i])
		alphaTotal += math.Min(pT, pD)
	}
	residual := s.ResidualDistribution(pTarget, pDraft)
	probReject := 1.0 - alphaTotal
	if probReject < 0 {
		probReject = 0
	}
	for i := 0; i < n; i++ {
		pT := float64(pTarget[i])
		pD := float64(pDraft[i])
		var acceptMass float64
		if pD > 0 {
			acceptProb := math.Min(1.0, pT/pD)
			acceptMass = pD * acceptProb
		}
		residualMass := probReject * float64(residual[i])
		effective[i] = float32(acceptMass + residualMass)
	}
	return effective
}

func (s *RejectionSampler) VerifyDistributionConsistency(pTarget, pDraft []float32, tol float32) error {
	effective := s.EffectiveDistribution(pTarget, pDraft)
	for i := range effective {
		diff := float32(math.Abs(float64(effective[i] - pTarget[i])))
		if diff > tol {
			return fmt.Errorf("model: distribution inconsistency at token %d: target=%g effective=%g diff=%g > tol=%g",
				i, pTarget[i], effective[i], diff, tol)
		}
	}
	return nil
}
