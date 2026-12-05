package model

import "hash/fnv"

type DomainTag uint64

const (
	DomainAcceptCoin   DomainTag = 0x1
	DomainBonusToken   DomainTag = 0x2
	DomainResidual     DomainTag = 0x3
	DomainTargetSample DomainTag = 0x4
)

func HashRequestID(requestID string) uint64 {
	if requestID == "" {
		return 0
	}
	h := fnv.New64a()
	_, _ = h.Write([]byte(requestID))
	return h.Sum64()
}

func KeyedUniform(requestHash uint64, domain DomainTag, step int) float32 {
	u := keyedUniformWord(requestHash, domain, step)
	return float32(u>>40) * (1.0 / 16777216.0)
}

func KeyedUniform64(requestHash uint64, domain DomainTag, step int) float64 {
	u := keyedUniformWord(requestHash, domain, step)
	return float64(u>>11) * (1.0 / 9007199254740992.0)
}

func keyedUniformWord(requestHash uint64, domain DomainTag, step int) uint64 {
	seed := requestHash ^ uint64(domain) ^ (uint64(step+1) * SplitMixConstant)
	return SplitMix64(seed)
}
