package ggufload

// GPUFamily identifies a coarse GPU architecture family for FA-vec tuning lookup.
type GPUFamily string

const (
	GPUFamilyApple9 GPUFamily = "apple9"
	GPUFamilyOther  GPUFamily = "other"
)

// FAVecTuningKey indexes a tuned FA-vec configuration bucket.
type FAVecTuningKey struct {
	Family    GPUFamily
	KVLen     int
	QueryRows int
}

// FAVecTuningConfig holds threadgroup/simdgroup parameters for FA-vec.
type FAVecTuningConfig struct {
	NSG  int
	NWG  int
	Name string
}

var baselineFAVecConfig = FAVecTuningConfig{NSG: 1, NWG: 1, Name: "baseline"}

// LookupFAVecTuning resolves the FA-vec config for (family, kvLen, queryRows):
// short KV (< 1024) always uses the baseline; otherwise exact bucket, then
// family default (KVLen=0, QueryRows=0), then baseline.
func LookupFAVecTuning(table map[FAVecTuningKey]FAVecTuningConfig, family GPUFamily, kvLen, queryRows int) FAVecTuningConfig {
	if kvLen < 1024 {
		return baselineFAVecConfig
	}
	if cfg, ok := table[FAVecTuningKey{Family: family, KVLen: kvLen, QueryRows: queryRows}]; ok {
		return cfg
	}
	if cfg, ok := table[FAVecTuningKey{Family: family}]; ok {
		return cfg
	}
	return baselineFAVecConfig
}
