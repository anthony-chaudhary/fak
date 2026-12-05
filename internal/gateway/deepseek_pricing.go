package gateway

import "strings"

const (
	// DeepSeekV4ProCacheHitInputPerMTokUSD is deepseek-v4-pro's cache-HIT input rate.
	DeepSeekV4ProCacheHitInputPerMTokUSD = 0.003625
	// DeepSeekV4ProCacheMissInputPerMTokUSD is deepseek-v4-pro's cache-MISS input rate.
	DeepSeekV4ProCacheMissInputPerMTokUSD = 0.435
	// DeepSeekV4ProOutputPerMTokUSD is deepseek-v4-pro's output rate.
	DeepSeekV4ProOutputPerMTokUSD = 0.87

	// DeepSeekV4FlashCacheHitInputPerMTokUSD is deepseek-v4-flash's cache-HIT input rate.
	DeepSeekV4FlashCacheHitInputPerMTokUSD = 0.0028
	// DeepSeekV4FlashCacheMissInputPerMTokUSD is deepseek-v4-flash's cache-MISS input rate.
	DeepSeekV4FlashCacheMissInputPerMTokUSD = 0.14
	// DeepSeekV4FlashOutputPerMTokUSD is deepseek-v4-flash's output rate.
	DeepSeekV4FlashOutputPerMTokUSD = 0.28

	DeepSeekPricingSourceV4Pro   = "provider-priced:deepseek/deepseek-v4-pro@2026-07-07"
	DeepSeekPricingSourceV4Flash = "provider-priced:deepseek/deepseek-v4-flash@2026-07-07"
)

type DeepSeekCachePricing struct {
	CacheHitInputPerMTokUSD  float64
	CacheMissInputPerMTokUSD float64
	OutputPerMTokUSD         float64
}

func DeepSeekCachePricingFor(model string) (DeepSeekCachePricing, string, bool) {
	switch strings.ToLower(strings.TrimSpace(model)) {
	case "deepseek-v4-pro":
		return DeepSeekCachePricing{
			CacheHitInputPerMTokUSD:  DeepSeekV4ProCacheHitInputPerMTokUSD,
			CacheMissInputPerMTokUSD: DeepSeekV4ProCacheMissInputPerMTokUSD,
			OutputPerMTokUSD:         DeepSeekV4ProOutputPerMTokUSD,
		}, DeepSeekPricingSourceV4Pro, true
	case "deepseek-v4-flash", "deepseek-chat", "deepseek-reasoner":
		return DeepSeekCachePricing{
			CacheHitInputPerMTokUSD:  DeepSeekV4FlashCacheHitInputPerMTokUSD,
			CacheMissInputPerMTokUSD: DeepSeekV4FlashCacheMissInputPerMTokUSD,
			OutputPerMTokUSD:         DeepSeekV4FlashOutputPerMTokUSD,
		}, DeepSeekPricingSourceV4Flash, true
	}
	return DeepSeekCachePricing{}, "", false
}

func (p DeepSeekCachePricing) CostUSD(hitTokens, missTokens, outputTokens int) float64 {
	return float64(hitTokens)*perToken(p.CacheHitInputPerMTokUSD) +
		float64(missTokens)*perToken(p.CacheMissInputPerMTokUSD) +
		float64(outputTokens)*perToken(p.OutputPerMTokUSD)
}
