package model

const ExpertCacheReceiptSchema = "fak.moe-expert-cache/v1"

const (
	ExpertCacheMeasurementSimulated = "simulated"
	ExpertCacheMeasurementHardware  = "hardware"
)

type ExpertCacheReceipt struct {
	// Provenance / honesty - read these BEFORE any hit rate or throughput number.
	Schema      string `json:"schema"`      // always ExpertCacheReceiptSchema
	Measurement string `json:"measurement"` // "simulated" | "hardware"

	// Model identity + precision/quant axis.
	ModelID   string `json:"model_id"`  // e.g. "deepseek-v4.1-flash"
	Arch      string `json:"arch"`      // e.g. "deepseek_v41_text"
	Precision string `json:"precision"` // e.g. "fp8" | "bf16" | "gguf-q2_k"
	Quant     string `json:"quant"`     // e.g. "q2_k" | "iq2_xxs" | "native-fp4" | "none"

	// Model shape - the axes the benchmark drives.
	Layers   int `json:"layers"`    // 40 for V4.1 text
	Experts  int `json:"experts"`   // 384 routed experts
	TopK     int `json:"top_k"`     // 6 experts/token
	MoeInter int `json:"moe_inter"` // 2304 expert intermediate width

	// Cache sizing + residency outcome.
	RingByteCap  int64   `json:"ring_byte_cap"`  // shipped expert-ring budget in bytes
	HitCount     int64   `json:"hit_count"`      // experts served resident
	MissCount    int64   `json:"miss_count"`     // experts streamed from the next tier
	HitRate      float64 `json:"hit_rate"`       // HitCount / (HitCount+MissCount)
	HitRateKnown bool    `json:"hit_rate_known"` // false when the denominator is zero

	// Per-tier bytes read per token.
	BytesReadDRAM int64 `json:"bytes_read_dram"` // bytes read from the resident tier
	BytesReadNVMe int64 `json:"bytes_read_nvme"` // bytes read from the streamed tier
	BytesRefused  int64 `json:"bytes_refused"`   // bytes served by neither tier (ring refused)

	// Throughput / latency.
	PrefillToksPerSec float64 `json:"prefill_toks_per_s"`
	DecodeToksPerSec  float64 `json:"decode_toks_per_s"`
	TTFTMillis        float64 `json:"ttft_ms"`

	// Resource envelope.
	PeakMemoryBytes int64 `json:"peak_memory_bytes"`
}

func ExpertCacheRequiredFields() []string {
	return []string{
		"schema", "measurement",
		"model_id", "arch", "precision", "quant",
		"layers", "experts", "top_k", "moe_inter",
		"ring_byte_cap", "hit_count", "miss_count", "hit_rate", "hit_rate_known",
		"bytes_read_dram", "bytes_read_nvme", "bytes_refused",
		"prefill_toks_per_s", "decode_toks_per_s", "ttft_ms",
		"peak_memory_bytes",
	}
}

func ExpertCacheHitRateKnown(hitCount, missCount int64) bool {
	return hitCount+missCount > 0
}

func ExpertCacheHitRate(hitCount, missCount int64) (rate float64, known bool) {
	total := hitCount + missCount
	if total <= 0 {
		return 0, false
	}
	return float64(hitCount) / float64(total), true
}

func ExpertCacheTierSplitComplete(bytesRefused int64) bool {
	return bytesRefused == 0
}
