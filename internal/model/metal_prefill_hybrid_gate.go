package model

func metalQwen35HybridPrefillOK(cfg Config, promptLen int) bool {
	return qwen35HybridPrefillArchOK(cfg, promptLen)
}
