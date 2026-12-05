package model

func Qwen35SequencePrefillDeviceResident(cfg Config, canon string) bool {
	if !cfg.IsQwen35Hybrid() {
		return false
	}
	switch canon {
	case "model.embed_tokens.weight", "model.norm.weight":
		return true
	}
	return IsQuantWeight(canon)
}
