package model

func QuantSourceTensorName(cfg Config, name string) (resolved string, keep bool) {
	return quantSourceTensorName(cfg, name)
}
