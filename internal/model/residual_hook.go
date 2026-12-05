package model

type ResidualHook func(layer int, hidden []float32)

func (m *Model) SetResidualHook(hook ResidualHook) { m.Cfg.residualHook = hook }

func (m *Model) ResidualHookSet() bool { return m.Cfg.residualHook != nil }

func invokeResidualHook(cfg Config, layer int, hidden []float32) {
	if cfg.EnableResidualHook && cfg.residualHook != nil {
		cfg.residualHook(layer, hidden)
	}
}
