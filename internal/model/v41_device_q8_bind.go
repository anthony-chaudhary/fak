package model

const v41HybridReasonUnpinned = "device_expert_unpinned"

func v41DeviceLayerResidency(resident func(string) bool, keysByLayer map[int][]string) map[int]string {
	missing := make(map[int]string)
	for layer, keys := range keysByLayer {
		for _, k := range keys {
			if resident == nil || !resident(k) {
				missing[layer] = k
				break
			}
		}
	}
	return missing
}

func (m *Model) bindV41DeviceQ8Layers(d v41DeviceQ8Dispatcher, resident func(string) bool, keysByLayer map[int][]string) map[int]string {
	if m == nil || m.v41Hybrid == nil {
		return nil
	}
	m.bindV41DeviceQ8(d)
	missing := v41DeviceLayerResidency(resident, keysByLayer)
	skip := make(map[int]bool, len(missing))
	for layer := range missing {
		skip[layer] = true
	}
	m.v41Hybrid.deviceSkip = skip
	return missing
}
