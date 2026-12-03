package model

// v41_hot_expert_split.go: backward-compatible DS4.1 aliases for the model-agnostic
// hot-expert split router in moe_hot_expert_split.go.

type v41HotSplitStats = moeHotSplitStats

type v41HotDeviceHook = moeHotDeviceHook

func v41HotSplitLayerRouted(kern v41HostQ8ExpertKernel, dev v41DeviceQ8Dispatcher, resident v41HotDeviceHook,
	layer int, picks []v41HybridPick, hidden []float32, dim int) ([]float32, v41HotSplitStats, error) {
	return moeHotSplitLayerRouted(kern, dev, resident, layer, picks, hidden, dim)
}

type v41HotResidentSet = moeHotResidentSet

func newV41HotResidentSet(pins []V41HotExpert) *v41HotResidentSet {
	return newMoEHotResidentSet(pins)
}

func (m *Model) bindV41HotDevice(d v41DeviceQ8Dispatcher) {
	m.bindMoEHotDevice(d)
}

func (hs *v41HybridServeState) v41HotDispatcherFor() (v41DeviceQ8Dispatcher, *v41HotResidentSet) {
	return hs.moeHotDispatcherFor()
}
