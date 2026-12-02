package model

// v41_device_q8_bind.go: binds the device q8 dispatcher to the device-placed layers of the static
// hybrid placement (ticket ds41-hybrid-serve-20261202, W3). The device q8 kernel addresses every
// routed expert of a layer through one base pointer and a fixed stride, so a device layer can only
// take the device route when every routed projection of that layer is resident (pinned) on the
// ring. A layer with any non-resident projection keeps the existing route and counts
// fallback_device_expert_unpinned on each call. Nothing here touches the device: the resident
// predicate and the dispatcher are injected, so the decision is testable on every build.

// v41HybridReasonUnpinned counts device-layer calls refused because a projection of the layer
// is not pinned on the device ring.
const v41HybridReasonUnpinned = "device_expert_unpinned"

// v41DeviceLayerResidency returns, for every layer in keysByLayer, the first ring key that is not
// resident. A layer whose keys are all resident is absent from the result, so an empty map means
// every device layer is fully pinned. Keys are checked in the order given, so the result is
// deterministic for a fixed input.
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

// bindV41DeviceQ8Layers installs d as the device q8 dispatcher and marks every device layer with a
// non-resident projection as skipped. It returns the skipped layers and the first missing key of
// each. A nil d clears the dispatcher, so every device layer then counts fallback_no_device_dispatcher.
// It does nothing when the static placement is not installed.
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
