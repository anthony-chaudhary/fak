package model

type AttnObserver func(layer, queryPos, head int, keyPositions []int, weights []float32)

func (m *Model) SetAttnObserver(obs AttnObserver) { m.attnObs = obs }

func (m *Model) AttnObserverSet() bool { return m.attnObs != nil }

func emitAttnRow(obs AttnObserver, layer, queryPos, head, j0 int, weights []float32) {
	kp := make([]int, len(weights))
	for i := range kp {
		kp[i] = j0 + i
	}
	w := make([]float32, len(weights))
	copy(w, weights)
	obs(layer, queryPos, head, kp, w)
}
