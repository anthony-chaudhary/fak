package engine

import (
	"sync"

	"github.com/anthony-chaudhary/fak/internal/model"
)

type SteeringRegistry struct {
	mu   sync.RWMutex
	sets map[string]*model.SteeringSet
}

func NewSteeringRegistry() *SteeringRegistry {
	return &SteeringRegistry{sets: make(map[string]*model.SteeringSet)}
}

func (r *SteeringRegistry) Set(lane string, s *model.SteeringSet) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if s == nil || !s.Active() {
		delete(r.sets, lane)
		return
	}
	r.sets[lane] = s
}

func (r *SteeringRegistry) Active(lane string) bool {
	if r == nil {
		return false
	}
	r.mu.RLock()
	s := r.sets[lane]
	r.mu.RUnlock()
	return s != nil && s.Active()
}

func (r *SteeringRegistry) ApplyResidual(lane string, layer int, hidden []float32) bool {
	if r == nil {
		return false
	}
	r.mu.RLock()
	s := r.sets[lane]
	r.mu.RUnlock()
	if s == nil {
		return false
	}
	return s.Apply(layer, hidden)
}
