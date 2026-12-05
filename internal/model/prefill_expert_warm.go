package model

import (
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"weak"
)

const PrefillExpertWarmEnv = "FAK_PREFILL_EXPERT_WARM"

func prefillExpertWarmEnvOn() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(PrefillExpertWarmEnv))) {
	case "1", "true", "on", "yes":
		return true
	}
	return false
}

var prefillWarmRecorders atomic.Int64

type prefillNextLayerWarmer struct {
	sess  weak.Pointer[Session]
	fires atomic.Int64

	mu    sync.Mutex
	picks map[int][]routePick // layer -> last realized picks

	// observe, when set, sees each fire's layer and the picks it staged; a test seam.
	observe func(layer int, next []routePick)
}

func (w *prefillNextLayerWarmer) fire(layer int) {
	w.fires.Add(1)
	next := w.lastPicks(layer + 1)
	if w.observe != nil {
		w.observe(layer, next)
	}
	s := w.sess.Value()
	if s == nil || len(next) == 0 || s.M == nil || layer+1 >= s.M.Cfg.NumLayers {
		return
	}
	s.prefetchActivatedExperts(layer+1, next)
}

func (w *prefillNextLayerWarmer) lastPicks(layer int) []routePick {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.picks[layer]
}

func (w *prefillNextLayerWarmer) record(layer int, picks []routePick) {
	cp := append([]routePick(nil), picks...)
	w.mu.Lock()
	if w.picks == nil {
		w.picks = map[int][]routePick{}
	}
	w.picks[layer] = cp
	w.mu.Unlock()
}

func (s *Session) armPrefillExpertWarmFromEnv() bool {
	if s == nil || s.ExpertRingBytes <= 0 || !prefillExpertWarmEnvOn() {
		return false
	}
	if w := s.prefillWarmer(); w != nil {
		return true
	}
	w := &prefillNextLayerWarmer{sess: weak.Make(s)}
	s.armPrefillNextLayerWarmer(w)
	return true
}

func (s *Session) armPrefillNextLayerWarmer(w *prefillNextLayerWarmer) {
	s.SetPrefillExpertWarm(true, w.fire)
	if v, ok := prefillExpertWarmArms.Load(weak.Make(s)); ok {
		if a, _ := v.(*prefillExpertWarmArm); a != nil {
			a.warmer = w
			prefillWarmRecorders.Add(1)
		}
	}
}

// prefillWarmer returns the session's armed next-layer warmer, or nil.
func (s *Session) prefillWarmer() *prefillNextLayerWarmer {
	if s == nil {
		return nil
	}
	v, ok := prefillExpertWarmArms.Load(weak.Make(s))
	if !ok {
		return nil
	}
	a, _ := v.(*prefillExpertWarmArm)
	if a == nil || !a.enabled {
		return nil
	}
	return a.warmer
}

func (s *Session) recordPrefillWarmPicks(layer int, picks []routePick) {
	if s == nil || len(picks) == 0 || prefillWarmRecorders.Load() == 0 {
		return
	}
	if w := s.prefillWarmer(); w != nil {
		w.record(layer, picks)
	}
}
