package model

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
)

const ExpertRouteTraceSchema = "fak.expert-route.trace/v1"

const ExpertRouteTraceEnv = "FAK_EXPERT_TRACE"

type ExpertRouteEvent struct {
	Layer   int       `json:"layer"`
	Token   int       `json:"token"`
	Phase   string    `json:"phase"`
	Experts []int     `json:"experts"`
	Weights []float32 `json:"weights,omitempty"`
}

// ExpertRouteTraceHeader is the optional first JSONL line.
type ExpertRouteTraceHeader struct {
	Schema  string `json:"schema"`
	Layers  int    `json:"layers,omitempty"`
	Experts int    `json:"experts,omitempty"`
	TopK    int    `json:"top_k,omitempty"`
}

type ExpertRouteEventObserver func(ev ExpertRouteEvent)

func (m *Model) SetExpertRouteEventObserver(obs ExpertRouteEventObserver) {
	m.expertRouteEventObs = obs
}

type expertRouteTraceSink struct {
	mu   sync.Mutex
	f    *os.File
	err  error
	seen sync.Map
}

var (
	expertRouteSinkOnce sync.Once
	expertRouteSink     *expertRouteTraceSink
)

func processExpertRouteSink() *expertRouteTraceSink {
	expertRouteSinkOnce.Do(func() {
		path := strings.TrimSpace(os.Getenv(ExpertRouteTraceEnv))
		if path == "" {
			return
		}
		f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			fmt.Fprintf(os.Stderr, "fak: %s=%s: %v (expert route trace disabled)\n", ExpertRouteTraceEnv, path, err)
			return
		}
		expertRouteSink = &expertRouteTraceSink{f: f}
	})
	return expertRouteSink
}

func (s *expertRouteTraceSink) write(m *Model, ev ExpertRouteEvent) {
	if _, loaded := s.seen.LoadOrStore(m, true); !loaded {
		hdr := ExpertRouteTraceHeader{Schema: ExpertRouteTraceSchema, Layers: m.Cfg.NumLayers, Experts: m.Cfg.NumExperts, TopK: m.Cfg.NumExpertsPerTok}
		s.writeLine(hdr)
	}
	s.writeLine(ev)
}

func (s *expertRouteTraceSink) writeLine(v any) {
	b, err := json.Marshal(v)
	if err != nil {
		return
	}
	b = append(b, '\n')
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.err != nil {
		return
	}
	if _, err := s.f.Write(b); err != nil {
		s.err = err
		fmt.Fprintf(os.Stderr, "fak: %s write: %v (expert route trace stopped)\n", ExpertRouteTraceEnv, err)
	}
}

func (m *Model) emitExpertRouteAt(layer, token int, picks []routePick) {
	if m == nil {
		return
	}
	sink := processExpertRouteSink()
	if m.expertRouteObs == nil && m.expertRouteEventObs == nil && sink == nil {
		return
	}
	if m.expertRouteObs != nil {
		experts := make([]int, len(picks))
		for i, pick := range picks {
			experts[i] = pick.expert
		}
		m.expertRouteObs(layer, experts)
	}
	if m.expertRouteEventObs == nil && sink == nil {
		return
	}
	experts := make([]int, len(picks))
	weights := make([]float32, len(picks))
	finite := true
	for i, pick := range picks {
		experts[i] = pick.expert
		weights[i] = pick.weight
		if math.IsNaN(float64(pick.weight)) || math.IsInf(float64(pick.weight), 0) {
			finite = false
		}
	}
	if !finite {
		weights = nil
	}
	ev := ExpertRouteEvent{Layer: layer, Token: token, Phase: m.v41ExpertFaultPhase().String(), Experts: experts, Weights: weights}
	if sink != nil {
		sink.write(m, ev)
	}
	if m.expertRouteEventObs != nil {
		m.expertRouteEventObs(ev)
	}
}
