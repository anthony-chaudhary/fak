package gateway

import (
	"context"
	"time"
)

const (
	fleetHealthInterval = 5 * time.Second

	replicaProbeTimeout = 3 * time.Second
)

type fleetProber interface {
	ProbeReachability(ctx context.Context) (int, error)
}

func newReplicaHealthProbe(replicas []PlannerReplica) Probe {
	probers := make(map[string]fleetProber, len(replicas))
	for _, repl := range replicas {
		if pr, ok := repl.Planner.(fleetProber); ok {
			probers[repl.Name] = pr
		}
	}
	return func(ctx context.Context, spec WorkerSpec) bool {
		pr := probers[spec.ID]
		if pr == nil {
			return false
		}
		pctx, cancel := context.WithTimeout(ctx, replicaProbeTimeout)
		defer cancel()
		_, err := pr.ProbeReachability(pctx)
		return err == nil
	}
}

func buildReplicaMembership(replicas []PlannerReplica, model string) (*FleetMembership, error) {
	fm := NewFleetMembership(MembershipConfig{Probe: newReplicaHealthProbe(replicas)})
	for _, repl := range replicas {
		if err := fm.Add(WorkerSpec{
			ID:       repl.Name,
			Endpoint: repl.Endpoint,
			Models:   []string{model},
		}); err != nil {
			return nil, err
		}
	}
	return fm, nil
}

func (s *Server) runFleetHealthLoop(ctx context.Context) error {
	if s == nil {
		return nil
	}
	s.fleetMu.Lock()
	fm := s.fleet
	s.fleetMu.Unlock()
	if fm == nil {
		<-ctx.Done()
		return nil
	}
	fm.ProbeOnce(ctx)
	if s.fleetRouter != nil {
		s.fleetRouter.WithMembership(fm)
	}
	s.fleetMu.Lock()
	shadow := s.topologyShadow != nil
	s.fleetMu.Unlock()
	if !shadow {
		fm.RunHealthLoop(ctx, fleetHealthInterval)
		return nil
	}
	s.observeTopologyShadow(ctx, time.Now())
	ticker := time.NewTicker(fleetHealthInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
			fm.ProbeOnce(ctx)
			s.observeTopologyShadow(ctx, time.Now())
		}
	}
}
