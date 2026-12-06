package gateway

import (
	"context"
	"errors"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/modelreg"
)

const defaultLocalModelID = "local"

// localModelIDOr normalizes a configured local model id, defaulting empty to "local".
func localModelIDOr(id string) string {
	if v := strings.TrimSpace(id); v != "" {
		return v
	}
	return defaultLocalModelID
}

type DualPlanner struct {
	proxy   agent.Planner
	local   agent.Planner
	localID string
	// localIDs is the lowercased set of ids that route to the local side.
	localIDs map[string]struct{}
}

func NewDualPlanner(proxy, local agent.Planner, localID string) (*DualPlanner, error) {
	if proxy == nil || local == nil {
		return nil, errors.New("gateway: dual planner requires both a proxy and a local planner")
	}
	id := localModelIDOr(localID)
	ids := map[string]struct{}{
		strings.ToLower(id): {},
		defaultLocalModelID: {},
	}
	if ik, ok := local.(*agent.InKernelPlanner); ok {
		if ik == nil {
			return nil, errors.New("gateway: dual planner requires both a proxy and a local planner")
		}
		served := strings.ToLower(strings.TrimSpace(ik.Model()))
		ids[served] = struct{}{}
		if target, inCatalog := modelreg.Catalog[served]; served != "" && inCatalog && target != "" {
			for alias := range modelreg.Catalog {
				if sameServedModel(alias, served) {
					ids[strings.ToLower(strings.TrimSpace(alias))] = struct{}{}
				}
			}
		}
	} else {
		ids[strings.ToLower(strings.TrimSpace(local.Model()))] = struct{}{}
	}
	delete(ids, "")
	return &DualPlanner{proxy: proxy, local: local, localID: id, localIDs: ids}, nil
}

func (d *DualPlanner) Model() string { return d.proxy.Model() }

func (d *DualPlanner) LocalModelID() string { return d.localID }

func (d *DualPlanner) Proxy() agent.Planner { return d.proxy }

// Local exposes the in-kernel side (tests, banners).
func (d *DualPlanner) Local() agent.Planner { return d.local }

func (d *DualPlanner) NativePhaseObservation(traceID string) (agent.NativePhaseObservation, bool) {
	if d == nil {
		return agent.NativePhaseObservation{}, false
	}
	reporter, ok := d.local.(agent.NativePhaseReporter)
	if !ok {
		return agent.NativePhaseObservation{}, false
	}
	return reporter.NativePhaseObservation(traceID)
}

func (d *DualPlanner) LatestNativePhaseObservation() (agent.NativePhaseObservation, bool) {
	if d == nil {
		return agent.NativePhaseObservation{}, false
	}
	var latest agent.NativePhaseObservation
	found := false
	for _, planner := range []agent.Planner{d.local, d.proxy} {
		if reporter, ok := planner.(agent.NativeLatestPhaseReporter); ok {
			if obs, available := reporter.LatestNativePhaseObservation(); available &&
				(!found || obs.UpdatedAt.After(latest.UpdatedAt) || (obs.UpdatedAt.Equal(latest.UpdatedAt) && obs.TraceID > latest.TraceID)) {
				latest, found = obs, true
			}
		}
	}
	return latest, found
}

// WalkPlanners traverses each direct child planner in the dual planner.
func (d *DualPlanner) WalkPlanners(fn func(agent.Planner)) {
	if d == nil {
		return
	}
	if d.proxy != nil {
		fn(d.proxy)
	}
	if d.local != nil {
		fn(d.local)
	}
}

func (d *DualPlanner) RoutesLocal(reqModel string) bool {
	m := strings.ToLower(strings.TrimSpace(reqModel))
	if m == "" {
		return false
	}
	_, ok := d.localIDs[m]
	return ok
}

func (d *DualPlanner) pick(opts []agent.SampleOpt) agent.Planner {
	var sp agent.SampleParams
	for _, o := range opts {
		if o != nil {
			o(&sp)
		}
	}
	if d.RoutesLocal(sp.Model) {
		return d.local
	}
	return d.proxy
}

func (d *DualPlanner) hasBuiltinPlanners() bool {
	proxy, pOK := d.proxy.(*agent.HTTPPlanner)
	local, lOK := d.local.(*agent.InKernelPlanner)
	return pOK && proxy != nil && lOK && local != nil
}

func (d *DualPlanner) resolveSide(opts []agent.SampleOpt) (agent.Planner, []agent.SampleOpt) {
	if !d.hasBuiltinPlanners() {
		return d.pick(opts), opts
	}
	if len(opts) == 0 {
		return d.proxy, nil
	}
	snapshot := agent.ResolveSampleOptsOnce(opts)
	routing := snapshot.Clone()
	picked := d.proxy
	if d.RoutesLocal(routing.Model) {
		picked = d.local
	}
	return picked, []agent.SampleOpt{agent.WithResolvedSampleParams(snapshot)}
}

func (d *DualPlanner) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	p, forwardOpts := d.resolveSide(opts)
	return p.Complete(ctx, messages, tools, forwardOpts...)
}

func (d *DualPlanner) StreamingSupported() bool {
	return plannerStreams(d.proxy) || plannerStreams(d.local)
}

func plannerStreams(p agent.Planner) bool {
	sp, ok := p.(agent.StreamingPlanner)
	return ok && sp.StreamingSupported()
}

func (d *DualPlanner) CompleteStream(ctx context.Context, sink agent.StreamSink, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	p, forwardOpts := d.resolveSide(opts)
	if sp, ok := p.(agent.StreamingPlanner); ok && sp.StreamingSupported() {
		return sp.CompleteStream(ctx, sink, messages, tools, forwardOpts...)
	}
	comp, err := p.Complete(ctx, messages, tools, forwardOpts...)
	if err != nil {
		return nil, err
	}
	if comp != nil && comp.Message.Content != "" {
		if serr := sink(comp.Message.Content); serr != nil {
			return nil, serr
		}
	}
	return comp, nil
}
