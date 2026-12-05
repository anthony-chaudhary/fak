package gateway

import (
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/maputil"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

type routingMetrics struct {
	mu      sync.Mutex
	journal modelroute.DecisionJournal
}

func newRoutingMetrics() *routingMetrics { return &routingMetrics{} }

func (r *routingMetrics) observe(version string, d modelroute.Decision, overhead time.Duration) modelroute.DecisionRecord {
	if r == nil {
		return modelroute.DecisionRecord{}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.journal.Record(version, d, overhead)
}

func (r *routingMetrics) counts() modelroute.Counts {
	if r == nil {
		return modelroute.Counts{
			ByRule:     map[string]int{},
			ByStrategy: map[string]int{},
			ByAspect:   map[string]int{},
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.journal.Counts()
}

func (r *routingMetrics) records() []modelroute.DecisionRecord {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.journal.Records()
}

var allStrategies = []modelroute.Strategy{
	modelroute.StrategyDefault,
	modelroute.StrategySingle,
	modelroute.StrategyEnsemble,
}

func (m *gatewayMetrics) observeRouteDecision(version string, d modelroute.Decision, overhead time.Duration) modelroute.DecisionRecord {
	if m == nil || m.routing == nil {
		return modelroute.DecisionRecord{}
	}
	return m.routing.observe(version, d, overhead)
}

func (m *gatewayMetrics) routingSummary() RoutingSummary {
	if m == nil || m.routing == nil {
		return RoutingSummary{}
	}
	return m.routing.summary()
}

func (m *gatewayMetrics) writeRoutingMetrics(b *strings.Builder) {
	if m == nil || m.routing == nil {
		return
	}
	c := m.routing.counts()

	writeCounter(b, "fak_gateway_routing_decisions_total",
		"WITNESSED (fak authored): per-aspect model-routing decisions the gateway took on the served path. The denominator for the by-strategy/rule/aspect families below; 0 until a RouteManifest is configured AND a tool call has routed.", int64(c.Total))

	writeHelpType(b, "fak_gateway_routing_decisions_by_strategy_total",
		"WITNESSED (fak authored): routing decisions by selected strategy (default|single|ensemble). default = no rule matched (the fail-closed default plan); single = a one-model pick; ensemble = a multi-model plan folded by a reduction.", "counter")
	for _, st := range allStrategies {
		fmt.Fprintf(b, "fak_gateway_routing_decisions_by_strategy_total{strategy=%q} %d\n", string(st), c.ByStrategy[string(st)])
	}

	writeHelpType(b, "fak_gateway_routing_decisions_by_rule_total",
		"WITNESSED (fak authored): routing decisions by the matched manifest rule name. \"(default)\" is the fail-closed bucket where no rule matched. One series per rule the gateway has actually routed through.", "counter")
	for _, rule := range c.SortedRules() {
		fmt.Fprintf(b, "fak_gateway_routing_decisions_by_rule_total{rule=%q} %d\n", promQuote(rule), c.ByRule[rule])
	}

	writeHelpType(b, "fak_gateway_routing_decisions_by_aspect_total",
		"WITNESSED (fak authored): routing decisions by the routed subject's aspect (the granularity fak routes at: request|tool_call|query|state|step|…). \"(none)\" is an unset aspect.", "counter")
	for _, asp := range sortedKeys(c.ByAspect) {
		fmt.Fprintf(b, "fak_gateway_routing_decisions_by_aspect_total{aspect=%q} %d\n", promQuote(asp), c.ByAspect[asp])
	}

	writeCounter(b, "fak_gateway_routing_ensemble_decisions_total",
		"WITNESSED (fak authored): routing decisions whose selected plan is a multi-model ensemble (len(members) > 1, folded by a reduction). A subset of the decisions total.", int64(c.EnsembleHits))

	writeCounter(b, "fak_gateway_routing_scout_calls_total",
		"WITNESSED (fak authored): scout classify-first calls the routed plans named (1 per decision whose plan set a scout model, summed). The cheap classify-then-route probe count.", int64(c.ScoutCalls))

	writeHelpType(b, "fak_gateway_routing_overhead_seconds_total",
		"WITNESSED (fak authored): cumulative wall-clock the routing decision itself cost (summed Decision overhead), the verifiable routing-overhead axis that sets fak apart from a learned-predictor router. Pure-function routing, so this stays tiny.", "counter")
	fmt.Fprintf(b, "fak_gateway_routing_overhead_seconds_total %s\n", promFloat(c.TotalOverhead.Seconds()))
}

func sortedKeys(m map[string]int) []string {
	out := maputil.SortedKeys(m)
	return out
}

type RoutingSummary struct {
	Total         int            `json:"total"`
	ByStrategy    map[string]int `json:"by_strategy,omitempty"`
	ByRule        map[string]int `json:"by_rule,omitempty"`
	EnsembleHits  int            `json:"ensemble_hits"`
	ScoutCalls    int            `json:"scout_calls"`
	OverheadNanos int64          `json:"overhead_ns"`
}

func (r *routingMetrics) summary() RoutingSummary {
	c := r.counts()
	sum := RoutingSummary{
		Total:         c.Total,
		EnsembleHits:  c.EnsembleHits,
		ScoutCalls:    c.ScoutCalls,
		OverheadNanos: c.TotalOverhead.Nanoseconds(),
	}
	if c.Total > 0 {
		sum.ByStrategy = nonZero(c.ByStrategy)
		sum.ByRule = nonZero(c.ByRule)
	}
	return sum
}

func nonZero(m map[string]int) map[string]int {
	out := make(map[string]int, len(m))
	for k, v := range m {
		if v > 0 {
			out[k] = v
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}
