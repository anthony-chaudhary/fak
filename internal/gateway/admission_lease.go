package gateway

import (
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/session"
)

func (c *AdmissionController) SetTable(tbl *session.Table) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.table = tbl
}

func (c *AdmissionController) Table() *session.Table {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.table
}

func (c *AdmissionController) SetSequencer(sched *session.Scheduler) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.scheduler = sched
}

func (c *AdmissionController) Scheduler() *session.Scheduler {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.scheduler
}

func (c *AdmissionController) SetFleet(pool *session.Pool) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.pool = pool
	c.syncFleetBudgetLocked()
	c.refreshFastConfigLocked()
}

func (c *AdmissionController) Pool() *session.Pool {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.pool
}

func (c *AdmissionController) syncFleetBudgetLocked() {
	budgets := make([]batchBudget, 0, len(c.budgets)+1)
	for _, b := range c.budgets {
		if b == nil {
			continue
		}
		check := b(batchBudgetSnapshot{}, SeqRequest{})
		if check.budget == "fleet_tokens" {
			continue
		}
		budgets = append(budgets, b)
	}
	if c.pool != nil {
		budgets = append(budgets, fleetBatchBudget(c.pool))
	}
	c.budgets = budgets
}

func (c *AdmissionController) SetOrder(p session.Policy) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.orderPolicy = p
}

func (c *AdmissionController) Order() session.Policy {
	if c == nil {
		return session.StrictPriority
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.orderPolicy
}

func (c *AdmissionController) SetSLOEstimate(est func(tokens int) time.Duration) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.sloEstimate = est
}

type AdmissionLease struct {
	ctl      *AdmissionController
	traceID  string
	tokenRes *TokenReservation
	once     sync.Once
}

func (l *AdmissionLease) Grow(additionalTokens int) error {
	if l == nil || additionalTokens == 0 {
		return nil
	}
	if l.ctl != nil && l.traceID != "" {
		if err := l.ctl.Grow(l.traceID, additionalTokens); err != nil {
			return err
		}
	}
	if l.tokenRes != nil {
		if err := l.tokenRes.Grow(additionalTokens); err != nil {
			if l.ctl != nil && l.traceID != "" {
				l.ctl.refund(l.traceID, additionalTokens)
			}
			return err
		}
	}
	return nil
}

func (l *AdmissionLease) Release() {
	if l == nil {
		return
	}
	l.once.Do(func() {
		if l.ctl != nil && l.traceID != "" {
			l.ctl.completeAndSchedule(l.traceID)
		}
		l.tokenRes.Release()
	})
}

func (l *AdmissionLease) SettleUsage(u agent.Usage) {
	if l == nil {
		return
	}
	if l.ctl != nil && l.traceID != "" {
		total := u.TotalTokens
		if total <= 0 {
			total = u.PromptTokens + u.CompletionTokens
		}
		if total > 0 {
			l.ctl.Settle(l.traceID, total)
		}
	}
	l.tokenRes.Settle(tokenUsageFromAgent(u))
}

type AdmissionError struct {
	Verdict AdmissionVerdict
	Budget  string
	Reason  string
}

func (e *AdmissionError) Error() string {
	if e == nil {
		return "scheduler admission refused"
	}
	if e.Reason != "" {
		return "scheduler admission " + e.Verdict.String() + ": " + e.Reason
	}
	return "scheduler admission " + e.Verdict.String()
}

func (c *AdmissionController) SetTenantTokenWindow(w TenantTokenWindow) {
	c.mu.Lock()
	defer c.mu.Unlock()
	defer c.refreshFastConfigLocked()
	if w.Window <= 0 {
		c.tenantWindow = TenantTokenWindow{}
		c.tenantTokens = nil
		return
	}
	if w.Bucket <= 0 {
		w.Bucket = DefaultTenantTokenBucket
	}
	if w.InputWeight <= 0 {
		w.InputWeight = 1
	}
	if w.OutputWeight <= 0 {
		w.OutputWeight = 2
	}
	c.tenantWindow = w
}

func (c *AdmissionController) TenantTokenWindow() TenantTokenWindow {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.tenantWindow
}

func (c *AdmissionController) TenantTokens(tenant string) (int, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tenantWindow.Window <= 0 {
		return 0, false
	}
	c.pruneTenantWindowsLocked(c.nowLocked())
	buckets := c.tenantTokens[tenant]
	total := 0
	for _, v := range buckets {
		total += v
	}
	return total, len(buckets) > 0
}

func (c *AdmissionController) TenantTokenExtrema() (min, max int, active bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tenantWindow.Window <= 0 {
		return 0, 0, false
	}
	c.pruneTenantWindowsLocked(c.nowLocked())
	for _, buckets := range c.tenantTokens {
		total := 0
		for _, v := range buckets {
			total += v
		}
		if !active {
			min, max, active = total, total, true
		} else if total < min || total > max {
			if total < min {
				min = total
			} else {
				max = total
			}
		}
	}
	return min, max, active
}

func (c *AdmissionController) chargeTenantTokensLocked(req SeqRequest) {
	w := c.tenantWindow
	if w.Window <= 0 {
		return
	}
	prompt := req.promptTokens()
	decode := req.Tokens - prompt
	if decode < 0 {
		decode = 0
	}
	charge := prompt*w.InputWeight + decode*w.OutputWeight
	if charge <= 0 {
		return
	}
	tenant := req.SessionID
	if tenant == "" {
		tenant = baseTraceID(req.TraceID)
	}
	now := c.nowLocked()
	if c.tenantTokens == nil {
		c.tenantTokens = make(map[string]map[time.Time]int)
	}
	buckets := c.tenantTokens[tenant]
	if buckets == nil {
		buckets = make(map[time.Time]int)
		c.tenantTokens[tenant] = buckets
	}
	for b := range buckets {
		if now.Sub(b) >= w.Window {
			delete(buckets, b)
		}
	}
	buckets[now.Truncate(w.Bucket)] += charge
}

func (c *AdmissionController) pruneTenantWindowsLocked(now time.Time) {
	w := c.tenantWindow
	if w.Window <= 0 || len(c.tenantTokens) == 0 {
		return
	}
	for tenant, buckets := range c.tenantTokens {
		for b := range buckets {
			if now.Sub(b) >= w.Window {
				delete(buckets, b)
			}
		}
		if len(buckets) == 0 {
			delete(c.tenantTokens, tenant)
		}
	}
}

const schedMetricPrefix = "fak_sched_"

func (c *AdmissionController) WriteMetrics(b *strings.Builder) {
	st := c.Stats()
	writeHelpType(b, schedMetricPrefix+"running", "Sequences currently running (admitted) in the native serving scheduler.", "gauge")
	fmt.Fprintf(b, "%srunning %d\n", schedMetricPrefix, st.Running)
	writeHelpType(b, schedMetricPrefix+"waiting", "Sequences waiting for admission in the native serving scheduler.", "gauge")
	fmt.Fprintf(b, "%swaiting %d\n", schedMetricPrefix, st.Waiting)
	writeHelpType(b, schedMetricPrefix+"tokens_in_use", "Token admission budget currently held by the running set.", "gauge")
	fmt.Fprintf(b, "%stokens_in_use %d\n", schedMetricPrefix, st.TokensInUse)
	writeHelpType(b, schedMetricPrefix+"token_budget", "Configured token admission budget (0 = uncapped).", "gauge")
	prov := c.policy.TokenBudgetProvenance
	if prov == "" {
		prov = "default"
	}
	fmt.Fprintf(b, "%stoken_budget{provenance=\"%s\"} %d\n", schedMetricPrefix, prov, c.policy.TokenBudget)
	writeHelpType(b, schedMetricPrefix+"queued_tokens", "Token volume across sequences currently waiting for admission.", "gauge")
	fmt.Fprintf(b, "%squeued_tokens %d\n", schedMetricPrefix, st.QueuedTokens)
	writeHelpType(b, schedMetricPrefix+"max_num_seqs", "Configured max-num-seqs running-set cap (0 = uncapped).", "gauge")
	fmt.Fprintf(b, "%smax_num_seqs %d\n", schedMetricPrefix, c.policy.MaxNumSeqs)
	writeHelpType(b, schedMetricPrefix+"max_wait_rounds", "Oldest current waiter's age in admission rounds (starvation visibility).", "gauge")
	fmt.Fprintf(b, "%smax_wait_rounds %d\n", schedMetricPrefix, st.MaxWaitRounds)
	writeCounter(b, schedMetricPrefix+"admitted_total", "Requests promoted into the running set.", st.Admitted)
	writeCounter(b, schedMetricPrefix+"queued_total", "Requests placed on the waiting queue.", st.Queued)
	writeCounter(b, schedMetricPrefix+"shed_total", "Requests shed under overload (waiting queue at bound; HTTP 429).", st.Shed)
	writeCounter(b, schedMetricPrefix+"denied_total", "Requests rejected by a per-tenant trust verdict.", st.Denied)
	writeCounter(b, schedMetricPrefix+"refused_total", "Requests refused for impossible request envelopes (HTTP 400).", st.Refused)
}
