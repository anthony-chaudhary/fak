package gateway

import (
	"fmt"
	"sort"
	"strings"
	"sync"
)

type PreemptionMode uint8

const (
	PreemptSwap PreemptionMode = iota
	PreemptRecompute
)

func (m PreemptionMode) String() string {
	switch m {
	case PreemptSwap:
		return "swap"
	case PreemptRecompute:
		return "recompute"
	}
	return "unknown"
}

type VictimRule uint8

const (
	VictimMostRecent VictimRule = iota
	VictimLowestPriority
)

// String renders a victim rule as its lowercase token; out-of-range renders "unknown".
func (r VictimRule) String() string {
	switch r {
	case VictimMostRecent:
		return "most-recent"
	case VictimLowestPriority:
		return "lowest-priority"
	}
	return "unknown"
}

type PreemptionPolicy struct {
	// Mode selects swap vs recompute for every preemption (acceptance bullet 4).
	Mode PreemptionMode
	// Victim selects the deterministic victim-selection order (acceptance bullet 5).
	Victim      VictimRule
	MaxBlocks   int
	AgingRounds int
}

func DefaultPreemptionPolicy() PreemptionPolicy {
	return PreemptionPolicy{Mode: PreemptSwap, Victim: VictimMostRecent, AgingRounds: 1}
}

type KVSeq struct {
	TraceID      string
	Priority     int    // lower is higher (Priority-ascending, like SeqRequest/admission.go)
	Blocks       int    // KV-block footprint held in the paged pool
	PromptTokens int    // tokens to re-prefill on a recompute readmit
	KV           []byte // serialized KV; the swap payload, round-tripped byte-for-byte
}

type PreemptionEvent struct {
	TraceID string
	Mode    PreemptionMode
	Blocks  int    // KV blocks freed back to the pool
	Bytes   int    // KV bytes swapped to host DRAM (0 for recompute)
	Reason  string // victim-selection reason token (the VictimRule that picked it)
}

// AdmitResult is the outcome of offering a sequence to the KV-block pool.
type AdmitResult struct {
	Admitted  bool              // the newcomer entered the running set
	Preempted []PreemptionEvent // victims preempted to make room, in preemption order
	Reason    string            // when !Admitted, why (e.g. "exceeds-capacity", "outranked")
}

type ReadmitTicket struct {
	TraceID        string
	Mode           PreemptionMode
	NeedsRecompute bool   // recompute mode: the caller must re-prefill PromptTokens
	PromptTokens   int    // tokens to re-prefill (recompute)
	KV             []byte // restored KV bytes (swap) — byte-identical to the swapped-out blob
}

type PreemptionStats struct {
	Running           int   // running sequences right now (gauge)
	UsedBlocks        int   // KV blocks held by the running set right now (gauge)
	SwappedOut        int   // sequences currently swapped/awaiting readmit (gauge)
	MaxPreemptRounds  int64 // oldest current victim's age in readmit rounds (starvation, gauge)
	Preemptions       int64 // cumulative preemptions (counter)
	SwapPreemptions   int64 // cumulative swap-mode preemptions (counter)
	RecomputeCount    int64 // cumulative recompute-mode preemptions (counter)
	SwapBytes         int64 // cumulative KV bytes swapped to host DRAM (counter)
	Readmitted        int64 // cumulative victims readmitted (counter)
	SwapRestoredBytes int64 // cumulative KV bytes restored from host on readmit (counter)
}

type KVPreemptor struct {
	mu        sync.Mutex
	policy    PreemptionPolicy
	running   map[string]*runSeq // admitted, holding KV blocks, keyed by TraceID
	used      int                // Σ running[*].Blocks, maintained incrementally
	preempted []*victimSeq       // swapped-out / awaiting-recompute victims, awaiting readmit
	seqNo     int64              // monotone admit counter (orders "most-recently-admitted")
	round     int64              // monotone readmit-round counter (drives aging)
	stats     PreemptionStats    // cumulative counters (gauges derived in Stats)
}

type runSeq struct {
	seq   KVSeq
	seqNo int64
}

type victimSeq struct {
	seq          KVSeq
	mode         PreemptionMode
	preemptedRnd int64
	kv           []byte // swap: the held bytes, returned verbatim on readmit; nil for recompute
}

// NewKVPreemptor builds a preemptor under the given policy.
func NewKVPreemptor(p PreemptionPolicy) *KVPreemptor {
	return &KVPreemptor{policy: p, running: map[string]*runSeq{}}
}

func (c *KVPreemptor) Admit(seq KVSeq) AdmitResult {
	c.mu.Lock()
	defer c.mu.Unlock()

	// Gate: no block bound ⇒ no page granularity ⇒ no preemption (contiguous-cache path).
	if c.policy.MaxBlocks <= 0 {
		c.admitLocked(seq)
		return AdmitResult{Admitted: true}
	}
	if seq.Blocks > c.policy.MaxBlocks {
		return AdmitResult{Admitted: false, Reason: "exceeds-capacity"}
	}
	free := c.policy.MaxBlocks - c.used
	if seq.Blocks <= free {
		c.admitLocked(seq)
		return AdmitResult{Admitted: true}
	}

	need := seq.Blocks - free
	victims := c.eligibleVictimsLocked(seq)
	var reclaimable int
	for _, v := range victims {
		reclaimable += v.seq.Blocks
		if reclaimable >= need {
			break
		}
	}
	if reclaimable < need {
		return AdmitResult{Admitted: false, Reason: "outranked"}
	}

	var events []PreemptionEvent
	freed := 0
	for _, v := range victims {
		ev := c.preemptLocked(v)
		events = append(events, ev)
		freed += ev.Blocks
		if freed >= need {
			break
		}
	}
	c.admitLocked(seq)
	return AdmitResult{Admitted: true, Preempted: events}
}

func (c *KVPreemptor) eligibleVictimsLocked(newcomer KVSeq) []*runSeq {
	out := make([]*runSeq, 0, len(c.running))
	for _, r := range c.running {
		if r.seq.TraceID == newcomer.TraceID {
			continue
		}
		if c.policy.Victim == VictimLowestPriority && r.seq.Priority <= newcomer.Priority {
			continue // never evict an equal-or-higher-priority incumbent for this newcomer
		}
		out = append(out, r)
	}
	sort.SliceStable(out, func(i, j int) bool {
		switch c.policy.Victim {
		case VictimLowestPriority:
			if out[i].seq.Priority != out[j].seq.Priority {
				return out[i].seq.Priority > out[j].seq.Priority // least important first
			}
			// tie: newest first (least sunk cost), then TraceID for total determinism
			if out[i].seqNo != out[j].seqNo {
				return out[i].seqNo > out[j].seqNo
			}
			return out[i].seq.TraceID < out[j].seq.TraceID
		default: // VictimMostRecent
			if out[i].seqNo != out[j].seqNo {
				return out[i].seqNo > out[j].seqNo // most-recently-admitted first
			}
			return out[i].seq.TraceID < out[j].seq.TraceID
		}
	})
	return out
}

func (c *KVPreemptor) preemptLocked(r *runSeq) PreemptionEvent {
	delete(c.running, r.seq.TraceID)
	c.used -= r.seq.Blocks
	if c.used < 0 {
		c.used = 0
	}
	v := &victimSeq{seq: r.seq, mode: c.policy.Mode, preemptedRnd: c.round}
	ev := PreemptionEvent{
		TraceID: r.seq.TraceID,
		Mode:    c.policy.Mode,
		Blocks:  r.seq.Blocks,
		Reason:  c.policy.Victim.String(),
	}
	c.stats.Preemptions++
	if c.policy.Mode == PreemptSwap {
		v.kv = append([]byte(nil), r.seq.KV...)
		ev.Bytes = len(v.kv)
		c.stats.SwapPreemptions++
		c.stats.SwapBytes += int64(len(v.kv))
	} else {
		c.stats.RecomputeCount++
	}
	c.preempted = append(c.preempted, v)
	return ev
}

func (c *KVPreemptor) Readmit() []ReadmitTicket {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.round++
	if len(c.preempted) == 0 {
		return nil
	}
	sort.SliceStable(c.preempted, func(i, j int) bool {
		ei, ej := c.effectivePriorityLocked(c.preempted[i]), c.effectivePriorityLocked(c.preempted[j])
		if ei != ej {
			return ei < ej // lower effective priority served first
		}
		if c.preempted[i].preemptedRnd != c.preempted[j].preemptedRnd {
			return c.preempted[i].preemptedRnd < c.preempted[j].preemptedRnd // older victim first
		}
		return c.preempted[i].seq.TraceID < c.preempted[j].seq.TraceID
	})

	var tickets []ReadmitTicket
	kept := c.preempted[:0:0]
	blocked := false
	for _, v := range c.preempted {
		free := c.policy.MaxBlocks - c.used
		if blocked || v.seq.Blocks > free {
			blocked = true // head-of-line: do not let a smaller younger victim jump an aged one
			kept = append(kept, v)
			continue
		}
		c.admitLocked(v.seq)
		c.stats.Readmitted++
		t := ReadmitTicket{TraceID: v.seq.TraceID, Mode: v.mode}
		if v.mode == PreemptSwap {
			t.KV = v.kv // byte-identical to the swapped-out blob
			c.stats.SwapRestoredBytes += int64(len(v.kv))
		} else {
			t.NeedsRecompute = true
			t.PromptTokens = v.seq.PromptTokens
		}
		tickets = append(tickets, t)
	}
	c.preempted = append([]*victimSeq(nil), kept...)
	return tickets
}

func (c *KVPreemptor) Complete(traceID string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	r, ok := c.running[traceID]
	if !ok {
		return false
	}
	delete(c.running, traceID)
	c.used -= r.seq.Blocks
	if c.used < 0 {
		c.used = 0
	}
	return true
}

func (c *KVPreemptor) admitLocked(seq KVSeq) {
	c.seqNo++
	c.running[seq.TraceID] = &runSeq{seq: seq, seqNo: c.seqNo}
	c.used += seq.Blocks
}

func (c *KVPreemptor) effectivePriorityLocked(v *victimSeq) int {
	if c.policy.AgingRounds <= 0 {
		return v.seq.Priority
	}
	waited := c.round - v.preemptedRnd
	if waited < 0 {
		waited = 0
	}
	return v.seq.Priority - int(waited/int64(c.policy.AgingRounds))
}

// Stats returns the live gauges plus cumulative counters.
func (c *KVPreemptor) Stats() PreemptionStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	st := c.stats
	st.Running = len(c.running)
	st.UsedBlocks = c.used
	st.SwappedOut = len(c.preempted)
	st.MaxPreemptRounds = c.maxPreemptRoundsLocked()
	return st
}

func (c *KVPreemptor) maxPreemptRoundsLocked() int64 {
	var oldest int64
	for _, v := range c.preempted {
		if w := c.round - v.preemptedRnd; w > oldest {
			oldest = w
		}
	}
	return oldest
}

func (c *KVPreemptor) WriteMetrics(b *strings.Builder) {
	st := c.Stats()
	p := schedMetricPrefix + "preempt_"
	writeHelpType(b, p+"running", "Sequences currently running (holding KV blocks) under the preemptor.", "gauge")
	fmt.Fprintf(b, "%srunning %d\n", p, st.Running)
	writeHelpType(b, p+"used_blocks", "KV blocks currently held by the running set.", "gauge")
	fmt.Fprintf(b, "%sused_blocks %d\n", p, st.UsedBlocks)
	writeHelpType(b, p+"max_blocks", "Configured paged-KV block capacity (0 = no paged pool; preemption disarmed).", "gauge")
	fmt.Fprintf(b, "%smax_blocks %d\n", p, c.policy.MaxBlocks)
	writeHelpType(b, p+"swapped_out", "Sequences currently swapped/awaiting readmit (preempted).", "gauge")
	fmt.Fprintf(b, "%sswapped_out %d\n", p, st.SwappedOut)
	writeHelpType(b, p+"victim_rule", "Active victim-selection rule (0=most-recent, 1=lowest-priority).", "gauge")
	fmt.Fprintf(b, "%svictim_rule %d\n", p, c.policy.Victim)
	writeHelpType(b, p+"max_wait_rounds", "Oldest current victim's age in readmit rounds (starvation visibility).", "gauge")
	fmt.Fprintf(b, "%smax_wait_rounds %d\n", p, st.MaxPreemptRounds)
	writeCounter(b, p+"total", "Sequences preempted under KV-block exhaustion.", st.Preemptions)
	writeCounter(b, p+"swap_total", "Preemptions taken via KV swap-to-host.", st.SwapPreemptions)
	writeCounter(b, p+"recompute_total", "Preemptions taken via drop-and-recompute.", st.RecomputeCount)
	writeCounter(b, p+"swap_bytes_total", "KV bytes swapped out to host DRAM.", st.SwapBytes)
	writeCounter(b, p+"readmitted_total", "Preempted sequences readmitted to the running set.", st.Readmitted)
	writeCounter(b, p+"swap_restored_bytes_total", "KV bytes restored from host DRAM on readmit.", st.SwapRestoredBytes)
}
