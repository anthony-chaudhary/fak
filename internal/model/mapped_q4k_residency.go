package model

import (
	"fmt"
	"io"
	"sort"
	"strings"
)

// RetainMappedQ4KResidency prepares an ordinary resident model from the
// lifetime-transferring dense loader, before publication or session creation.
// Valid mapped payloads remain shared by CPU and Metal; other payloads are read
// into owned, page-aligned storage. Models with a positive dense bound or an
// expert streaming tier are refused. Callers must keep explicit streaming loads
// on their original path, including the zero-budget stream-through policy.
// A failed read leaves all tensor state and checkpoint ownership unchanged.
func (m *Model) RetainMappedQ4KResidency() error {
	if m == nil {
		return fmt.Errorf("model: cannot retain mapped Q4_K residency on a nil model")
	}
	owner := m.ensureWeightCloser()
	owner.mu.Lock()
	defer owner.mu.Unlock()
	if owner.closing || owner.closed {
		return fmt.Errorf("model: cannot retain mapped Q4_K residency after weight close has started")
	}
	if owner.sessions != 0 {
		return fmt.Errorf("model: cannot retain mapped Q4_K residency with %d active session(s)", owner.sessions)
	}
	if m.denseResidentBoundBytes > 0 || m.expertCheckpoint != nil {
		return fmt.Errorf("model: mapped Q4_K residency requires an ordinary unbounded resident load")
	}

	var prepared []mappedResidentWeight
	for name, qt := range m.q4kw {
		if qt != nil && qt.lazy != nil && len(qt.raw) == 0 {
			prepared = append(prepared, mappedResidentWeight{name: name, q4k: qt})
		}
	}
	for name, qt := range m.kqw {
		if qt != nil && qt.lazy != nil && len(qt.raw) == 0 {
			prepared = append(prepared, mappedResidentWeight{name: name, kquant: qt})
		}
	}
	if len(prepared) == 0 {
		return nil
	}
	if owner.c == nil {
		return fmt.Errorf("model: mapped Q4_K residency requires a retained checkpoint owner")
	}
	sort.Slice(prepared, func(i, j int) bool { return prepared[i].name < prepared[j].name })
	for i := range prepared {
		weight := &prepared[i]
		var lazy *LazyQ4KRange
		if qt := weight.q4k; qt != nil {
			lazy = qt.lazy
		} else {
			lazy = weight.kquant.lazy
		}
		var err error
		weight.raw, err = mappedResidentPayload(lazy)
		if err != nil {
			return fmt.Errorf("model: retain mapped Q4_K residency for %s: %w", weight.name, err)
		}
	}
	// The dense descriptor loader also defers eligible non-Q4 K-quants. Prepare
	// them here so this resident selection preserves their eager CPU residency.
	for i := range prepared {
		weight := &prepared[i]
		if weight.q4k != nil {
			weight.q4k.raw = weight.raw
		} else {
			weight.kquant.raw = weight.raw
		}
		weight.raw = nil
		weight.name = ""
	}
	owner.c = &mappedResidentWeightCloser{owner: owner.c, weights: prepared}
	return nil
}

func mappedResidentPayload(lazy *LazyQ4KRange) ([]byte, error) {
	if span, offset, ok := mappedLazyRaw(lazy); ok {
		end := offset + lazy.Bytes
		return span[offset:end:end], nil
	}
	// The shared materializer is format-agnostic: it reads only the range's
	// byte count and offset. Use a fresh tensor and copied descriptor so reader
	// validation cannot mutate the unpublished Q4 or K-quant tensor state.
	tensor := q4kTensor{}
	if lazy != nil {
		source := *lazy
		if source.Reader != nil {
			source.Reader = mappedResidencyReaderAt{source.Reader}
		}
		tensor.lazy = &source
	}
	return tensor.materializeRaw()
}

type mappedResidencyReaderAt struct{ io.ReaderAt }

func (r mappedResidencyReaderAt) ReadAt(p []byte, offset int64) (int, error) {
	n, err := r.ReaderAt.ReadAt(p, offset)
	if n != len(p) && err == nil {
		return n, io.ErrUnexpectedEOF
	}
	return n, err
}

type mappedResidentWeight struct {
	name   string
	q4k    *q4kTensor
	kquant *kQuantTensor
	raw    []byte
}

type mappedResidentWeightCloser struct {
	owner   io.Closer
	weights []mappedResidentWeight
}

func (c *mappedResidentWeightCloser) Close() error {
	// CloseWeights has already detached sessions and released native handles.
	// Drop CPU views before the checkpoint owner unmaps their shared backing.
	for _, weight := range c.weights {
		if weight.q4k != nil {
			weight.q4k.raw, weight.q4k.lazy = nil, nil
		} else {
			weight.kquant.raw, weight.kquant.lazy = nil, nil
		}
	}
	c.weights = nil
	return c.owner.Close()
}

// MappedQ4KResidencyPlan summarizes which Q4_K / k-quant tensors were pinned hot
// in mapped/aligned storage and which cold tensors remain lazy-streamed.
type MappedQ4KResidencyPlan struct {
	BudgetBytes   int64
	PinnedBytes   int64
	StreamedBytes int64
	PinnedNames   []string
	StreamedNames []string
}

// isHotQ4KProjectionName reports whether name is a hot attention, shared-MLP,
// or head/embedding projection that should be pinned before cold routed/layer tensors.
func isHotQ4KProjectionName(name string) bool {
	if name == "lm_head.weight" || name == tiedEmbeddingName || name == "token_embd.weight" || name == "output.weight" {
		return true
	}
	if strings.Contains(name, ".self_attn.") || strings.Contains(name, ".linear_attn.") {
		return true
	}
	if strings.Contains(name, ".mlp.shared_expert") || strings.Contains(name, "shexp") {
		return true
	}
	if strings.Contains(name, ".mlp.gate_proj.") || strings.Contains(name, ".mlp.up_proj.") || strings.Contains(name, ".mlp.down_proj.") {
		return true
	}
	return false
}

// RetainMappedQ4KHotResidency pins hot Q4_K_M attention, shared-MLP, and head
// projections up to budgetBytes while leaving cold layers lazy for streaming.
// If budgetBytes <= 0 and m.denseResidentBoundBytes > 0, m.denseResidentBoundBytes
// is used as the ceiling; if both are <= 0, all hot projections are pinned and
// cold projections remain lazy-streamed.
func (m *Model) RetainMappedQ4KHotResidency(budgetBytes int64) (MappedQ4KResidencyPlan, error) {
	var plan MappedQ4KResidencyPlan
	if m == nil {
		return plan, fmt.Errorf("model: cannot retain mapped Q4_K hot residency on a nil model")
	}
	owner := m.ensureWeightCloser()
	owner.mu.Lock()
	defer owner.mu.Unlock()
	if owner.closing || owner.closed {
		return plan, fmt.Errorf("model: cannot retain mapped Q4_K hot residency after weight close has started")
	}
	if owner.sessions != 0 {
		return plan, fmt.Errorf("model: cannot retain mapped Q4_K hot residency with %d active session(s)", owner.sessions)
	}
	if budgetBytes <= 0 && m.denseResidentBoundBytes > 0 {
		budgetBytes = m.denseResidentBoundBytes
	}
	plan.BudgetBytes = budgetBytes

	type candidate struct {
		name  string
		q4k   *q4kTensor
		kq    *kQuantTensor
		lazy  *LazyQ4KRange
		bytes int64
		hot   bool
	}
	var cands []candidate
	for name, qt := range m.q4kw {
		if qt != nil && qt.lazy != nil && len(qt.raw) == 0 {
			cands = append(cands, candidate{
				name:  name,
				q4k:   qt,
				lazy:  qt.lazy,
				bytes: int64(qt.lazy.Bytes),
				hot:   isHotQ4KProjectionName(name),
			})
		}
	}
	for name, qt := range m.kqw {
		if qt != nil && qt.lazy != nil && len(qt.raw) == 0 {
			cands = append(cands, candidate{
				name:  name,
				kq:    qt,
				lazy:  qt.lazy,
				bytes: int64(qt.lazy.Bytes),
				hot:   isHotQ4KProjectionName(name),
			})
		}
	}
	if len(cands) == 0 {
		return plan, nil
	}
	sort.Slice(cands, func(i, j int) bool { return cands[i].name < cands[j].name })

	var toPin []candidate
	for _, c := range cands {
		if !c.hot {
			plan.StreamedNames = append(plan.StreamedNames, c.name)
			plan.StreamedBytes += c.bytes
			continue
		}
		if budgetBytes > 0 && plan.PinnedBytes+c.bytes > budgetBytes {
			plan.StreamedNames = append(plan.StreamedNames, c.name)
			plan.StreamedBytes += c.bytes
			continue
		}
		toPin = append(toPin, c)
		plan.PinnedBytes += c.bytes
		plan.PinnedNames = append(plan.PinnedNames, c.name)
	}
	if len(toPin) == 0 {
		return plan, nil
	}
	if owner.c == nil {
		return MappedQ4KResidencyPlan{}, fmt.Errorf("model: mapped Q4_K hot residency requires a retained checkpoint owner")
	}

	ledger := m.denseLedger()
	if ledger != nil {
		ledger.mu.Lock()
		defer ledger.mu.Unlock()
		if !ledger.canRetainLocked(plan.PinnedBytes) {
			return MappedQ4KResidencyPlan{}, fmt.Errorf("model: hot Q4_K residency %d bytes exceeds dense resident bound %d (retained=%d)", plan.PinnedBytes, ledger.bound, ledger.retained)
		}
	}

	prepared := make([]mappedResidentWeight, len(toPin))
	for i, c := range toPin {
		raw, err := mappedResidentPayload(c.lazy)
		if err != nil {
			return MappedQ4KResidencyPlan{}, fmt.Errorf("model: retain mapped Q4_K hot residency for %s: %w", c.name, err)
		}
		prepared[i] = mappedResidentWeight{
			q4k:    c.q4k,
			kquant: c.kq,
			raw:    raw,
		}
	}
	if ledger != nil {
		ledger.retained += plan.PinnedBytes
	}
	for i := range prepared {
		w := &prepared[i]
		if w.q4k != nil {
			w.q4k.raw = w.raw
		} else {
			w.kquant.raw = w.raw
		}
		w.raw = nil
	}
	owner.c = &mappedResidentWeightCloser{owner: owner.c, weights: prepared}
	return plan, nil
}
