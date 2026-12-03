package metalgemm

import (
	"fmt"
	"sync"
)

// RoundPipelineConfig configures speculative round pipelining:
// early proposal submission, polled completion packets, and async state replay.
type RoundPipelineConfig struct {
	MaxDraftDepth       int
	EnableEarlyProposal bool
	EnableAsyncReplay   bool
}

// RoundProposal describes a speculative draft proposal for a single round.
type RoundProposal struct {
	RoundID     int
	DraftTokens []int32
}

// RoundPacket captures the polled verification outcome for a pipelined round.
type RoundPacket struct {
	RoundID       int
	AcceptedCount int
	BonusToken    int32
	Ready         bool
	Err           error
}

// PipelineReceipt summarizes overlap and execution counts across pipelined rounds.
type PipelineReceipt struct {
	RoundsCompleted     int
	OverlappedProposals int
	PolledPackets       int
	AsyncReplays        int
}

// RoundPipeline coordinates host/device overlap across speculative verify rounds.
type RoundPipeline struct {
	cfg RoundPipelineConfig

	mu          sync.Mutex
	proposals   map[int]RoundProposal
	packets     map[int]RoundPacket
	replayWait  map[int]chan error
	lastRoundID int
	receipt     PipelineReceipt
}

// NewRoundPipeline constructs a RoundPipeline with validated configuration.
func NewRoundPipeline(cfg RoundPipelineConfig) (*RoundPipeline, error) {
	if cfg.MaxDraftDepth <= 0 {
		return nil, fmt.Errorf("metalgemm: round pipeline MaxDraftDepth must be positive, got %d", cfg.MaxDraftDepth)
	}
	return &RoundPipeline{
		cfg:         cfg,
		proposals:   make(map[int]RoundProposal),
		packets:     make(map[int]RoundPacket),
		replayWait:  make(map[int]chan error),
		lastRoundID: -1,
	}, nil
}

// SubmitEarlyProposal stages draft tokens for roundID while an earlier round may still be in flight.
func (p *RoundPipeline) SubmitEarlyProposal(roundID int, draftTokens []int32) (bool, error) {
	if roundID < 0 {
		return false, fmt.Errorf("metalgemm: round pipeline invalid roundID %d", roundID)
	}
	if len(draftTokens) == 0 || len(draftTokens) > p.cfg.MaxDraftDepth {
		return false, fmt.Errorf("metalgemm: round pipeline draft len %d outside [1,%d]", len(draftTokens), p.cfg.MaxDraftDepth)
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	if _, exists := p.proposals[roundID]; exists {
		return false, fmt.Errorf("metalgemm: round pipeline duplicate proposal for round %d", roundID)
	}

	overlapped := false
	if p.cfg.EnableEarlyProposal && p.lastRoundID >= 0 {
		if pkt, ok := p.packets[p.lastRoundID]; !ok || !pkt.Ready {
			overlapped = true
			p.receipt.OverlappedProposals++
		}
	}

	copied := append([]int32(nil), draftTokens...)
	p.proposals[roundID] = RoundProposal{
		RoundID:     roundID,
		DraftTokens: copied,
	}
	p.packets[roundID] = RoundPacket{
		RoundID: roundID,
		Ready:   false,
	}
	if roundID > p.lastRoundID {
		p.lastRoundID = roundID
	}
	return overlapped, nil
}

// CompletePacket publishes the verification result for roundID so PollPacket can observe it.
func (p *RoundPipeline) CompletePacket(roundID, acceptedCount int, bonusToken int32, err error) error {
	if roundID < 0 {
		return fmt.Errorf("metalgemm: round pipeline invalid roundID %d", roundID)
	}
	if acceptedCount < 0 {
		return fmt.Errorf("metalgemm: round pipeline negative acceptedCount %d", acceptedCount)
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	prop, ok := p.proposals[roundID]
	if !ok {
		return fmt.Errorf("metalgemm: round pipeline unknown round %d", roundID)
	}
	if acceptedCount > len(prop.DraftTokens) {
		return fmt.Errorf("metalgemm: round pipeline acceptedCount %d > draft len %d", acceptedCount, len(prop.DraftTokens))
	}

	p.packets[roundID] = RoundPacket{
		RoundID:       roundID,
		AcceptedCount: acceptedCount,
		BonusToken:    bonusToken,
		Ready:         true,
		Err:           err,
	}
	p.receipt.RoundsCompleted++
	return nil
}

// PollPacket non-blockingly checks whether roundID's verification packet is ready.
func (p *RoundPipeline) PollPacket(roundID int) (RoundPacket, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()

	p.receipt.PolledPackets++
	pkt, ok := p.packets[roundID]
	if !ok || !pkt.Ready {
		return RoundPacket{RoundID: roundID, Ready: false}, false
	}
	return pkt, true
}

// StartAsyncReplay launches state replay for roundID asynchronously when EnableAsyncReplay is true,
// or executes it inline otherwise. Call WaitReplay before committing dependent state.
func (p *RoundPipeline) StartAsyncReplay(roundID int, replayFn func() error) error {
	if roundID < 0 {
		return fmt.Errorf("metalgemm: round pipeline invalid roundID %d", roundID)
	}
	if replayFn == nil {
		return fmt.Errorf("metalgemm: round pipeline replayFn must be non-nil")
	}

	p.mu.Lock()
	if _, ok := p.proposals[roundID]; !ok {
		p.mu.Unlock()
		return fmt.Errorf("metalgemm: round pipeline unknown round %d", roundID)
	}
	if _, exists := p.replayWait[roundID]; exists {
		p.mu.Unlock()
		return fmt.Errorf("metalgemm: round pipeline replay already started for round %d", roundID)
	}
	ch := make(chan error, 1)
	p.replayWait[roundID] = ch
	async := p.cfg.EnableAsyncReplay
	p.receipt.AsyncReplays++
	p.mu.Unlock()

	if async {
		go func() {
			ch <- replayFn()
			close(ch)
		}()
		return nil
	}

	err := replayFn()
	ch <- err
	close(ch)
	return err
}

// WaitReplay blocks until the replay for roundID finishes and returns its error.
func (p *RoundPipeline) WaitReplay(roundID int) error {
	p.mu.Lock()
	ch, ok := p.replayWait[roundID]
	p.mu.Unlock()
	if !ok {
		return fmt.Errorf("metalgemm: round pipeline no replay started for round %d", roundID)
	}
	err, open := <-ch
	if !open {
		return nil
	}
	return err
}

// Receipt returns a snapshot of the pipeline execution counters.
func (p *RoundPipeline) Receipt() PipelineReceipt {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.receipt
}
