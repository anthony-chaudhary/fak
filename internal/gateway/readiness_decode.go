package gateway

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/pkg/deploykit/coherence"
)

type degenerateKind string

const (
	decodeCoherent        degenerateKind = ""
	decodeEmpty           degenerateKind = "empty"
	decodePunctuation     degenerateKind = "punctuation_only"
	decodeRepeatedToken   degenerateKind = "repeated_single_token"
	decodeSequenceMissing degenerateKind = degenerateKind(coherence.SequenceMissing)

	repeatThreshold = 4
)

func classifyDecode(text string) degenerateKind {
	trimmed := strings.TrimSpace(text)
	switch {
	case trimmed == "":
		return decodeEmpty
	case punctuationOnly(trimmed):
		return decodePunctuation
	case repeatedSingleToken(trimmed):
		return decodeRepeatedToken
	default:
		return decodeCoherent
	}
}

func punctuationOnly(text string) bool {
	for _, r := range text {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return false
		}
	}
	return true
}

func repeatedSingleToken(text string) bool {
	if fields := strings.Fields(text); len(fields) >= repeatThreshold {
		if allSameString(fields) {
			return true
		}
	}
	if runes := []rune(text); len(runes) >= repeatThreshold {
		if allSameRune(runes) {
			return true
		}
	}
	return false
}

func allSameString(xs []string) bool {
	for _, x := range xs[1:] {
		if x != xs[0] {
			return false
		}
	}
	return true
}

func allSameRune(rs []rune) bool {
	for _, r := range rs[1:] {
		if r != rs[0] {
			return false
		}
	}
	return true
}

type startupDecodeProbe struct {
	mu     sync.Mutex
	probed bool
	kind   degenerateKind
	sample string // bounded snapshot of the decoded output, for the /healthz reason
	count  int    // armed known-answer count probe N; 0 = not armed
}

func (p *startupDecodeProbe) arm(n int) {
	if n > coherence.MaxCount {
		n = coherence.MaxCount
	}
	if n < 0 {
		n = 0
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.count = n
}

func (p *startupDecodeProbe) armedCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.count
}

func (p *startupDecodeProbe) setCount(text string, n int) {
	kind := classifyDecode(text)
	if kind == decodeCoherent && coherence.Check(text, n) != coherence.Coherent {
		kind = decodeSequenceMissing
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.probed, p.kind, p.sample = true, kind, boundedSample(text)
}

func (p *startupDecodeProbe) set(text string) {
	kind := classifyDecode(text)
	p.mu.Lock()
	defer p.mu.Unlock()
	p.probed, p.kind, p.sample = true, kind, boundedSample(text)
}

func (p *startupDecodeProbe) degenerate() (kind degenerateKind, sample string, ok bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.probed || p.kind == decodeCoherent {
		return decodeCoherent, "", false
	}
	return p.kind, p.sample, true
}

func boundedSample(text string) string {
	const max = 80
	s := strings.ReplaceAll(strings.TrimSpace(text), "\n", " ")
	if len(s) > max {
		return s[:max]
	}
	return s
}

func (s *Server) SetStartupDecodeProbe(text string) {
	if s == nil {
		return
	}
	s.startupDecode.set(text)
}

func (s *Server) ArmCoherenceProbe(n int) {
	if s == nil {
		return
	}
	s.startupDecode.arm(n)
}

func (s *Server) runStartupCoherenceProbe(ctx context.Context, ceiling time.Duration) error {
	n := s.startupDecode.armedCount()
	if n <= 0 || s.planner == nil {
		return nil
	}
	greedy := 0.0
	msgs := []agent.Message{{Role: agent.RoleUser, Content: coherence.CountPrompt(n)}}
	start := time.Now()
	done := make(chan struct{})
	var comp *agent.Completion
	var compErr error
	go func() {
		comp, compErr = s.completeBootProbe(ctx, msgs,
			agent.WithMaxTokens(coherence.MaxTokens(n)), agent.WithTemperature(&greedy))
		close(done)
	}()
	var timeout <-chan time.Time
	if ceiling > 0 {
		timer := time.NewTimer(ceiling)
		defer timer.Stop()
		timeout = timer.C
	}
	select {
	case <-done:
	case <-ctx.Done():
		return ctx.Err()
	case <-timeout:
		return fmt.Errorf("%w: startup coherence probe did not answer after %s (ceiling %s) — readiness held as warmup_failed",
			ErrWarmupTimeout, time.Since(start).Round(time.Millisecond), ceiling)
	}
	if compErr != nil {
		return fmt.Errorf("startup coherence probe: %w", compErr)
	}
	text := ""
	if comp != nil {
		text = comp.Message.Content
	}
	s.startupDecode.setCount(text, n)
	if kind, sample, bad := s.startupDecode.degenerate(); bad && s.logf != nil {
		s.logf("[NOT READY] startup coherence probe failed kind=%s count=%d sample=%q — check binary/shader-set identity", kind, n, sample)
	}
	return nil
}
