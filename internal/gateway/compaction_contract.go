package gateway

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/ctxplan"
)

const compactionContractVersion = 1

const compactionContractInstruction = "continue-do-not-wrap-up"

const maxReplayablePageDigests = 32

// maxRetentionEffects bounds provenance metadata independently of transcript size.
const maxRetentionEffects = 32

func compactionContractFrom(pages []ctxplan.Page, els [][]byte, plan ctxplan.EvictionPlan) *CompactionContract {
	if len(plan.Evict) == 0 {
		return nil
	}
	byID := make(map[string]int, len(pages))
	for i, p := range pages {
		byID[p.ID] = i
	}
	kept := map[ctxplan.SurvivalClass]int{}
	evicted := map[ctxplan.SurvivalClass]int{}
	contract := &CompactionContract{
		ContractVersion: compactionContractVersion,
		Instruction:     compactionContractInstruction,
	}
	for _, id := range plan.Keep {
		if i, ok := byID[id]; ok {
			kept[pages[i].Class()]++
		}
	}
	for _, id := range plan.Evict {
		i, ok := byID[id]
		if !ok {
			continue
		}
		class := pages[i].Class()
		evicted[class]++
		if i >= len(els) {
			continue
		}
		contract.EvictedByteCount += len(els[i])
		if class == ctxplan.ClassReplayable && len(contract.ReplayablePageDigests) < maxReplayablePageDigests {
			sum := sha256.Sum256(els[i])
			contract.ReplayablePageDigests = append(contract.ReplayablePageDigests, hex.EncodeToString(sum[:]))
		}
	}
	evictedIDs := make(map[string]bool, len(plan.Evict))
	for _, id := range plan.Evict {
		evictedIDs[id] = true
	}
	for _, p := range pages {
		outcome := "kept"
		if evictedIDs[p.ID] {
			outcome = "evicted"
		}
		for _, annotation := range p.Retention {
			if annotation.Intent == ctxplan.RetentionNeutral || len(contract.RetentionEffects) >= maxRetentionEffects {
				continue
			}
			contract.RetentionEffects = append(contract.RetentionEffects, RetentionEffect{
				PageID: p.ID, Intent: string(annotation.Intent), Source: annotation.Source, Outcome: outcome,
			})
		}
	}
	for _, class := range []ctxplan.SurvivalClass{ctxplan.ClassPinned, ctxplan.ClassReplayable, ctxplan.ClassEvictable} {
		if kept[class] == 0 && evicted[class] == 0 {
			continue
		}
		contract.PreservedClasses = append(contract.PreservedClasses, PreservedClassSplit{
			Class: class.String(), Kept: kept[class], Evicted: evicted[class],
		})
	}
	return contract
}

func anthropicMessageElements(raw []byte) [][]byte {
	var doc struct {
		Messages []json.RawMessage `json:"messages"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil
	}
	els := make([][]byte, 0, len(doc.Messages))
	for _, el := range doc.Messages {
		els = append(els, el)
	}
	return els
}

func (s *Server) noteCompactionContract(trace string, c *CompactionContract) {
	if s == nil || c == nil || strings.TrimSpace(trace) == "" {
		return
	}
	s.compactionContractMu.Lock()
	defer s.compactionContractMu.Unlock()
	if s.compactionContract == nil {
		s.compactionContract = map[string]*CompactionContract{}
	}
	if _, seen := s.compactionContract[trace]; !seen && len(s.compactionContract) >= maxResetHealthSessions {
		for k := range s.compactionContract {
			delete(s.compactionContract, k)
			break
		}
	}
	s.compactionContract[trace] = c
}

func (s *Server) takeCompactionContract(trace string) *CompactionContract {
	if s == nil || strings.TrimSpace(trace) == "" {
		return nil
	}
	s.compactionContractMu.Lock()
	defer s.compactionContractMu.Unlock()
	c, ok := s.compactionContract[trace]
	if !ok {
		return nil
	}
	delete(s.compactionContract, trace)
	return c
}

func compactionContractNote(c *CompactionContract) string {
	if c == nil {
		return ""
	}
	var b strings.Builder
	b.WriteString("[fak] context compaction boundary (contract v")
	b.WriteString(strconv.Itoa(c.ContractVersion))
	b.WriteString("): kept/evicted by survival class — ")
	for i, split := range c.PreservedClasses {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString(split.Class)
		b.WriteString(" ")
		b.WriteString(strconv.Itoa(split.Kept))
		b.WriteString("/")
		b.WriteString(strconv.Itoa(split.Kept + split.Evicted))
	}
	b.WriteString("; ")
	b.WriteString(strconv.Itoa(c.EvictedByteCount))
	b.WriteString(" bytes evicted")
	if n := replayableEvictedCount(c); n > 0 {
		b.WriteString("; ")
		b.WriteString(strconv.Itoa(n))
		b.WriteString(" evicted page(s) are REPLAYABLE — their full bytes are recoverable by digest")
	}
	b.WriteString(". Older turns were shed to fit the window; the task is unchanged and unfinished. ")
	b.WriteString(compactionContractInstruction)
	b.WriteString(": keep working, do not summarize and stop.")
	return b.String()
}

func replayableEvictedCount(c *CompactionContract) int {
	for _, split := range c.PreservedClasses {
		if split.Class == ctxplan.ClassReplayable.String() {
			return split.Evicted
		}
	}
	return 0
}
