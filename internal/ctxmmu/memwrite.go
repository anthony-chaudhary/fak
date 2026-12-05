package ctxmmu

import (
	"fmt"
	"strings"
	"sync"
	"unicode"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

const ReasonMemoryNearDuplicate abi.ReasonCode = 1060

const ReasonMemoryNearDuplicateName = "MEMORY_NEAR_DUPLICATE"

const MemoryWriteMaxBytes = 16 << 10

const NearDuplicateJaccard = 0.85

// memShingleWords is the shingle width (word bigrams — see NearDuplicateJaccard).
const memShingleWords = 2

const DefaultMaxMemoryEntries = DefaultMaxHeld

type MemoryWriteVerdict struct {
	Admit       bool
	Reason      abi.ReasonCode
	Witness     string
	DuplicateOf string
}

type memEntry struct {
	id       string
	shingles map[string]struct{}
}

type MemoryWriteAdjudicator struct {
	mu         sync.Mutex
	entries    []memEntry // FIFO; oldest evicted past maxEntries
	maxEntries int
}

func NewMemoryWriteAdjudicator() *MemoryWriteAdjudicator {
	return NewMemoryWriteAdjudicatorWithLimit(DefaultMaxMemoryEntries)
}

func NewMemoryWriteAdjudicatorWithLimit(maxEntries int) *MemoryWriteAdjudicator {
	if maxEntries < 1 {
		maxEntries = DefaultMaxMemoryEntries
	}
	return &MemoryWriteAdjudicator{maxEntries: maxEntries}
}

func (a *MemoryWriteAdjudicator) Note(id string, body []byte) {
	sh := memShingles(body)
	if len(sh) == 0 {
		return
	}
	a.mu.Lock()
	a.entries = append(a.entries, memEntry{id: id, shingles: sh})
	if drop := len(a.entries) - a.maxEntries; drop > 0 {
		a.entries = append(a.entries[:0:0], a.entries[drop:]...)
	}
	a.mu.Unlock()
}

func (a *MemoryWriteAdjudicator) NotedLen() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.entries)
}

func (a *MemoryWriteAdjudicator) AdmitWrite(body []byte) MemoryWriteVerdict {
	if secretPattern.Match(body) {
		return refuseMemWrite(abi.ReasonSecretExfil, "secret_pattern",
			"body matches a secret shape (matched bytes withheld)", "")
	}
	if n := len(body); n > MemoryWriteMaxBytes {
		return refuseMemWrite(abi.ReasonOversize, "size_bound",
			fmt.Sprintf("%d bytes exceeds the %d-byte single-entry bound", n, MemoryWriteMaxBytes), "")
	}
	if id, sim, dup := a.nearestDuplicate(body); dup {
		return refuseMemWrite(ReasonMemoryNearDuplicate, "shingle_jaccard",
			fmt.Sprintf("near-duplicate of %s (similarity %.2f >= %.2f)", id, sim, NearDuplicateJaccard), id)
	}
	return MemoryWriteVerdict{Admit: true, Reason: abi.ReasonNone,
		Witness: "ctxmmu.memwrite NONE admitted"}
}

func refuseMemWrite(reason abi.ReasonCode, detector, detail, duplicateOf string) MemoryWriteVerdict {
	return MemoryWriteVerdict{
		Reason:      reason,
		Witness:     "ctxmmu.memwrite " + abi.ReasonName(reason) + " " + detector + " " + detail,
		DuplicateOf: duplicateOf,
	}
}

func (a *MemoryWriteAdjudicator) nearestDuplicate(body []byte) (id string, sim float64, dup bool) {
	sh := memShingles(body)
	if len(sh) == 0 {
		return "", 0, false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, e := range a.entries {
		if s := jaccard(sh, e.shingles); s > sim {
			sim, id = s, e.id
		}
	}
	return id, sim, sim >= NearDuplicateJaccard
}

func memShingles(body []byte) map[string]struct{} {
	words := strings.FieldsFunc(strings.ToLower(string(body)), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
	out := make(map[string]struct{}, len(words))
	if len(words) == 0 {
		return out
	}
	if len(words) < memShingleWords {
		out[strings.Join(words, " ")] = struct{}{}
		return out
	}
	for i := 0; i+memShingleWords <= len(words); i++ {
		out[strings.Join(words[i:i+memShingleWords], " ")] = struct{}{}
	}
	return out
}

// jaccard is |a∩b| / |a∪b| over shingle sets; 0 when either is empty.
func jaccard(a, b map[string]struct{}) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	small, large := a, b
	if len(small) > len(large) {
		small, large = large, small
	}
	inter := 0
	for s := range small {
		if _, ok := large[s]; ok {
			inter++
		}
	}
	return float64(inter) / float64(len(a)+len(b)-inter)
}

func init() {
	abi.RegisterReason(ReasonMemoryNearDuplicate, ReasonMemoryNearDuplicateName)
	abi.RegisterCapability("ctxmmu.memwrite.v1")
}
