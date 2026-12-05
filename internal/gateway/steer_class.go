package gateway

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

type SteerClass uint8

const (
	SteerNext SteerClass = iota
	SteerNow
	// SteerLater holds the append until the loop would otherwise idle; it never forces a turn.
	SteerLater
)

// String renders the wire spelling of a class.
func (c SteerClass) String() string {
	switch c {
	case SteerNow:
		return "now"
	case SteerLater:
		return "later"
	default:
		return "next"
	}
}

func ParseSteerClass(s string) (class SteerClass, ok bool) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "next":
		return SteerNext, true
	case "now":
		return SteerNow, true
	case "later":
		return SteerLater, true
	default:
		return SteerNext, false
	}
}

// steerClass returns the request's parsed scheduling class and whether it was recognized.
func (r SteerRequest) steerClass() (SteerClass, bool) { return ParseSteerClass(r.Class) }

func (r SteerRequest) querying() bool { return r.Query == nil || *r.Query }

type steerAppend struct {
	Text        string
	Class       SteerClass
	Query       bool
	Taint       abi.TaintLabel
	Quarantined bool
	Reason      abi.ReasonCode // set iff Quarantined — why the screen held the bytes
}

type steerScreenFunc func(body []byte) (abi.ReasonCode, bool)

const (
	steerQuarantineJournalSchema = "fak.steer.quarantine.v1"
	steerQuarantineJournalCap    = 1024
	steerBusPendingCap           = 4096
)

type steerClassBus struct {
	mu           sync.Mutex
	screen       steerScreenFunc
	pending      []steerAppend
	plannerCalls int
	journal      *steerQuarantineJournal
}

func newSteerClassBus(screen steerScreenFunc) *steerClassBus {
	if screen == nil {
		screen = ctxmmu.ScreenBytes
	}
	return &steerClassBus{screen: screen, journal: &steerQuarantineJournal{}}
}

func (b *steerClassBus) Append(text string, class SteerClass, query bool) steerAppend {
	b.mu.Lock()
	defer b.mu.Unlock()
	ap := steerAppend{Class: class, Query: query, Taint: abi.TaintTainted}
	if reason, held := b.screen([]byte(text)); held {
		ap.Quarantined = true
		ap.Taint = abi.TaintQuarantined
		ap.Reason = reason
		ap.Text = steerQuarantineStub(abi.ReasonName(reason))
		b.journal.record(text, reason)
	} else {
		ap.Text = text
	}
	if query && !ap.Quarantined && (class == SteerNow || class == SteerNext) {
		b.plannerCalls++
	}
	b.pending = append(b.pending, ap)
	if len(b.pending) > steerBusPendingCap {
		b.pending = b.pending[len(b.pending)-steerBusPendingCap:]
	}
	return ap
}

func (b *steerClassBus) PlannerCalls() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.plannerCalls
}

func (b *steerClassBus) TakeInterrupts() []steerAppend {
	b.mu.Lock()
	defer b.mu.Unlock()
	var now, rest []steerAppend
	for _, ap := range b.pending {
		if ap.Class == SteerNow {
			now = append(now, ap)
		} else {
			rest = append(rest, ap)
		}
	}
	b.pending = rest
	return now
}

func (b *steerClassBus) DrainQueryingTurn() []steerAppend {
	b.mu.Lock()
	defer b.mu.Unlock()
	drained := b.pending
	b.pending = nil
	sort.SliceStable(drained, func(i, j int) bool {
		return steerClassRank(drained[i].Class) < steerClassRank(drained[j].Class)
	})
	return drained
}

// steerClassRank orders classes for a folded drain: now leads, later trails.
func steerClassRank(c SteerClass) int {
	switch c {
	case SteerNow:
		return 0
	case SteerLater:
		return 2
	default:
		return 1
	}
}

func steerQuarantineStub(reason string) string {
	return "[steer quarantined: " + reason + "]"
}

type steerQuarantineRecord struct {
	Schema   string `json:"schema"`
	Seq      uint64 `json:"seq"`
	Reason   string `json:"reason"`
	StubText string `json:"stub_text"`
	Bytes    int    `json:"bytes"`
	PrevHash string `json:"prev_hash"`
	Hash     string `json:"hash"`
}

type steerQuarantineJournal struct {
	mu       sync.Mutex
	records  []steerQuarantineRecord
	seq      uint64
	lastHash string
}

func (j *steerQuarantineJournal) record(rawText string, code abi.ReasonCode) steerQuarantineRecord {
	j.mu.Lock()
	defer j.mu.Unlock()
	j.seq++
	reason := abi.ReasonName(code)
	rec := steerQuarantineRecord{
		Schema:   steerQuarantineJournalSchema,
		Seq:      j.seq,
		Reason:   reason,
		StubText: steerQuarantineStub(reason),
		Bytes:    len(rawText),
		PrevHash: j.lastHash,
	}
	sum := sha256.Sum256([]byte(fmt.Sprintf("%s|%d|%s|%d|%s", rec.Schema, rec.Seq, rec.Reason, rec.Bytes, rec.PrevHash)))
	rec.Hash = hex.EncodeToString(sum[:])
	j.lastHash = rec.Hash
	j.records = append(j.records, rec)
	if len(j.records) > steerQuarantineJournalCap {
		j.records = j.records[len(j.records)-steerQuarantineJournalCap:]
	}
	return rec
}

// snapshot returns a copy of the journal rows for witnessing.
func (j *steerQuarantineJournal) snapshot() []steerQuarantineRecord {
	j.mu.Lock()
	defer j.mu.Unlock()
	out := make([]steerQuarantineRecord, len(j.records))
	copy(out, j.records)
	return out
}

// len reports the number of journal rows.
func (j *steerQuarantineJournal) len() int {
	j.mu.Lock()
	defer j.mu.Unlock()
	return len(j.records)
}

func screenSteerText(text string) (reason string, held bool) {
	code, held := ctxmmu.ScreenBytes([]byte(text))
	if !held {
		return "", false
	}
	return abi.ReasonName(code), true
}
