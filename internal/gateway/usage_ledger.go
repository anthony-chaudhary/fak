package gateway

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const UsageLedgerSchema = "fak.gateway.usage-ledger.v1"

// usageLedgerGenesisHash is the prev_hash of the first row of a fresh chain.
const usageLedgerGenesisHash = "0000000000000000000000000000000000000000000000000000000000000000"

// usageLedgerDefaultN bounds the exported tail absent ?n=.
const usageLedgerDefaultN = 50

// Closed status vocabulary for a ledger row's terminal outcome.
const (
	UsageLedgerStatusCompleted = "completed"
	UsageLedgerStatusCancelled = "cancelled"
	UsageLedgerStatusError     = "error"
)

type UsageLedgerRow struct {
	Schema             string `json:"schema"`
	Seq                uint64 `json:"seq"`
	UnixMillis         int64  `json:"unix_millis"`
	RequestID          string `json:"request_id"` // session/trace family
	Principal          string `json:"principal"`  // authenticated keyset principal; "unauthenticated" when none
	Wire               string `json:"wire"`
	Model              string `json:"model,omitempty"`
	Status             string `json:"status"`
	PromptTokens       int64  `json:"prompt_tokens"`
	CompletionTokens   int64  `json:"completion_tokens"`
	CachedPromptTokens int64  `json:"cached_prompt_tokens"`
	TotalTokens        int64  `json:"total_tokens"`
	PrevHash           string `json:"prev_hash"`
	Hash               string `json:"hash"`
}

func (r UsageLedgerRow) usageLedgerPreimage() []byte {
	held := r.Hash
	r.Hash = ""
	b, _ := json.Marshal(r)
	r.Hash = held
	return b
}

func usageLedgerHash(row UsageLedgerRow) string {
	sum := sha256.Sum256(row.usageLedgerPreimage())
	return hex.EncodeToString(sum[:])
}

// UsageLedgerSum aggregates one principal's rows across the WHOLE file.
type UsageLedgerSum struct {
	Requests           int   `json:"requests"`
	PromptTokens       int64 `json:"prompt_tokens"`
	CompletionTokens   int64 `json:"completion_tokens"`
	CachedPromptTokens int64 `json:"cached_prompt_tokens"`
	TotalTokens        int64 `json:"total_tokens"`
}

type UsageLedger struct {
	mu       sync.Mutex
	path     string
	f        *os.File
	seq      uint64
	lastHash string
	dropped  atomic.Uint64
	closed   bool
}

func ReadUsageLedger(path string) ([]UsageLedgerRow, error) {
	f, err := os.Open(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	defer f.Close()
	var rows []UsageLedgerRow
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	lineNo := 0
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		lineNo++
		var row UsageLedgerRow
		if err := json.Unmarshal(line, &row); err != nil {
			return nil, fmt.Errorf("usage ledger %s: line %d: %w", path, lineNo, err)
		}
		rows = append(rows, row)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("usage ledger %s: %w", path, err)
	}
	return rows, nil
}

func VerifyUsageLedger(rows []UsageLedgerRow) error {
	prev := usageLedgerGenesisHash
	for i, row := range rows {
		n := i + 1
		if row.Schema != UsageLedgerSchema {
			return fmt.Errorf("usage ledger: row %d: schema %q, want %q", n, row.Schema, UsageLedgerSchema)
		}
		if row.Seq != uint64(n) {
			return fmt.Errorf("usage ledger: row %d: seq %d, want %d", n, row.Seq, uint64(n))
		}
		if row.PrevHash != prev {
			return fmt.Errorf("usage ledger: row %d: prev_hash mismatch (chain broken)", n)
		}
		if got := usageLedgerHash(row); got != row.Hash {
			return fmt.Errorf("usage ledger: row %d: hash mismatch (content altered)", n)
		}
		prev = row.Hash
	}
	return nil
}

// VerifyUsageLedgerFile reads and verifies the whole chain on disk.
func VerifyUsageLedgerFile(path string) error {
	rows, err := ReadUsageLedger(path)
	if err != nil {
		return err
	}
	return VerifyUsageLedger(rows)
}

func OpenUsageLedger(path string) (*UsageLedger, error) {
	rows, err := ReadUsageLedger(path)
	if err != nil {
		return nil, err
	}
	if err := VerifyUsageLedger(rows); err != nil {
		return nil, fmt.Errorf("usage ledger %s: %w", path, err)
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return nil, fmt.Errorf("usage ledger: open %s: %w", path, err)
	}
	l := &UsageLedger{path: path, f: f, lastHash: usageLedgerGenesisHash}
	if len(rows) > 0 {
		l.seq = rows[len(rows)-1].Seq
		l.lastHash = rows[len(rows)-1].Hash
	}
	return l, nil
}

func (l *UsageLedger) Append(in UsageLedgerRow) error {
	if l == nil {
		return errors.New("usage ledger: nil")
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed || l.f == nil {
		l.dropped.Add(1)
		return errors.New("usage ledger: closed")
	}
	row := in
	row.Schema = UsageLedgerSchema
	row.Seq = l.seq + 1
	if row.UnixMillis <= 0 {
		row.UnixMillis = time.Now().UnixMilli()
	}
	row.PrevHash = l.lastHash
	row.Hash = usageLedgerHash(row)
	b, err := json.Marshal(row)
	if err != nil {
		l.dropped.Add(1)
		return err
	}
	b = append(b, '\n')
	if _, err := l.f.Write(b); err != nil {
		l.dropped.Add(1)
		return err
	}
	l.seq = row.Seq
	l.lastHash = row.Hash
	return l.f.Sync()
}

// Close flushes and releases the file. Idempotent.
func (l *UsageLedger) Close() error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return nil
	}
	l.closed = true
	if l.f == nil {
		return nil
	}
	err := l.f.Close()
	l.f = nil
	return err
}

// Dropped counts rows lost to write failures since Open.
func (l *UsageLedger) Dropped() uint64 {
	if l == nil {
		return 0
	}
	return l.dropped.Load()
}

// Path returns the ledger file path.
func (l *UsageLedger) Path() string {
	if l == nil {
		return ""
	}
	return l.path
}

func resolveUsageLedgerPrincipal(authenticated, traceOwner string) string {
	if p := strings.TrimSpace(authenticated); p != "" {
		return p
	}
	if o := strings.TrimSpace(traceOwner); o != "" {
		return o
	}
	return "unauthenticated"
}

func usageLedgerStatus(finishReason string) string {
	switch strings.ToLower(strings.TrimSpace(finishReason)) {
	case "cancelled", "canceled", "abort", "aborted", "client_disconnected":
		return UsageLedgerStatusCancelled
	case "error", "upstream_error", "server_error":
		return UsageLedgerStatusError
	default:
		return UsageLedgerStatusCompleted
	}
}

func (s *Server) appendUsageLedgerRow(traceID, wire, model string, usage agent.Usage, unixMillis int64, finishReason, principal string) {
	if s == nil {
		return
	}
	l := s.UsageLedger()
	if l == nil {
		return
	}
	owner, _ := s.traceOwnerOf(traceID)
	row := UsageLedgerRow{
		UnixMillis:         unixMillis,
		RequestID:          strings.TrimSpace(traceID),
		Principal:          resolveUsageLedgerPrincipal(principal, owner),
		Wire:               wire,
		Model:              model,
		Status:             usageLedgerStatus(finishReason),
		PromptTokens:       int64(clampNonNeg(usage.PromptTokens)),
		CompletionTokens:   int64(clampNonNeg(usage.CompletionTokens)),
		CachedPromptTokens: int64(clampNonNeg(usage.CachedPromptTokens())),
		TotalTokens:        int64(clampNonNeg(usage.TotalTokens)),
	}
	if err := l.Append(row); err != nil && s.logf != nil {
		s.logf("gateway: usage ledger append failed (dropped=%d): %v", l.Dropped(), err)
	}
}

func (s *Server) SetUsageLedger(l *UsageLedger) {
	if s == nil {
		return
	}
	s.usageLedger.Store(l)
}

// UsageLedger returns the enabled ledger, or nil when off.
func (s *Server) UsageLedger() *UsageLedger {
	if s == nil {
		return nil
	}
	return s.usageLedger.Load()
}

type usageLedgerReport struct {
	Schema          string                    `json:"schema"`
	Enabled         bool                      `json:"enabled"`
	ChainOK         bool                      `json:"chain_ok"`
	Rows            []UsageLedgerRow          `json:"rows"`
	SumsByPrincipal map[string]UsageLedgerSum `json:"sums_by_principal"`
	Dropped         uint64                    `json:"dropped"`
}

func (s *Server) usageLedgerReport(n int) usageLedgerReport {
	rep := usageLedgerReport{Schema: UsageLedgerSchema, SumsByPrincipal: map[string]UsageLedgerSum{}}
	if s == nil {
		return rep
	}
	l := s.UsageLedger()
	if l == nil {
		return rep
	}
	rep.Enabled = true
	rep.Dropped = l.Dropped()
	rows, err := ReadUsageLedger(l.Path())
	if err != nil {
		return rep
	}
	rep.ChainOK = VerifyUsageLedger(rows) == nil
	for _, row := range rows {
		sum := rep.SumsByPrincipal[row.Principal]
		sum.Requests++
		sum.PromptTokens += row.PromptTokens
		sum.CompletionTokens += row.CompletionTokens
		sum.CachedPromptTokens += row.CachedPromptTokens
		sum.TotalTokens += row.TotalTokens
		rep.SumsByPrincipal[row.Principal] = sum
	}
	if n > 0 && len(rows) > n {
		rows = rows[len(rows)-n:]
	}
	rep.Rows = rows
	return rep
}

func (s *Server) handleFakUsageLedger(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	n := usageLedgerDefaultN
	if parsed, err := strconv.Atoi(strings.TrimSpace(r.URL.Query().Get("n"))); err == nil && parsed > 0 {
		n = parsed
	}
	writeJSON(w, http.StatusOK, s.usageLedgerReport(n))
}
