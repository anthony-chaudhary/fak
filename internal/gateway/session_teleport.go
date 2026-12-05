package gateway

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/sessionledger"
)

const TeleportSchema = "fak.session.teleport.v1"

const maxTeleportEntries = sessionledger.MaxNodes

type TeleportArm struct {
	Budget         SessionBudget `json:"budget"`
	TaintHighWater string        `json:"taint_high_water,omitempty"`
	Generation     int           `json:"generation,omitempty"`
}

type TeleportBundle struct {
	Schema  string                `json:"schema"`
	TraceID string                `json:"trace_id"`
	Head    sessionledger.Hash    `json:"head"`
	Entries []sessionledger.Entry `json:"entries"`
	Arm     TeleportArm           `json:"arm"`
	Closure string                `json:"closure"`
}

type TeleportFork struct {
	TraceID      string             `json:"trace_id"`
	ForkTraceID  string             `json:"fork_trace_id"`
	SharedPrefix sessionledger.Hash `json:"shared_prefix"`
}

var errTeleportResident = errors.New("trace already holds history on this host")

var teleportLedger = func() (*sessionledger.Ledger, error) { return sessionledger.OpenDefault() }

func closureDigest(trace string, head sessionledger.Hash, arm TeleportArm) (string, error) {
	armJSON, err := json.Marshal(arm)
	if err != nil {
		return "", err
	}
	h := sha256.New()
	for _, part := range [][]byte{[]byte(TeleportSchema), []byte(trace), []byte(head), armJSON} {
		fmt.Fprintf(h, "%d:", len(part))
		h.Write(part)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func ExportTeleport(l *sessionledger.Ledger, trace string, arm TeleportArm) (TeleportBundle, error) {
	trace = strings.TrimSpace(trace)
	if l == nil || trace == "" {
		return TeleportBundle{}, errors.New("teleport export: a ledger and a trace are required")
	}
	entries, err := l.Chain(trace)
	if err != nil {
		return TeleportBundle{}, fmt.Errorf("teleport export: %w", err)
	}
	if len(entries) == 0 {
		return TeleportBundle{}, fmt.Errorf("teleport export: trace %q has no entries", trace)
	}
	if err := sessionledger.Verify(entries); err != nil {
		return TeleportBundle{}, fmt.Errorf("teleport export: trace %q is not exportable: %w "+
			"(its oldest entries have aged out of the ledger, so the closure cannot be rooted)", trace, err)
	}
	if err := checkCanonicalContent(entries); err != nil {
		return TeleportBundle{}, fmt.Errorf("teleport export: %w", err)
	}
	head := entries[len(entries)-1].Hash
	if live := l.Head(trace); live != head {
		return TeleportBundle{}, fmt.Errorf("teleport export: trace %q moved under the walk (head %s, chain ends %s)", trace, live, head)
	}
	b := TeleportBundle{Schema: TeleportSchema, TraceID: trace, Head: head, Entries: entries, Arm: arm}
	if b.Closure, err = closureDigest(trace, head, arm); err != nil {
		return TeleportBundle{}, fmt.Errorf("teleport export: seal closure: %w", err)
	}
	return b, nil
}

func checkCanonicalContent(entries []sessionledger.Entry) error {
	var buf bytes.Buffer
	for i, e := range entries {
		if len(e.Content) == 0 {
			continue
		}
		buf.Reset()
		if err := json.Compact(&buf, e.Content); err != nil {
			return fmt.Errorf("entry %d content is not JSON: %w", i, err)
		}
		if !bytes.Equal(buf.Bytes(), e.Content) {
			return fmt.Errorf("entry %d content is not in canonical compact form, so its hash "+
				"would not survive a JSON hop; re-append it through an encoder before exporting", i)
		}
	}
	return nil
}

func (b TeleportBundle) Verify() error {
	if b.Schema != TeleportSchema {
		return fmt.Errorf("teleport: unknown schema %q (want %q)", b.Schema, TeleportSchema)
	}
	if strings.TrimSpace(b.TraceID) == "" {
		return errors.New("teleport: bundle names no trace")
	}
	if len(b.Entries) == 0 {
		return errors.New("teleport: bundle carries no entries")
	}
	if len(b.Entries) > maxTeleportEntries {
		return fmt.Errorf("teleport: bundle carries %d entries, over the %d ceiling", len(b.Entries), maxTeleportEntries)
	}
	want, err := closureDigest(b.TraceID, b.Head, b.Arm)
	if err != nil {
		return fmt.Errorf("teleport: seal closure: %w", err)
	}
	if b.Closure != want {
		return errors.New("teleport: closure seal does not cover this document (head, trace or re-arm state was altered)")
	}
	if err := sessionledger.Verify(b.Entries); err != nil {
		return fmt.Errorf("teleport: chain verification failed: %w", err)
	}
	if got := b.Entries[len(b.Entries)-1].Hash; got != b.Head {
		return fmt.Errorf("teleport: chain ends at %s but the bundle declares head %s", got, b.Head)
	}
	return nil
}

func ImportTeleport(l *sessionledger.Ledger, b TeleportBundle) (TeleportBundle, error) {
	if l == nil {
		return TeleportBundle{}, errors.New("teleport import: a ledger is required")
	}
	if err := b.Verify(); err != nil {
		return TeleportBundle{}, err
	}
	trace := strings.TrimSpace(b.TraceID)
	if l.Head(trace) != "" {
		return TeleportBundle{}, fmt.Errorf("teleport import: %w: trace %q is at %s", errTeleportResident, trace, l.Head(trace))
	}
	for i, e := range b.Entries {
		got, err := l.Append(trace, e.Kind, e.Content)
		if err != nil {
			return TeleportBundle{}, fmt.Errorf("teleport import: replay entry %d: %w", i, err)
		}
		if got.Hash != e.Hash {
			return TeleportBundle{}, fmt.Errorf("teleport import: entry %d re-derived as %s, not the %s the bundle claims", i, got.Hash, e.Hash)
		}
	}
	if head := l.Head(trace); head != b.Head {
		return TeleportBundle{}, fmt.Errorf("teleport import: replay ended at %s, not the declared head %s", head, b.Head)
	}
	return ExportTeleport(l, trace, b.Arm)
}

func ForkTeleport(l *sessionledger.Ledger, source, target string) (TeleportFork, error) {
	source = strings.TrimSpace(source)
	if l == nil || source == "" {
		return TeleportFork{}, errors.New("teleport fork: a ledger and a source trace are required")
	}
	head := l.Head(source)
	if head == "" {
		return TeleportFork{}, fmt.Errorf("teleport fork: source trace %q not found", source)
	}
	target = strings.TrimSpace(target)
	if target == "" {
		target = mintForkTrace(l, source, head)
	}
	if target == source {
		return TeleportFork{}, fmt.Errorf("teleport fork: a trace cannot fork onto itself (%q)", source)
	}
	if l.Head(target) != "" {
		return TeleportFork{}, fmt.Errorf("teleport fork: target trace %q already holds history at %s", target, l.Head(target))
	}
	shared, err := l.Fork(source, target)
	if err != nil {
		return TeleportFork{}, fmt.Errorf("teleport fork: %w", err)
	}
	return TeleportFork{TraceID: source, ForkTraceID: target, SharedPrefix: shared}, nil
}

func mintForkTrace(l *sessionledger.Ledger, source string, head sessionledger.Hash) string {
	short := string(head)
	if len(short) > 12 {
		short = short[:12]
	}
	base := source + "-fork-" + short
	if l.Head(base) == "" {
		return base
	}
	for i := 2; i < 1000; i++ {
		if c := fmt.Sprintf("%s.%d", base, i); l.Head(c) == "" {
			return c
		}
	}
	return base
}

type teleportWindowDoc struct {
	Schema  string                `json:"schema"`
	TraceID string                `json:"trace_id"`
	Head    sessionledger.Hash    `json:"head"`
	Entries []sessionledger.Entry `json:"entries"`
	Arm     TeleportArm           `json:"arm"`
}

func TeleportWindow(l *sessionledger.Ledger, trace string, arm TeleportArm) ([]byte, error) {
	trace = strings.TrimSpace(trace)
	if l == nil || trace == "" {
		return nil, errors.New("teleport window: a ledger and a trace are required")
	}
	entries, err := l.Chain(trace)
	if err != nil {
		return nil, fmt.Errorf("teleport window: %w", err)
	}
	if err := sessionledger.Verify(entries); err != nil {
		return nil, fmt.Errorf("teleport window: trace %q does not verify: %w", trace, err)
	}
	return json.Marshal(teleportWindowDoc{
		Schema:  TeleportSchema,
		TraceID: trace,
		Head:    l.Head(trace),
		Entries: entries,
		Arm:     arm,
	})
}

func (s *Server) handleTeleportVerb(w http.ResponseWriter, r *http.Request, traceID, verb string) bool {
	switch verb {
	case "fork", "export", "import":
	default:
		return false
	}
	l, err := teleportLedger()
	if err != nil {
		writeErrCode(w, http.StatusServiceUnavailable, "teleport_no_ledger",
			"TELEPORT_NO_LEDGER: the durable session ledger could not be opened: "+err.Error())
		return true
	}

	switch verb {
	case "export":
		var req TeleportArm
		if r.ContentLength != 0 && !decodeRequestBody(w, r, &req) {
			return true
		}
		b, err := ExportTeleport(l, traceID, req)
		if err != nil {
			writeTeleportNotFound(w, "exportable", err)
			return true
		}
		s.logf("gateway: session %s export -> head %s (%d entries)", traceID, b.Head, len(b.Entries))
		writeJSON(w, http.StatusOK, b)

	case "import":
		var b TeleportBundle
		if !decodeRequestBody(w, r, &b) {
			return true
		}
		if strings.TrimSpace(b.TraceID) != "" && strings.TrimSpace(b.TraceID) != traceID {
			writeErrCode(w, http.StatusBadRequest, "teleport_trace_mismatch",
				fmt.Sprintf("TELEPORT_TRACE_MISMATCH: the bundle carries trace %q but the path names %q", b.TraceID, traceID))
			return true
		}
		b.TraceID = traceID
		got, err := ImportTeleport(l, b)
		if err != nil {
			status, code := http.StatusUnprocessableEntity, "teleport_unverified"
			if errors.Is(err, errTeleportResident) {
				status, code = http.StatusConflict, "teleport_trace_resident"
			}
			writeErrCode(w, status, code, strings.ToUpper(code)+": "+err.Error())
			return true
		}
		s.logf("gateway: session %s import <- head %s (%d entries re-derived)", traceID, got.Head, len(got.Entries))
		writeJSON(w, http.StatusOK, got)

	case "fork":
		var req TeleportFork
		if r.ContentLength != 0 && !decodeRequestBody(w, r, &req) {
			return true
		}
		f, err := ForkTeleport(l, traceID, req.ForkTraceID)
		if err != nil {
			writeTeleportNotFound(w, "forkable", err)
			return true
		}
		s.logf("gateway: session %s fork -> %s at shared prefix %s", traceID, f.ForkTraceID, f.SharedPrefix)
		writeJSON(w, http.StatusOK, f)
	}
	return true
}

func writeTeleportNotFound(w http.ResponseWriter, operation string, err error) {
	code := "teleport_not_" + operation
	writeErrCode(w, http.StatusNotFound, code, strings.ToUpper(code)+": "+err.Error())
}
