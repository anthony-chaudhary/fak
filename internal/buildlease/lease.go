package buildlease

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/anthony-chaudhary/fak/internal/flock"
	"github.com/anthony-chaudhary/fak/pkg/procalive"
)

const (
	// DefaultSlots is one compile slot (slot 0) plus two verification slots.
	DefaultSlots    = 3
	DefaultMaxSlots = 6
	adaptiveStep    = 4
	DefaultWait     = 30 * time.Minute

	EnvSlots  = "FAK_BUILD_LEASE_SLOTS"
	EnvWait   = "FAK_BUILD_LEASE_WAIT"
	EnvDir    = "FAK_BUILD_LEASE_DIR"
	EnvBypass = "FAK_BUILD_LEASE"
	EnvHeld   = "FAK_BUILD_LEASE_HELD"

	pollMin     = 50 * time.Millisecond
	pollMax     = time.Second
	ticketGrace = 2 * time.Second
	maxToolSlot = 4
)

// Workload classifies a build-lease acquisition so verification commands do not
// consume the reserved interactive compile slot unless borrowing is permitted.
type Workload string

const (
	WorkloadBuild        Workload = "build"
	WorkloadVerification Workload = "verification"
)

const (
	outcomeQueued    = "queued"
	outcomeAcquired  = "acquired"
	outcomeReleased  = "released"
	outcomeTimeout   = "timeout"
	outcomeCanceled  = "canceled"
	outcomeBypass    = "bypass"
	outcomeAbandoned = "abandoned"
)

var (
	// ErrLeaseTimeout is the sentinel behind every bounded-wait refusal.
	ErrLeaseTimeout    = errors.New("build lease: timed out waiting for a host build slot")
	ErrInvalidWorkload = errors.New("build lease: invalid workload")
	ErrLeaseScope      = errors.New("build lease: inherited holder cannot admit this workload")
)

// Holder describes one currently locked slot file.
type Holder struct {
	PID      int
	Slot     int
	Label    string
	Acquired time.Time
	Workload Workload
}

// RefusalError is the typed refusal Acquire returns when Wait elapses.
type RefusalError struct {
	Waited     time.Duration
	Slots      int
	QueueAhead int
	Holders    []Holder
}

func (e *RefusalError) Error() string {
	var hs []string
	for _, h := range e.Holders {
		lbl := h.Label
		if lbl == "" {
			lbl = "?"
		}
		hs = append(hs, fmt.Sprintf("%s pid %d", lbl, h.PID))
	}
	return fmt.Sprintf("%v after %s (%d/%d slots held: %s; %d waiting ahead)",
		ErrLeaseTimeout, e.Waited.Round(time.Second), len(e.Holders), e.Slots, strings.Join(hs, ", "), e.QueueAhead)
}

func (e *RefusalError) Unwrap() error { return ErrLeaseTimeout }

// Options configures one acquisition. The zero value uses the host defaults.
type Options struct {
	Dir      string
	Slots    int
	Wait     time.Duration
	Label    string
	Workload Workload
	// Borrow lets a verification take the idle interactive slot 0 while no
	// build ticket waits; set only for short land/symptom verifies.
	Borrow bool
	// Isolated marks a pool that is not the host build pool: neither a
	// build-lease ancestor nor the bypass env admits into it.
	Isolated bool
	// PollMax caps the queue poll backoff; 0 keeps the default.
	PollMax time.Duration
}

func (o Options) normalized() Options {
	if o.Dir == "" {
		o.Dir = DefaultDir()
	}
	if o.Slots <= 0 {
		o.Slots = envInt(EnvSlots, DefaultSlots)
	}
	if o.Wait <= 0 {
		o.Wait = waitBound()
	}
	if o.Label == "" {
		o.Label = filepath.Base(os.Args[0])
	}
	if o.Workload == "" {
		o.Workload = WorkloadBuild
	}
	return o
}

// DefaultDir resolves the shared host build-lease directory.
func DefaultDir() string {
	if d := strings.TrimSpace(os.Getenv(EnvDir)); d != "" {
		return d
	}
	if la := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); la != "" {
		return filepath.Join(la, "Fleet", "build.lock")
	}
	return filepath.Join(os.TempDir(), "fak-build-semaphore")
}

func waitBound() time.Duration {
	if d, err := time.ParseDuration(strings.TrimSpace(os.Getenv(EnvWait))); err == nil && d > 0 {
		return d
	}
	return DefaultWait
}

// Lease is one admitted host build/verification slot. Release is idempotent.
type Lease struct {
	Slot         int    // -1 for reentrant or bypass
	Mode         string // acquired | reentrant | bypass
	holder       int
	dir          string
	label        string
	workload     Workload
	compileSlots int
	row          ledgerRow
	acquired     time.Time
	file         *os.File
	once         sync.Once
}

// Env returns the environment variables a holder passes to its children.
func (l *Lease) Env() []string {
	if l == nil || l.Mode == outcomeBypass {
		return nil
	}
	slots := max(DefaultMaxSlots, l.compileSlots, envInt(EnvSlots, DefaultSlots))
	return []string{
		EnvHeld + "=" + strconv.Itoa(l.holder),
		"GOFLAGS=" + compileGoFlags(os.Getenv("GOFLAGS"), slots),
	}
}

// ApplyEnv merges the lease's holder identity and compile parallelism bound into
// an existing child environment, preserving any existing GOFLAGS (such as
// -trimpath) while adding -p=N if not already set.
func (l *Lease) ApplyEnv(base []string) []string {
	if l == nil || l.Mode == outcomeBypass {
		return base
	}
	slots := max(DefaultMaxSlots, l.compileSlots, envInt(EnvSlots, DefaultSlots))
	out := make([]string, 0, len(base)+2)
	existingGoFlags := ""
	hasGoFlags := false
	for _, kv := range base {
		name, val, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		if strings.EqualFold(name, EnvHeld) {
			continue
		}
		if strings.EqualFold(name, "GOFLAGS") {
			existingGoFlags = val
			hasGoFlags = true
			continue
		}
		out = append(out, kv)
	}
	out = append(out, EnvHeld+"="+strconv.Itoa(l.holder))
	mergedFlags := compileGoFlags(existingGoFlags, slots)
	if hasGoFlags || mergedFlags != "" {
		out = append(out, "GOFLAGS="+mergedFlags)
	}
	return out
}

// Release frees the underlying slot lock and records a released ledger row.
func (l *Lease) Release() {
	if l == nil {
		return
	}
	l.once.Do(func() {
		if l.file == nil {
			return
		}
		_ = l.file.Truncate(0)
		_ = flock.Unlock(l.file)
		_ = l.file.Close()
		row := l.row
		row.At = time.Now().UTC()
		row.Outcome = outcomeReleased
		row.HeldMS = time.Since(l.acquired).Milliseconds()
		appendLedger(l.dir, row)
	})
}

// IsGoBuild reports whether name+args is a go invocation that compiles:
// build, test, run, vet, or install.
func IsGoBuild(name string, args []string) bool {
	switch goVerb(name, args) {
	case "build", "test", "run", "vet", "install":
		return true
	}
	return false
}

// CommandLabel builds a short label for ledger observability from argv.
func CommandLabel(argv []string) string {
	if len(argv) == 0 {
		return "go"
	}
	base := strings.TrimSuffix(strings.ToLower(filepath.Base(argv[0])), ".exe")
	if v := goVerb(argv[0], argv[1:]); v != "" {
		return base + " " + v
	}
	return base
}

func goVerb(name string, args []string) string {
	base := strings.TrimSuffix(strings.ToLower(filepath.Base(name)), ".exe")
	if base != "go" {
		return ""
	}
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "-C" {
			i++
			continue
		}
		if strings.HasPrefix(a, "-") {
			continue
		}
		return a
	}
	return ""
}

// Acquire blocks until a host build/verification slot is free, ctx ends, or
// opts.Wait elapses.
func Acquire(ctx context.Context, raw Options) (*Lease, error) {
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("build lease: %w", err)
	}
	pinnedPool := raw.Slots > 0 || strings.TrimSpace(os.Getenv(EnvSlots)) != ""
	opts := raw.normalized()
	if opts.Workload != WorkloadBuild && opts.Workload != WorkloadVerification {
		return nil, fmt.Errorf("%w: %q", ErrInvalidWorkload, opts.Workload)
	}
	if !opts.Isolated {
		pid, err := heldByAncestor(opts)
		if err != nil {
			return nil, err
		}
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("build lease: %w", err)
		}
		if pid > 0 {
			return &Lease{Slot: -1, Mode: "reentrant", holder: pid, compileSlots: opts.Slots}, nil
		}
		if strings.EqualFold(strings.TrimSpace(os.Getenv(EnvBypass)), "off") {
			appendLedger(opts.Dir, ledgerRow{
				At:       time.Now().UTC(),
				Label:    opts.Label,
				Tool:     toolKey(opts.Label),
				Proc:     procName(),
				PID:      os.Getpid(),
				Outcome:  outcomeBypass,
				Workload: opts.Workload,
			})
			return &Lease{Slot: -1, Mode: outcomeBypass}, nil
		}
	}
	if err := os.MkdirAll(filepath.Join(opts.Dir, "queue"), 0o755); err != nil {
		return nil, fmt.Errorf("build lease: queue dir: %w", err)
	}
	if !pinnedPool {
		opts.Slots = adaptiveSlots(len(liveTickets(opts.Dir)), opts.Slots, DefaultMaxSlots)
	}
	start := time.Now()
	ticket, err := enqueueTicket(opts.Dir, start, holderRecord{
		Label:    opts.Label,
		Workload: opts.Workload,
		Slots:    opts.Slots,
	})
	if err != nil {
		return nil, err
	}
	defer ticket.drop()

	row := ledgerRow{
		Label:    opts.Label,
		Tool:     toolKey(opts.Label),
		Proc:     procName(),
		PID:      os.Getpid(),
		Ticket:   ticket.name,
		Slots:    opts.Slots,
		Workload: opts.Workload,
	}
	finish := func(outcome string) {
		r := row
		r.At = time.Now().UTC()
		r.Outcome = outcome
		r.WaitMS = time.Since(start).Milliseconds()
		appendLedger(opts.Dir, r)
	}
	deadline := start.Add(opts.Wait)
	poll := pollMin
	ahead := 0
	for {
		if err := ctx.Err(); err != nil {
			finish(outcomeCanceled)
			return nil, fmt.Errorf("build lease: %w", err)
		}
		older := ticket.older()
		ahead = len(older)
		if l := tryAnySlot(opts, start, older); l != nil {
			if err := ctx.Err(); err != nil {
				_ = l.file.Truncate(0)
				_ = flock.Unlock(l.file)
				_ = l.file.Close()
				finish(outcomeCanceled)
				return nil, fmt.Errorf("build lease: %w", err)
			}
			row.WaitMS = l.acquired.Sub(start).Milliseconds()
			row.Slot = fmt.Sprintf("slot-%d", l.Slot)
			row.SlotMode = slotModeFor(opts.Workload, l.Slot, opts.Slots)
			row.HeldAtAcquire = len(heldSlots(opts.Dir, opts.Slots))
			l.row = row
			l.compileSlots = opts.Slots
			r := row
			r.At = l.acquired.UTC()
			r.Outcome = outcomeAcquired
			appendLedger(opts.Dir, r)
			return l, nil
		}
		if time.Now().After(deadline) {
			finish(outcomeTimeout)
			holders := heldSlots(opts.Dir, opts.Slots)
			return nil, &RefusalError{
				Waited:     time.Since(start),
				Slots:      opts.Slots,
				QueueAhead: ahead,
				Holders:    holders,
			}
		}
		if !row.Queued {
			row.Queued = true
			row.Ahead = ahead
			row.Held = len(heldSlots(opts.Dir, opts.Slots))
			q := row
			q.At = time.Now().UTC()
			q.Outcome = outcomeQueued
			appendLedger(opts.Dir, q)
		}
		select {
		case <-ctx.Done():
			finish(outcomeCanceled)
			return nil, fmt.Errorf("build lease: %w", ctx.Err())
		case <-time.After(poll):
		}
		pollCap := pollMax
		if opts.PollMax > 0 {
			pollCap = opts.PollMax
		}
		if poll = poll * 2; poll > pollCap {
			poll = pollCap
		}
	}
}

func heldByAncestor(opts Options) (int, error) {
	pid, err := strconv.Atoi(strings.TrimSpace(os.Getenv(EnvHeld)))
	if err != nil || pid <= 0 || !procalive.Alive(pid) {
		return 0, nil
	}
	probeSlots := ancestorProbeSlots(opts.Dir, opts.Slots)
	for _, h := range append(heldSlots(opts.Dir, probeSlots), heldToolSlots(opts.Dir)...) {
		if h.PID == pid && (workloadEligible(opts.Workload, h.Slot, opts.Slots) || h.Workload == opts.Workload) {
			return pid, nil
		}
	}
	return 0, fmt.Errorf("%w: pid %d, workload %s", ErrLeaseScope, pid, opts.Workload)
}

func ancestorProbeSlots(dir string, slots int) int {
	n := max(slots, DefaultSlots)
	matches, _ := filepath.Glob(filepath.Join(dir, "slot-*.lock"))
	for _, m := range matches {
		var i int
		if _, err := fmt.Sscanf(filepath.Base(m), "slot-%d.lock", &i); err == nil && i+1 > n {
			n = i + 1
		}
	}
	return n
}

func adaptiveSlots(queueDepth, base, maxCap int) int {
	if base <= 0 {
		base = DefaultSlots
	}
	if maxCap < base {
		maxCap = base
	}
	n := base
	for queueDepth >= adaptiveStep && n < maxCap {
		n++
		queueDepth -= adaptiveStep
	}
	return n
}

func lockFileForSlot(dir string, i int) string {
	return filepath.Join(dir, fmt.Sprintf("slot-%d.lock", i))
}

func lockFileForToolSlot(dir string, i int) string {
	return filepath.Join(dir, fmt.Sprintf("tool-slot-%d.lock", i))
}

func workloadEligible(workload Workload, slot, slots int) bool {
	return workload != WorkloadVerification || slots == 1 || slot > 0
}

func olderWaiterEligible(workload Workload, slot, slots int) bool {
	return workload == WorkloadBuild || slots == 1 || slot > 0
}

func borrowable(opts Options) bool {
	if !opts.Borrow || opts.Workload != WorkloadVerification {
		return false
	}
	for _, w := range liveTickets(opts.Dir) {
		if w.rec.Workload != WorkloadVerification {
			return false
		}
	}
	return true
}

func tryAnySlot(opts Options, start time.Time, older []ticketView) *Lease {
	for n := 0; n < opts.Slots; n++ {
		i := n
		if opts.Borrow {
			i = (n + 1) % opts.Slots
		}
		if !workloadEligible(opts.Workload, i, opts.Slots) && (i != 0 || !borrowable(opts)) {
			continue
		}
		blocked := false
		for _, waiter := range older {
			if waiter.rec.Slots > 0 && i >= waiter.rec.Slots {
				continue
			}
			if olderWaiterEligible(waiter.rec.Workload, i, opts.Slots) {
				blocked = true
				break
			}
		}
		if blocked {
			continue
		}
		f, err := os.OpenFile(lockFileForSlot(opts.Dir, i), os.O_CREATE|os.O_RDWR, 0o666)
		if err != nil {
			continue
		}
		if err := flock.TryLock(f); err != nil {
			_ = f.Close()
			continue
		}
		now := time.Now()
		rec, _ := json.Marshal(holderRecord{
			PID:      os.Getpid(),
			Slot:     i,
			Label:    opts.Label,
			Acquired: now.UTC(),
			Workload: opts.Workload,
		})
		_ = f.Truncate(0)
		_, _ = f.WriteAt(append(rec, '\n'), 0)
		return &Lease{
			Slot:     i,
			Mode:     "acquired",
			holder:   os.Getpid(),
			dir:      opts.Dir,
			label:    opts.Label,
			workload: opts.Workload,
			acquired: now,
			file:     f,
		}
	}
	return nil
}

func slotModeFor(wl Workload, slot, slots int) string {
	if wl == WorkloadVerification && slots > 1 && slot == 0 {
		return "borrowed"
	}
	if wl == WorkloadVerification {
		return "verification"
	}
	return "build"
}

func heldSlots(dir string, slots int) []Holder {
	return probeSlotSet(slots, func(i int) string { return lockFileForSlot(dir, i) })
}

func heldToolSlots(dir string) []Holder {
	return probeSlotSet(maxToolSlot, func(i int) string { return lockFileForToolSlot(dir, i) })
}

func probeSlotSet(count int, pathFor func(int) string) []Holder {
	var out []Holder
	for i := 0; i < count; i++ {
		p := pathFor(i)
		f, err := os.OpenFile(p, os.O_RDWR, 0)
		if err != nil {
			continue
		}
		if err := flock.TryLock(f); err == nil {
			_ = flock.Unlock(f)
			_ = f.Close()
			continue
		}
		b, _ := io.ReadAll(io.LimitReader(f, 4096))
		_ = f.Close()
		rec, ok := parseHolder(b)
		if !ok {
			rec.Slot = i
		}
		out = append(out, Holder{
			PID:      rec.PID,
			Slot:     i,
			Label:    rec.Label,
			Acquired: rec.Acquired,
			Workload: rec.Workload,
		})
	}
	return out
}

type holderRecord struct {
	PID      int       `json:"pid"`
	Slot     int       `json:"slot"`
	Label    string    `json:"label,omitempty"`
	Acquired time.Time `json:"acquired"`
	Workload Workload  `json:"workload,omitempty"`
	Slots    int       `json:"slots,omitempty"`
	Tool     bool      `json:"tool,omitempty"`
}

func parseHolder(b []byte) (holderRecord, bool) {
	var r holderRecord
	line := strings.TrimSpace(string(b))
	if line == "" {
		return r, false
	}
	if json.Unmarshal([]byte(line), &r) == nil && r.PID > 0 {
		return r, true
	}
	for _, f := range strings.Fields(line) {
		k, v, _ := strings.Cut(f, "=")
		switch k {
		case "pid":
			r.PID, _ = strconv.Atoi(v)
		case "slot":
			r.Slot, _ = strconv.Atoi(v)
		case "acquired":
			r.Acquired, _ = time.Parse(time.RFC3339Nano, v)
		}
	}
	if r.PID > 0 && r.Label == "" {
		r.Label = "fak buildsem"
	}
	return r, r.PID > 0
}

type queueTicket struct {
	dir  string
	name string
	file *os.File
}

const enqueueNameAttempts = 1024

func enqueueTicket(dir string, at time.Time, base holderRecord) (*queueTicket, error) {
	var (
		name, path string
		f          *os.File
		err        error
	)
	for bump := int64(0); bump < enqueueNameAttempts; bump++ {
		name = fmt.Sprintf("%020d-%d.ticket", at.UnixNano()+bump, os.Getpid())
		path = filepath.Join(dir, "queue", name)
		f, err = os.OpenFile(path, os.O_CREATE|os.O_RDWR|os.O_EXCL, 0o666)
		if !errors.Is(err, fs.ErrExist) {
			break
		}
	}
	if err != nil {
		return nil, fmt.Errorf("build lease: enqueue: %w", err)
	}
	locked := false
	for i := 0; i < 50 && !locked; i++ {
		lerr := flock.TryLock(f)
		if lerr == nil {
			locked = true
			break
		}
		if !errors.Is(lerr, flock.ErrLockBusy) {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !locked {
		_ = f.Close()
		_ = os.Remove(path)
		return nil, fmt.Errorf("build lease: could not lock own queue ticket %s", name)
	}
	base.PID = os.Getpid()
	base.Acquired = at.UTC()
	rec, _ := json.Marshal(base)
	_, _ = f.WriteAt(append(rec, '\n'), 0)
	return &queueTicket{dir: dir, name: name, file: f}, nil
}

func (t *queueTicket) drop() {
	_ = t.file.Truncate(0)
	_ = flock.Unlock(t.file)
	_ = t.file.Close()
	_ = os.Remove(filepath.Join(t.dir, "queue", t.name))
}

func (t *queueTicket) older() []ticketView {
	var older []ticketView
	for _, w := range liveTickets(t.dir) {
		if w.name < t.name {
			older = append(older, w)
		}
	}
	return older
}

type ticketView struct {
	name string
	rec  holderRecord
}

func liveTickets(dir string) []ticketView {
	qdir := filepath.Join(dir, "queue")
	ents, err := os.ReadDir(qdir)
	if err != nil {
		return nil
	}
	var out []ticketView
	for _, e := range ents {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".ticket") {
			continue
		}
		if view, live := readLiveTicket(dir, e.Name()); live {
			out = append(out, view)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].name < out[j].name })
	return out
}

func readLiveTicket(dir, name string) (ticketView, bool) {
	p := filepath.Join(dir, "queue", name)
	f, err := os.OpenFile(p, os.O_RDWR, 0)
	if err != nil {
		return ticketView{}, false
	}
	info, infoErr := f.Stat()
	young := infoErr == nil && time.Since(info.ModTime()) < ticketGrace
	if !young {
		if err := flock.TryLock(f); err == nil {
			b, _ := io.ReadAll(io.LimitReader(f, 4096))
			_ = flock.Unlock(f)
			_ = f.Close()
			if os.Remove(p) == nil && len(strings.TrimSpace(string(b))) > 0 {
				recordAbandoned(dir, name, b)
			}
			return ticketView{}, false
		}
	}
	b, _ := io.ReadAll(io.LimitReader(f, 4096))
	_ = f.Close()
	rec, _ := parseHolder(b)
	return ticketView{name: name, rec: rec}, true
}

func recordAbandoned(dir, name string, raw []byte) {
	rec, _ := parseHolder(raw)
	row := ledgerRow{
		At:       time.Now().UTC(),
		Label:    rec.Label,
		Tool:     toolKey(rec.Label),
		PID:      rec.PID,
		Ticket:   name,
		Outcome:  outcomeAbandoned,
		Workload: rec.Workload,
		Slots:    rec.Slots,
	}
	if !rec.Acquired.IsZero() {
		row.WaitMS = time.Since(rec.Acquired).Milliseconds()
	}
	appendLedger(dir, row)
}

type ledgerRow struct {
	At            time.Time `json:"at"`
	Label         string    `json:"label"`
	Tool          string    `json:"tool,omitempty"`
	Proc          string    `json:"proc,omitempty"`
	PID           int       `json:"pid"`
	Ticket        string    `json:"ticket,omitempty"`
	Slot          string    `json:"slot,omitempty"`
	SlotMode      string    `json:"slot_mode,omitempty"`
	Outcome       string    `json:"outcome"`
	WaitMS        int64     `json:"wait_ms,omitempty"`
	HeldMS        int64     `json:"held_ms,omitempty"`
	Ahead         int       `json:"ahead,omitempty"`
	Held          int       `json:"held,omitempty"`
	HeldAtAcquire int       `json:"held_at_acquire,omitempty"`
	Slots         int       `json:"slots"`
	Queued        bool      `json:"queued,omitempty"`
	Workload      Workload  `json:"workload,omitempty"`
}

func appendLedger(dir string, row ledgerRow) {
	if dir == "" {
		return
	}
	b, err := json.Marshal(row)
	if err != nil {
		return
	}
	f, err := os.OpenFile(filepath.Join(dir, "waits.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o666)
	if err != nil {
		return
	}
	_, _ = f.Write(append(b, '\n'))
	_ = f.Close()
}

func toolKey(label string) string {
	var out []string
	for _, tok := range strings.Fields(label) {
		if strings.HasPrefix(tok, "-") || strings.ContainsAny(tok, `/\:`) {
			break
		}
		out = append(out, tok)
		if len(out) == 3 {
			break
		}
	}
	if len(out) == 0 {
		return "?"
	}
	return strings.Join(out, " ")
}

func procName() string {
	if len(os.Args) == 0 {
		return ""
	}
	return filepath.Base(os.Args[0])
}

func envInt(key string, def int) int {
	if n, err := strconv.Atoi(strings.TrimSpace(os.Getenv(key))); err == nil && n >= 1 {
		return n
	}
	return def
}

func compileGoFlags(flags string, slots int) string {
	if explicitParallelFlag(flags) != "" {
		return flags
	}
	parallel := max(1, min(runtime.NumCPU(), runtime.GOMAXPROCS(0))/max(1, slots))
	if strings.TrimSpace(flags) == "" {
		return "-p=" + strconv.Itoa(parallel)
	}
	return flags + " -p=" + strconv.Itoa(parallel)
}

func explicitParallelFlag(flags string) string {
	remaining := flags
	explicit := ""
	for remaining != "" {
		remaining = strings.TrimLeftFunc(remaining, unicode.IsSpace)
		if remaining == "" {
			break
		}
		var token string
		if quote := remaining[0]; quote == '\'' || quote == '"' {
			end := strings.IndexByte(remaining[1:], quote)
			if end < 0 {
				return explicit
			}
			token, remaining = remaining[1:end+1], remaining[end+2:]
		} else if end := strings.IndexFunc(remaining, unicode.IsSpace); end >= 0 {
			token, remaining = remaining[:end], remaining[end:]
		} else {
			token, remaining = remaining, ""
		}
		if token == "-p" || strings.HasPrefix(token, "-p=") {
			explicit = token
		}
	}
	return explicit
}
