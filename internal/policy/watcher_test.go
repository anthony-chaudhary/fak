package policy

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/adjudicator"
)

func writePolicyFile(t *testing.T, path string, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestPolicyWatcherTightenAndRejectWidenOrMalformed(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "policy.json")

	baseJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "allow": ["read_file", "search_kb"],
  "deny": {"delete_account": "POLICY_BLOCK"}
}`
	writePolicyFile(t, path, baseJSON)

	basePol, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	adj := adjudicator.New(basePol)

	var events []ReloadEvent
	w := NewPolicyWatcher(path, adj, 10*time.Millisecond, func(ev ReloadEvent) {
		events = append(events, ev)
	})

	if ev := w.poll(); ev.Changed || ev.Reloaded || ev.Err != nil {
		t.Fatalf("initial poll = %+v, want no-op", ev)
	}

	tightenJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "allow": ["read_file"],
  "deny": {"Delete_Account": "POLICY_BLOCK", "refund_payment": "POLICY_BLOCK"}
}`
	writePolicyFile(t, path, tightenJSON)
	ev := w.Reload()
	if !ev.Changed || !ev.Reloaded || ev.Err != nil || ev.Reloads != 1 || ev.Rejects != 0 {
		t.Fatalf("tighten reload = %+v, want reloaded=true reloads=1", ev)
	}
	snap := adj.PolicySnapshot()
	if snap.Allow["search_kb"] {
		t.Fatalf("search_kb still allowed after tighten")
	}
	if _, ok := snap.Deny["refund_payment"]; !ok {
		t.Fatalf("refund_payment not denied after tighten")
	}

	widenAddAllowJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "allow": ["read_file", "write_file"],
  "deny": {"delete_account": "POLICY_BLOCK", "refund_payment": "POLICY_BLOCK"}
}`
	writePolicyFile(t, path, widenAddAllowJSON)
	ev = w.Reload()
	if !ev.Changed || ev.Reloaded || ev.Err == nil || ev.Rejects != 1 {
		t.Fatalf("widen reload = %+v, want rejected with err", ev)
	}
	if adj.PolicySnapshot().Allow["write_file"] {
		t.Fatalf("widened allow applied despite rejection")
	}

	widenRemoveDenyJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "allow": ["read_file"],
  "deny": {"delete_account": "POLICY_BLOCK"}
}`
	writePolicyFile(t, path, widenRemoveDenyJSON)
	ev = w.Reload()
	if !ev.Changed || ev.Reloaded || ev.Err == nil || ev.Rejects != 2 {
		t.Fatalf("remove-deny reload = %+v, want rejected", ev)
	}
	if _, ok := adj.PolicySnapshot().Deny["refund_payment"]; !ok {
		t.Fatalf("last-good deny lost after rejected widen")
	}

	writePolicyFile(t, path, `{not valid json`)
	ev = w.Reload()
	if !ev.Changed || ev.Reloaded || ev.Err == nil || ev.Rejects != 3 {
		t.Fatalf("malformed reload = %+v, want rejected", ev)
	}
	if _, ok := adj.PolicySnapshot().Deny["refund_payment"]; !ok {
		t.Fatalf("last-good deny lost after malformed reload")
	}

	if w.Reloads() != 1 || w.Rejects() != 3 || len(events) != 4 {
		t.Fatalf("counts reloads=%d rejects=%d events=%d", w.Reloads(), w.Rejects(), len(events))
	}
}

func TestPolicyWatcherTransientReadFailureDoesNotWedgeGate(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "policy.json")

	baseJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "allow": ["read_file"],
  "deny": {"delete_account": "POLICY_BLOCK"}
}`
	writePolicyFile(t, path, baseJSON)

	basePol, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	adj := adjudicator.New(basePol)
	w := NewPolicyWatcher(path, adj, 10*time.Millisecond, nil)

	var failNext atomic.Bool
	failNext.Store(true)
	w.readFile = func(p string) ([]byte, error) {
		if failNext.Load() {
			return nil, errors.New("sharing violation")
		}
		return os.ReadFile(p)
	}

	tightenJSON := `{
  "version": "fak-policy/v1",
  "posture": "fail_closed",
  "allow": ["read_file"],
  "deny": {"delete_account": "POLICY_BLOCK"}
}`
	writePolicyFile(t, path, tightenJSON)

	ev := w.poll()
	if ev.Changed || ev.Reloaded || ev.Err != nil || w.Rejects() != 0 {
		t.Fatalf("transient read failure poll = %+v", ev)
	}

	failNext.Store(false)
	ev = w.poll()
	if !ev.Reloaded || ev.Err != nil || w.Reloads() != 1 {
		t.Fatalf("recovery poll = %+v, want reloaded=true", ev)
	}
	if adj.PolicySnapshot().Posture != adjudicator.PostureFailClosed {
		t.Fatalf("posture = %v, want fail_closed", adj.PolicySnapshot().Posture)
	}
}

func TestPolicyWatcherRunLoop(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "policy.json")

	baseJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "deny": {}
}`
	writePolicyFile(t, path, baseJSON)

	basePol, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	adj := adjudicator.New(basePol)

	reloaded := make(chan ReloadEvent, 1)
	w := NewPolicyWatcher(path, adj, 10*time.Millisecond, func(ev ReloadEvent) {
		if ev.Reloaded {
			select {
			case reloaded <- ev:
			default:
			}
		}
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		done <- w.Run(ctx)
	}()

	tightenJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "deny": {"drop_table": "POLICY_BLOCK"}
}`
	writePolicyFile(t, path, tightenJSON)

	select {
	case ev := <-reloaded:
		if !ev.Reloaded || ev.Reloads != 1 {
			t.Fatalf("event = %+v", ev)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for policy watcher Run loop to reload")
	}

	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Run returned %v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for Run to exit")
	}
}

func TestPolicyWatcherConcurrentPollAndReloadSerialized(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "policy.json")

	baseJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "allow": ["read_file", "search_kb", "list_dir"],
  "deny": {"delete_account": "POLICY_BLOCK"}
}`
	writePolicyFile(t, path, baseJSON)

	basePol, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	adj := adjudicator.New(basePol)
	w := NewPolicyWatcher(path, adj, 10*time.Millisecond, nil)

	firstApply := make(chan struct{})
	releaseFirst := make(chan struct{})
	var applyCalls atomic.Int32
	w.SetApply(func(rt Runtime) {
		if applyCalls.Add(1) == 1 {
			close(firstApply)
			<-releaseFirst
		}
		adj.SetPolicy(rt.Adjudicator)
	})

	olderJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "allow": ["read_file", "search_kb"],
  "deny": {"delete_account": "POLICY_BLOCK"}
}`
	writePolicyFile(t, path, olderJSON)

	pollDone := make(chan ReloadEvent, 1)
	go func() {
		pollDone <- w.poll()
	}()

	select {
	case <-firstApply:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for poll to enter apply")
	}

	newerTighterJSON := `{
  "version": "fak-policy/v1",
  "posture": "default_open",
  "allow": ["read_file"],
  "deny": {"delete_account": "POLICY_BLOCK", "refund_payment": "POLICY_BLOCK"}
}`
	writePolicyFile(t, path, newerTighterJSON)

	reloadDone := make(chan ReloadEvent, 1)
	go func() {
		reloadDone <- w.Reload()
	}()

	time.Sleep(20 * time.Millisecond)
	close(releaseFirst)

	pollEv := <-pollDone
	if !pollEv.Reloaded || pollEv.Err != nil {
		t.Fatalf("poll event = %+v, want reloaded", pollEv)
	}
	reloadEv := <-reloadDone
	if !reloadEv.Reloaded || reloadEv.Err != nil {
		t.Fatalf("reload event = %+v, want reloaded", reloadEv)
	}

	snap := adj.PolicySnapshot()
	if snap.Allow["search_kb"] {
		t.Fatalf("older poll policy overwrote newer tighter allow list: %+v", snap.Allow)
	}
	if _, ok := snap.Deny["refund_payment"]; !ok {
		t.Fatalf("newer tighter deny entry missing after concurrent poll/reload: %+v", snap.Deny)
	}
}
