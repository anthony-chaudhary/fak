package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/orchestration"
)

func TestUltracodeSwarmSelfcheck(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := runUltracode(&stdout, &stderr, []string{"swarm", "--selfcheck"}); code != 0 {
		t.Fatalf("code=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stderr.String(), "SELFCHECK PASS") || !strings.Contains(stderr.String(), orchestration.SwarmSchemaVersion) {
		t.Fatalf("unexpected stderr=%q", stderr.String())
	}
}

func TestUltracodeSwarmHelpAndUsage(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := runUltracode(&stdout, &stderr, []string{"swarm", "--help"}); code != 0 {
		t.Fatalf("code=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "fak ultracode swarm") {
		t.Fatalf("unexpected stdout=%q", stdout.String())
	}

	stdout.Reset()
	stderr.Reset()
	if code := runUltracode(&stdout, &stderr, []string{"swarm", "bogus"}); code != 2 {
		t.Fatalf("expected exit 2 for unknown subcommand, got %d", code)
	}
}

func TestUltracodeSwarmEndToEndLifecycle(t *testing.T) {
	dir := t.TempDir()
	run := func(args ...string) (int, string, string) {
		var stdout, stderr bytes.Buffer
		full := append([]string{"swarm"}, args...)
		code := runUltracode(&stdout, &stderr, full)
		return code, stdout.String(), stderr.String()
	}

	if code, _, errOut := run("title", "--swarm-dir", dir, "--title", "Swarm E2E"); code != 0 {
		t.Fatalf("title failed: %d %s", code, errOut)
	}
	if code, _, errOut := run("add", "--swarm-dir", dir, "--name", "dev", "--brief", "Implement module", "--task", "pkg/a", "--task", "pkg/b", "--workspace", "share"); code != 0 {
		t.Fatalf("sharded add failed: %d %s", code, errOut)
	}
	if code, _, errOut := run("add", "--swarm-dir", dir, "--actor", "dev-1", "--name", "helper", "--brief", "Verify pkg/a", "--fork", "dev-1"); code != 0 {
		t.Fatalf("helper add failed: %d %s", code, errOut)
	}
	if code, out, errOut := run("post", "--swarm-dir", dir, "--body", "Status check @dev-1 @helper", "--json"); code != 0 {
		t.Fatalf("post failed: %d %s", code, errOut)
	} else if !strings.Contains(out, `"dev-1"`) || !strings.Contains(out, `"helper"`) {
		t.Fatalf("expected woken members in post json, got %s", out)
	}
	if code, _, errOut := run("model", "--swarm-dir", dir, "--name", "dev-1", "--model", "qwen3.8", "--reason", "quota"); code != 0 {
		t.Fatalf("model switch failed: %d %s", code, errOut)
	}
	// Share workspace kill without --landed must fail with exit 2.
	if code, _, _ := run("kill", "--swarm-dir", dir, "--name", "dev-1"); code != 2 {
		t.Fatalf("expected unlanded share kill to exit 2, got %d", code)
	}
	if code, _, errOut := run("kill", "--swarm-dir", dir, "--name", "dev-1", "--landed"); code != 0 {
		t.Fatalf("landed kill failed: %d %s", code, errOut)
	}

	code, statusOut, errOut := run("status", "--swarm-dir", dir, "--json")
	if code != 0 {
		t.Fatalf("status failed: %d %s", code, errOut)
	}
	var snap orchestration.SwarmStatus
	if err := json.Unmarshal([]byte(statusOut), &snap); err != nil {
		t.Fatalf("decode status json: %v\n%s", err, statusOut)
	}
	if snap.Title != "Swarm E2E" || len(snap.Members) != 4 {
		t.Fatalf("unexpected status snapshot: %+v", snap)
	}

	code, boardOut, errOut := run("board", "--swarm-dir", dir, "--since-seq", "0", "--json")
	if code != 0 {
		t.Fatalf("board failed: %d %s", code, errOut)
	}
	var posts []orchestration.SwarmPost
	if err := json.Unmarshal([]byte(boardOut), &posts); err != nil {
		t.Fatalf("decode board json: %v\n%s", err, boardOut)
	}
	if len(posts) < 5 {
		t.Fatalf("expected at least 5 board posts, got %d", len(posts))
	}

	if code, _, errOut := run("channel", "--swarm-dir", dir, "--op", "create", "--channel", "api", "--topic", "API"); code != 0 {
		t.Fatalf("channel create failed: %d %s", code, errOut)
	}
	if code, _, errOut := run("channel", "--swarm-dir", dir, "--op", "subscribe", "--channel", "api", "--members", "dev-2"); code != 0 {
		t.Fatalf("channel subscribe failed: %d %s", code, errOut)
	}
	if code, _, errOut := run("post", "--swarm-dir", dir, "--channel", "api", "--body", "Update @#api"); code != 0 {
		t.Fatalf("channel post failed: %d %s", code, errOut)
	}
	if code, _, errOut := run("read", "--swarm-dir", dir, "--actor", "dev-2", "--seq", "1"); code != 0 {
		t.Fatalf("read failed: %d %s", code, errOut)
	}
	if code, waitOut, errOut := run("wait", "--swarm-dir", dir, "--actor", "dev-2", "--since-seq", "0", "--json"); code != 0 {
		t.Fatalf("wait failed: %d %s", code, errOut)
	} else if !strings.Contains(waitOut, `"parked": false`) {
		t.Fatalf("expected wait guard to block park on unread posts, got %s", waitOut)
	}
	if code, monOut, errOut := run("monitor", "--swarm-dir", dir, "--apply", "--json"); code != 0 {
		t.Fatalf("monitor failed: %d %s", code, errOut)
	} else if !strings.Contains(monOut, `"stalled": true`) {
		t.Fatalf("expected stalled verdict, got %s", monOut)
	}
	if code, anaOut, errOut := run("analytics", "--swarm-dir", dir, "--tail", "2", "--member", "dev-2", "--json"); code != 0 {
		t.Fatalf("analytics failed: %d %s", code, errOut)
	} else if !strings.Contains(anaOut, orchestration.SwarmAnalyticsSchema) {
		t.Fatalf("expected analytics schema, got %s", anaOut)
	}

	planPath := filepath.Join(dir, "plan.json")
	if err := os.WriteFile(planPath, []byte(`{"goal":{"title":"Ship swarm","line":"Core + CLI"},"threads":[{"id":"t1","title":"Core","goal":"Core","tasks":["dev-2"]}]}`), 0o600); err != nil {
		t.Fatalf("write plan.json: %v", err)
	}
	if code, _, errOut := run("plan", "--swarm-dir", dir, "--file", planPath, "--json"); code != 0 {
		t.Fatalf("plan failed: %d %s", code, errOut)
	}
	viewPath := filepath.Join(dir, "view.json")
	if err := os.WriteFile(viewPath, []byte(`{"headline":"Live","attention":[{"id":"a1","kind":"decision","severity":"high","title":"Check","refs":[{"seq":1}]}]}`), 0o600); err != nil {
		t.Fatalf("write view.json: %v", err)
	}
	if code, ovOut, errOut := run("overview", "--swarm-dir", dir, "--file", viewPath); code != 0 {
		t.Fatalf("overview failed: %d %s", code, errOut)
	} else if !strings.Contains(ovOut, `"headline": "Live"`) {
		t.Fatalf("unexpected overview output: %s", ovOut)
	}
}
