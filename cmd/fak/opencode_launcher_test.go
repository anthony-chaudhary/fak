package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/projectassets"
)

func TestOpenCodeLauncherGuardChoice(t *testing.T) {
	orig := opencodeLaunchRun
	t.Cleanup(func() { opencodeLaunchRun = orig })

	for _, tc := range []struct {
		name        string
		choice      []string
		wantGuarded bool
	}{
		{name: "direct default"},
		{name: "explicit guard", choice: []string{"--guard"}, wantGuarded: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got []string
			opencodeLaunchRun = func(_, _ io.Writer, argv, _ []string) int {
				got = append([]string(nil), argv...)
				return 23
			}
			args := append([]string{}, tc.choice...)
			args = append(args, "--split", "off", "--quiet", "--model", "fixture", "--base-url", "http://127.0.0.1:65531/v1", "--", "run", "status")
			var stdout, stderr bytes.Buffer
			defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
			if code := runOpencode(&stdout, &stderr, args); code != 23 {
				t.Fatalf("runOpencode code = %d, want child code 23; stderr=%s", code, stderr.String())
			}
			guarded := len(got) > 1 && got[1] == "guard"
			if guarded != tc.wantGuarded {
				t.Fatalf("guarded = %v, want %v; argv=%v", guarded, tc.wantGuarded, got)
			}
			if !guarded && (len(got) == 0 || guardAgentBaseName(got[0]) != "opencode") {
				t.Fatalf("direct launch did not execute OpenCode: %v", got)
			}
		})
	}
}

// isolateOpencodeLocalDetection pins the one-touch local-backend probe to a
// stub Ollama (or nothing) so the dry-run argv does not depend on whatever
// model server the host happens to run. The FAK Strix Halo backend precedes
// Ollama in guardLocalBackends and a WSL/appliance host often serves
// 127.0.0.1:8080, so it is pointed at a refused loopback port.
func isolateOpencodeLocalDetection(t *testing.T, ollamaURL string) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve a refused loopback port: %v", err)
	}
	dead := ln.Addr().String()
	_ = ln.Close()
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("FAK_HALO_HOST", dead)
	t.Setenv("FAK_STRIX_HOST", "")
	if ollamaURL == "" {
		ollamaURL = "http://" + dead
	}
	t.Setenv("OLLAMA_HOST", ollamaURL)
}

func TestOpencodeLauncherDryRunBasic(t *testing.T) {
	t.Run("guard", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
		args := []string{"--guard", "--dry-run", "--split", "off"}
		code := runOpencode(&stdout, &stderr, args)
		if code != 0 {
			t.Fatalf("runOpencode returned %d, stderr: %s", code, stderr.String())
		}
		out := stdout.String()
		if !strings.Contains(out, " guard ") {
			t.Errorf("expected guard in dry-run stdout: %s", out)
		}
		if !strings.Contains(out, "--provider openai") {
			t.Errorf("expected --provider openai in dry-run stdout: %s", out)
		}
		if !strings.Contains(out, "-- opencode") {
			t.Errorf("expected '-- opencode' in dry-run stdout: %s", out)
		}
	})

	// f856f7b0d2 (#13485) made the guard opt-in: the default dry-run prints the
	// direct OpenCode command and says how to opt into kernel adjudication.
	t.Run("direct default", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
		code := runOpencode(&stdout, &stderr, []string{"--dry-run", "--split", "off"})
		if code != 0 {
			t.Fatalf("runOpencode returned %d, stderr: %s", code, stderr.String())
		}
		fields := strings.Fields(stdout.String())
		if len(fields) == 0 || fields[0] != "opencode" {
			t.Fatalf("direct dry-run must execute opencode itself: %q", stdout.String())
		}
		if argvHas(fields, "guard") || argvHas(fields, "--provider") || argvHas(fields, "--") {
			t.Errorf("direct dry-run leaked guard argv: %q", stdout.String())
		}
		if !strings.Contains(stderr.String(), "guard       = off (pass --guard") {
			t.Errorf("direct dry-run must report the guard is off: %s", stderr.String())
		}
	})
}

func TestOpencodeLauncherProbeWiring(t *testing.T) {
	var stdout, stderr bytes.Buffer
	defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
	args := []string{"--guard", "--dry-run", "--probe", "say hello from test", "--split", "off", "--pure"}
	code := runOpencode(&stdout, &stderr, args)
	if code != 0 {
		t.Fatalf("runOpencode returned %d, stderr: %s", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "--probe") {
		t.Errorf("expected --probe flag for guard in dry-run stdout: %s", out)
	}
	if !strings.Contains(out, "-- opencode run ") || !strings.Contains(out, "--format json --auto say hello from test") {
		t.Errorf("expected probe run command in dry-run stdout: %s", out)
	}
	if strings.Contains(out, "--pure") {
		t.Errorf("OpenCode v2 run rejects --pure; dry-run stdout: %s", out)
	}
	if strings.Contains(out, "--dangerously-skip-permissions") {
		t.Errorf("unexpected retired --dangerously-skip-permissions flag in dry-run stdout: %s", out)
	}

	// Without --guard the probe runs OpenCode directly, and the unattended --auto
	// bypass is not implied: skip-permissions defaults on only under the guard
	// (f856f7b0d2, #13485).
	stdout.Reset()
	stderr.Reset()
	code = runOpencode(&stdout, &stderr, []string{"--dry-run", "--probe", "say hello from test", "--split", "off", "--pure"})
	if code != 0 {
		t.Fatalf("direct runOpencode returned %d, stderr: %s", code, stderr.String())
	}
	direct := stdout.String()
	if !strings.HasPrefix(direct, "opencode ") || strings.Contains(direct, "--probe") {
		t.Errorf("direct probe must run opencode itself, not guard --probe: %s", direct)
	}
	if !strings.HasPrefix(direct, "opencode run ") || !strings.Contains(direct, "--format json say hello from test") || strings.Contains(direct, "--pure") {
		t.Errorf("expected direct probe run command without --pure in dry-run stdout: %s", direct)
	}
	if strings.Contains(direct, "--auto") {
		t.Errorf("direct probe must not imply the --auto permission bypass: %s", direct)
	}
}

func TestOpencodeLauncherSkipPermissionsFalsePreservesNativePrompts(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "test-key")

	// --guard: skip-permissions defaults on only under the guard (f856f7b0d2,
	// #13485), so without it this override would pass vacuously.
	var stdout, stderr bytes.Buffer
	defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
	code := runOpencode(&stdout, &stderr, []string{
		"--guard",
		"--dry-run",
		"--probe", "say hello from test",
		"--skip-permissions=false",
	})
	if code != 0 {
		t.Fatalf("runOpencode returned %d, stderr: %s", code, stderr.String())
	}
	if out := stdout.String(); strings.Contains(out, "--auto") || strings.Contains(out, "--dangerously-skip-permissions") {
		t.Fatalf("--skip-permissions=false emitted an OpenCode permission bypass flag: %s", out)
	}
}

func TestOpencodeLauncherOptions(t *testing.T) {
	opts := opencodeLaunchOptions{
		splitMode:     "off",
		splitWhere:    "bottom",
		splitInterval: 1 * time.Second,
		policyPath:    "custom-policy.json",
		apiKeyEnv:     "MY_API_KEY",
		baseURL:       "http://127.0.0.1:8001/v1",
		model:         "glm-5.3-flash",
		auditPath:     "my-audit.jsonl",
		quiet:         true,
		localAuto:     true,
		passthrough:   []string{"run", "do task"},
	}
	argv := buildOpencodeLaunchArgv("fak", opts)
	line := strings.Join(argv, " ")
	expectedParts := []string{
		"fak guard",
		"--provider openai",
		"--policy custom-policy.json",
		"--api-key-env MY_API_KEY",
		"--base-url http://127.0.0.1:8001/v1",
		"--model glm-5.3-flash",
		"--audit my-audit.jsonl",
		"--quiet",
		"--local",
		"-- opencode run --model fak/glm-5.3-flash do task",
	}
	for _, part := range expectedParts {
		if !strings.Contains(line, part) {
			t.Errorf("missing expected part %q in argv line: %s", part, line)
		}
	}
}

func TestOpencodeLauncherPinsChildModelOverProjectAgent(t *testing.T) {
	tests := []struct {
		name      string
		opts      opencodeLaunchOptions
		wantChild []string
	}{
		{
			name: "passthrough run avoids double provider prefix and pins after run",
			opts: opencodeLaunchOptions{
				splitMode: "off", splitWhere: "bottom",
				model:       "fak/Qwen3.8-27B-UD-Q2_K_XL",
				passthrough: []string{"run", "--agent", "build"},
			},
			wantChild: []string{
				"run", "--model", "fak/Qwen3.8-27B-UD-Q2_K_XL", "--agent", "build",
			},
		},
		{
			name: "probe pins child after run and preserves passthrough",
			opts: opencodeLaunchOptions{
				splitMode: "off", splitWhere: "bottom", model: "Qwen3.8-27B-UD-Q2_K_XL",
				probePrompt: "inspect repo", auto: true,
				passthrough: []string{"--log-level", "ERROR"},
			},
			wantChild: []string{
				"run", "--model", "fak/Qwen3.8-27B-UD-Q2_K_XL",
				"--format", "json", "--auto", "inspect repo", "--log-level", "ERROR",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := buildOpencodeLaunchArgv("fak", tc.opts)
			separator := -1
			for i := 0; i+1 < len(got); i++ {
				if got[i] == "--" && got[i+1] == "opencode" {
					separator = i
					break
				}
			}
			if separator < 0 {
				t.Fatalf("argv has no child boundary `-- opencode`: %#v", got)
			}
			child := got[separator+2:]
			if strings.Join(child, "\x00") != strings.Join(tc.wantChild, "\x00") {
				t.Fatalf("child argv = %#v, want %#v", child, tc.wantChild)
			}
			modelFlags := 0
			for _, arg := range child {
				if arg == "--model" {
					modelFlags++
				}
			}
			if modelFlags != 1 {
				t.Fatalf("child argv has %d --model flags, want exactly one: %#v", modelFlags, child)
			}
		})
	}
}

func TestOpencodeLauncherSplitValidation(t *testing.T) {
	if err := validateOpencodeLaunchSplit("invalid", "bottom"); err == nil {
		t.Errorf("expected error for invalid split mode")
	}
	if err := validateOpencodeLaunchSplit("auto", "invalid"); err == nil {
		t.Errorf("expected error for invalid split where")
	}
	if err := validateOpencodeLaunchSplit("auto", "bottom"); err != nil {
		t.Errorf("unexpected error for valid split: %v", err)
	}
}

// opencodeLauncherAssetFixture materializes a minimal project-assets manifest
// with a canonical skill that has no generated adapter yet.
func opencodeLauncherAssetFixture(t *testing.T) (ws, skillMD string) {
	t.Helper()
	ws = t.TempDir()
	manifestDir := filepath.Join(ws, ".claude")
	if err := os.MkdirAll(filepath.Join(ws, ".claude", "skills", "openskill"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(ws, ".claude", "memory"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(ws, ".claude", "goal-prompts"), 0755); err != nil {
		t.Fatal(err)
	}
	manifestJSON := `{
  "schema": "fak-project-assets/1",
  "skills": {
    "canonical_root": ".claude/skills",
    "codex_root": ".agents/skills",
    "include": ["SKILL.md"],
    "exclude": []
  },
  "memories": {
    "canonical_root": ".claude/memory",
    "include": ["*.md"],
    "exclude": []
  },
  "goal_prompts": {
    "canonical_root": ".claude/goal-prompts",
    "include": ["*.md"],
    "exclude": []
  },
  "harnesses": {
    "claude": {"skills": ".claude/skills", "memories": ".claude/memory", "goal_prompts": ".claude/goal-prompts"},
    "codex": {"skills": ".agents/skills", "memories": "cmd", "goal_prompts": ".claude/goal-prompts"},
    "fak-native": {"skills": ".claude/skills", "memories": "cmd", "goal_prompts": ".claude/goal-prompts"},
    "opencode": {"skills": ".agents/skills", "memories": "cmd", "goal_prompts": ".claude/goal-prompts"}
  }
}`
	if err := os.WriteFile(filepath.Join(manifestDir, "project-assets.json"), []byte(manifestJSON), 0644); err != nil {
		t.Fatal(err)
	}
	skillMD = "---\nname: openskill\ndescription: OpenCode test skill\n---\n# Open\n"
	if err := os.WriteFile(filepath.Join(ws, ".claude", "skills", "openskill", "SKILL.md"), []byte(skillMD), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ws, ".claude", "memory", "base.md"), []byte("memory\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ws, ".claude", "goal-prompts", "base.md"), []byte("prompt\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ws, "opencode.json"), []byte(`{"snapshot": false}`), 0644); err != nil {
		t.Fatal(err)
	}
	return ws, skillMD
}

func opencodeLauncherAdapterPath(ws string) string {
	return filepath.Join(ws, ".agents", "skills", "openskill", "SKILL.md")
}

func TestOpencodeLauncherDoesNotSynchronizeProjectAssets(t *testing.T) {
	ws, skillMD := opencodeLauncherAssetFixture(t)
	adapterPath := opencodeLauncherAdapterPath(ws)
	canonicalPath := filepath.Join(ws, ".claude", "skills", "openskill", "SKILL.md")
	if _, err := os.Stat(adapterPath); !os.IsNotExist(err) {
		t.Fatalf("expected adapter to not exist before launch")
	}

	origRun := opencodeLaunchRun
	ran := false
	opencodeLaunchRun = func(stdout, stderr io.Writer, argv, env []string) int {
		ran = true
		return 0
	}
	t.Cleanup(func() { opencodeLaunchRun = origRun })

	t.Chdir(ws)
	var stdout, stderr bytes.Buffer
	defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
	// Project assets are read, never written, on a guarded launch.
	code := runOpencode(&stdout, &stderr, []string{"--guard", "--quiet"})
	if code != 0 {
		t.Fatalf("runOpencode failed with code %d, stderr: %s", code, stderr.String())
	}
	if !ran {
		t.Fatal("expected opencodeLaunchRun to be called")
	}
	if _, err := os.Stat(adapterPath); !os.IsNotExist(err) {
		t.Fatalf("guarded launch must not materialize project adapter assets; stat err = %v", err)
	}
	if b, err := os.ReadFile(canonicalPath); err != nil || string(b) != skillMD {
		t.Fatalf("canonical skill changed on launch: err=%v content=%q", err, b)
	}
}

func TestOpenCodeLauncherProjectAssetsRequireExplicitWrite(t *testing.T) {
	ws, _ := opencodeLauncherAssetFixture(t)
	adapterPath := opencodeLauncherAdapterPath(ws)

	origRun := opencodeLaunchRun
	opencodeLaunchRun = func(stdout, stderr io.Writer, argv, env []string) int { return 0 }
	t.Cleanup(func() { opencodeLaunchRun = origRun })

	t.Chdir(ws)
	var stdout, stderr bytes.Buffer
	defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
	if code := runOpencode(&stdout, &stderr, []string{"--guard", "--quiet"}); code != 0 {
		t.Fatalf("runOpencode failed with code %d, stderr: %s", code, stderr.String())
	}
	if _, err := os.Stat(adapterPath); !os.IsNotExist(err) {
		t.Fatalf("launch wrote project assets before any explicit write; stat err = %v", err)
	}

	if _, err := projectassets.Build(ws, true); err != nil {
		t.Fatalf("explicit project-assets write failed: %v", err)
	}
	if _, err := os.Stat(adapterPath); err != nil {
		t.Fatalf("explicit write did not materialize the adapter: %v", err)
	}
}

func TestOpencodeLauncherVerifiesSnapshotWarning(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "opencode.json"), []byte(`{"snapshot": true}`), 0644); err != nil {
		t.Fatal(err)
	}

	origRun := opencodeLaunchRun
	opencodeLaunchRun = func(stdout, stderr io.Writer, argv, env []string) int {
		return 0
	}
	t.Cleanup(func() { opencodeLaunchRun = origRun })

	t.Chdir(ws)
	var stdout, stderr bytes.Buffer
	defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
	code := runOpencode(&stdout, &stderr, nil)
	if code != 0 {
		t.Fatalf("runOpencode returned %d, stderr: %s", code, stderr.String())
	}
	if !strings.Contains(stderr.String(), "warning:") || !strings.Contains(stderr.String(), "snapshot") {
		t.Fatalf("expected snapshot warning in stderr, got: %s", stderr.String())
	}

	// With --quiet, warning should be suppressed
	stderr.Reset()
	code = runOpencode(&stdout, &stderr, []string{"--quiet"})
	if code != 0 {
		t.Fatalf("runOpencode returned %d, stderr: %s", code, stderr.String())
	}
	if strings.Contains(stderr.String(), "warning:") {
		t.Fatalf("expected warning to be suppressed with --quiet, got: %s", stderr.String())
	}
}

func TestOpencodeLauncherModelDefault(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "")
	var stdout, stderr bytes.Buffer
	defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
	args := []string{"--dry-run", "--split", "off", "--probe", "hi"}
	code := runOpencode(&stdout, &stderr, args)
	if code != 0 {
		t.Fatalf("runOpencode returned %d, stderr: %s", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "run --model") {
		t.Errorf("expected --model in dry-run stdout: %s", out)
	}
}

func TestOpencodeLauncherAutoDetectedModelWiring(t *testing.T) {
	t.Run("buildOpencodeLaunchArgv wires detected model", func(t *testing.T) {
		opts := opencodeLaunchOptions{
			splitMode:  "off",
			splitWhere: "bottom",
			model:      "qwen2.5-coder:7b",
		}
		argv := buildOpencodeLaunchArgv("fak", opts)
		foundModel := false
		for i, arg := range argv {
			if arg == "--model" && i+1 < len(argv) && argv[i+1] == "qwen2.5-coder:7b" {
				foundModel = true
				break
			}
		}
		if !foundModel {
			t.Errorf("buildOpencodeLaunchArgv missing '--model qwen2.5-coder:7b', got argv: %v", argv)
		}
	})

	t.Run("buildOpencodeLaunchArgv omits model flag when empty", func(t *testing.T) {
		opts := opencodeLaunchOptions{
			splitMode:  "off",
			splitWhere: "bottom",
			model:      "",
		}
		argv := buildOpencodeLaunchArgv("fak", opts)
		for _, arg := range argv {
			if arg == "--model" {
				t.Errorf("buildOpencodeLaunchArgv unexpectedly included '--model' when model was empty: %v", argv)
			}
		}
	})

	t.Run("runOpencode auto-detects local backend model", func(t *testing.T) {
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/api/tags" {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(`{"models":[{"name":"qwen2.5-coder:7b"}]}`))
				return
			}
			http.NotFound(w, r)
		}))
		defer ts.Close()

		isolateOpencodeLocalDetection(t, ts.URL)

		// The guarded launch hands guard the detected model; the direct launch
		// (default since f856f7b0d2, #13485) pins it on the OpenCode child.
		for _, mode := range []struct {
			name, wantModel string
			args            []string
		}{
			{name: "guard", args: []string{"--guard"}, wantModel: "--model qwen2.5-coder:7b"},
			{name: "direct", args: []string{"--probe", "hi"}, wantModel: "opencode run --model fak/qwen2.5-coder:7b"},
		} {
			var stdout, stderr bytes.Buffer
			defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
			args := append(append([]string{}, mode.args...), "--dry-run", "--split", "off")
			code := runOpencode(&stdout, &stderr, args)
			if code != 0 {
				t.Fatalf("%s: runOpencode returned %d, stderr: %s", mode.name, code, stderr.String())
			}
			out := stdout.String()
			if !strings.Contains(out, mode.wantModel) {
				t.Errorf("%s: expected %q in dry-run stdout: %s", mode.name, mode.wantModel, out)
			}
			errOut := stderr.String()
			if !strings.Contains(errOut, "auto-connected to local Ollama") || !strings.Contains(errOut, "qwen2.5-coder:7b") {
				t.Errorf("%s: expected auto-connection diagnostics in stderr: %s", mode.name, errOut)
			}
		}
	})

	t.Run("runOpencode with explicit model flag overrides auto-detection", func(t *testing.T) {
		// A live detected model makes the override observable: without it the
		// explicit --model would win by default, not by precedence.
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/api/tags" {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"models":[{"name":"qwen2.5-coder:7b"}]}`))
				return
			}
			http.NotFound(w, r)
		}))
		defer ts.Close()
		isolateOpencodeLocalDetection(t, ts.URL)

		for _, mode := range []struct {
			name, wantModel string
			args            []string
		}{
			{name: "guard", args: []string{"--guard"}, wantModel: "--model custom-model:32b"},
			{name: "direct", args: []string{"--probe", "hi"}, wantModel: "opencode run --model fak/custom-model:32b"},
		} {
			var stdout, stderr bytes.Buffer
			defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
			args := append(append([]string{}, mode.args...), "--dry-run", "--split", "off", "--model", "custom-model:32b")
			code := runOpencode(&stdout, &stderr, args)
			if code != 0 {
				t.Fatalf("%s: runOpencode returned %d, stderr: %s", mode.name, code, stderr.String())
			}
			out := stdout.String()
			if !strings.Contains(out, mode.wantModel) {
				t.Errorf("%s: expected %q in dry-run stdout: %s", mode.name, mode.wantModel, out)
			}
			if strings.Contains(out, "qwen2.5-coder:7b") {
				t.Errorf("%s: detected model leaked past the explicit --model: %s", mode.name, out)
			}
		}
	})
}

// TestOpencodeLaunchSplit (Witness for #12304) proves `fak opencode` routes its split-view
// flags into the `fak guard` child argv verbatim, defaults them, rejects bad values, and that
// the split-plan terminal detection the guard process relies on reaches the new macOS hosts.
func TestOpencodeLaunchSplit(t *testing.T) {
	t.Run("dry-run forwards split flags", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
		code := runOpencode(&stdout, &stderr, []string{
			"--guard", "--dry-run", "--split", "on", "--split-where", "right", "--split-interval", "3s",
		})
		if code != 0 {
			t.Fatalf("runOpencode returned %d, stderr: %s", code, stderr.String())
		}
		out := stdout.String()
		for _, want := range []string{"--split on", "--split-where right", "--split-interval 3s", "-- opencode"} {
			if !strings.Contains(out, want) {
				t.Errorf("expected %q in dry-run stdout: %s", want, out)
			}
		}
	})

	t.Run("default split mode is auto", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
		code := runOpencode(&stdout, &stderr, []string{"--guard", "--dry-run"})
		if code != 0 {
			t.Fatalf("runOpencode returned %d, stderr: %s", code, stderr.String())
		}
		out := stdout.String()
		if !strings.Contains(out, "--split auto") {
			t.Errorf("expected default '--split auto' in dry-run stdout: %s", out)
		}
		if !strings.Contains(out, "--split-where bottom") {
			t.Errorf("expected default '--split-where bottom' in dry-run stdout: %s", out)
		}
	})

	t.Run("split off is honored", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
		code := runOpencode(&stdout, &stderr, []string{"--guard", "--dry-run", "--split", "off"})
		if code != 0 {
			t.Fatalf("runOpencode returned %d, stderr: %s", code, stderr.String())
		}
		if out := stdout.String(); !strings.Contains(out, "--split off") {
			t.Errorf("expected '--split off' in dry-run stdout: %s", out)
		}
	})

	t.Run("rejects bad split mode", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
		code := runOpencode(&stdout, &stderr, []string{"--dry-run", "--split", "sideways"})
		if code != 2 {
			t.Fatalf("runOpencode returned %d, want 2; stderr: %s", code, stderr.String())
		}
		if !strings.Contains(stderr.String(), "split") {
			t.Errorf("expected split error in stderr: %s", stderr.String())
		}
	})

	t.Run("rejects bad split where", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
		code := runOpencode(&stdout, &stderr, []string{"--dry-run", "--split-where", "diagonal"})
		if code != 2 {
			t.Fatalf("runOpencode returned %d, want 2; stderr: %s", code, stderr.String())
		}
		if !strings.Contains(stderr.String(), "split") {
			t.Errorf("expected split error in stderr: %s", stderr.String())
		}
	})

	t.Run("mac hosts resolve to a real split plan", func(t *testing.T) {
		wez, err := buildGuardSplitPlan("darwin", envFunc(map[string]string{"WEZTERM_PANE": "1"}), lookPathOK, "fak", "bottom", guardOverlayArgs())
		if err != nil {
			t.Fatalf("wezterm: unexpected error: %v", err)
		}
		if wez.Host != "wezterm" {
			t.Fatalf("wezterm host = %q, want wezterm", wez.Host)
		}

		ghostty, err := buildGuardSplitPlan("darwin", envFunc(map[string]string{"GHOSTTY_RESOURCES_DIR": "/x"}), lookPathOK, "fak", "bottom", guardOverlayArgs())
		if err != nil {
			t.Fatalf("ghostty: unexpected error: %v", err)
		}
		if ghostty.Host != "ghostty" {
			t.Fatalf("ghostty host = %q, want ghostty", ghostty.Host)
		}
	})

	t.Run("degraded banner is on by default and can be disabled", func(t *testing.T) {
		if on := guardSplitDegradedBanner(envFunc(nil)); on == "" {
			t.Fatal("degraded banner should be enabled by default")
		}
		if off := guardSplitDegradedBanner(envFunc(map[string]string{"FAK_SPLIT_BANNER": "0"})); off != "" {
			t.Fatalf("FAK_SPLIT_BANNER=0 should disable the banner, got %q", off)
		}
	})
}

func TestOpencodeLauncherHaloStrixFlagsRetired(t *testing.T) {
	for _, flag := range []string{"--halo", "--strix"} {
		t.Run(flag, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
			if code := runOpencode(&stdout, &stderr, []string{"--dry-run", "--split", "off", flag}); code != 2 {
				t.Fatalf("runOpencode %s = %d, want 2", flag, code)
			}
		})
		t.Run("config "+flag, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			defer func() { t.Logf("STDOUT:\n%s\nSTDERR:\n%s", stdout.String(), stderr.String()) }()
			if code := runOpencode(&stdout, &stderr, []string{"config", flag}); code != 2 {
				t.Fatalf("runOpencode config %s = %d, want 2", flag, code)
			}
		})
	}
}

func TestOpencodeLauncherDarwinOneTouchMetalSession(t *testing.T) {
	// The one-touch darwin path sets ggufPath="default" and metal=true but must NOT set
	// gpuBackend: Apple-Silicon Metal is the guard session forward (`fak guard --metal`),
	// not the unregistered compute backend `metal`.
	opts := opencodeLaunchOptions{
		splitMode:  "off",
		splitWhere: "bottom",
		ggufPath:   "default",
		metal:      true,
	}
	argv := buildOpencodeLaunchArgv("fak", opts)

	if !argvHas(argv, "--metal") {
		t.Errorf("expected '--metal' in argv: %v", argv)
	}
	if !argvHas(argv, "--gguf") {
		t.Errorf("expected '--gguf' in argv: %v", argv)
	}
	for i, arg := range argv {
		if arg == "--backend" && i+1 < len(argv) && argv[i+1] == "metal" {
			t.Errorf("one-touch Metal must not pass '--backend metal'; argv: %v", argv)
		}
	}
}

func TestOpencodeLauncherBackendStillEmittedWithMetal(t *testing.T) {
	// --backend remains available alongside explicit non-Metal backends; --metal is additive.
	opts := opencodeLaunchOptions{
		splitMode:  "off",
		splitWhere: "bottom",
		ggufPath:   "default",
		gpuBackend: "cpu",
		metal:      true,
	}
	argv := buildOpencodeLaunchArgv("fak", opts)
	if !argvHas(argv, "--metal") {
		t.Errorf("expected '--metal' in argv: %v", argv)
	}
	if !argvHasPair(argv, "--backend", "cpu") {
		t.Errorf("expected '--backend cpu' in argv: %v", argv)
	}
}

func argvHas(argv []string, want string) bool {
	for _, a := range argv {
		if a == want {
			return true
		}
	}
	return false
}

func argvHasPair(argv []string, flag, val string) bool {
	for i, a := range argv {
		if a == flag && i+1 < len(argv) && argv[i+1] == val {
			return true
		}
	}
	return false
}

func TestOpenCodeDirectSessionConfig(t *testing.T) {
	t.Run("binds model, small_model, child pins, and advertised limits without mutating disk config", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"object":"list","data":[{"id":"local-direct-model","context_length":16384,"max_output_tokens":1024}]}`)
				return
			}
			http.NotFound(w, r)
		}))
		defer srv.Close()

		ws := t.TempDir()
		diskCfgPath := filepath.Join(ws, "opencode.json")
		diskCfg := `{"small_model":"external/tiny","agent":{"explore":{"model":"external/explore-model"},"title":{"model":"anthropic/claude-haiku"}}}`
		if err := os.WriteFile(diskCfgPath, []byte(diskCfg), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Chdir(ws)
		t.Setenv("PWD", ws)
		t.Setenv("HOME", ws)
		t.Setenv("USERPROFILE", ws)
		t.Setenv("XDG_CONFIG_HOME", filepath.Join(ws, "xdg"))
		t.Setenv("OPENCODE_CONFIG", "")
		t.Setenv("OPENCODE_CONFIG_CONTENT", `{"small_model":"outside/small","agent":{"plan":{"model":"outside/plan"}}}`)

		origRun := opencodeLaunchRun
		t.Cleanup(func() { opencodeLaunchRun = origRun })
		var gotEnv []string
		opencodeLaunchRun = func(_, _ io.Writer, _, env []string) int {
			gotEnv = append([]string(nil), env...)
			return 0
		}

		var stdout, stderr bytes.Buffer
		code := runOpencode(&stdout, &stderr, []string{
			"--base-url", srv.URL + "/v1",
			"--model", "local-direct-model",
			"--split", "off",
			"--quiet",
		})
		if code != 0 {
			t.Fatalf("runOpencode code=%d stderr=%s", code, stderr.String())
		}
		raw := opencodeEnvValue(gotEnv, "OPENCODE_CONFIG_CONTENT")
		var cfg map[string]any
		if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
			t.Fatalf("decode OPENCODE_CONFIG_CONTENT: %v (%s)", err, raw)
		}
		if cfg["model"] != "fak/local-direct-model" {
			t.Fatalf("model = %v, want fak/local-direct-model", cfg["model"])
		}
		if cfg["small_model"] != "fak/local-direct-model" {
			t.Fatalf("small_model = %v, want fak/local-direct-model", cfg["small_model"])
		}
		providers, _ := cfg["provider"].(map[string]any)
		fakProv, _ := providers["fak"].(map[string]any)
		modelsMap, _ := fakProv["models"].(map[string]any)
		m, _ := modelsMap["local-direct-model"].(map[string]any)
		lim, _ := m["limit"].(map[string]any)
		if lim["context"] != float64(16384) || lim["output"] != float64(1024) {
			t.Fatalf("limit = %#v, want context=16384 output=1024", lim)
		}
		agents, _ := cfg["agent"].(map[string]any)
		for _, agentName := range []string{"explore", "title", "plan"} {
			a, _ := agents[agentName].(map[string]any)
			if a["model"] != "fak/local-direct-model" {
				t.Fatalf("agent.%s.model = %v, want fak/local-direct-model", agentName, a["model"])
			}
		}
		afterDisk, err := os.ReadFile(diskCfgPath)
		if err != nil || string(afterDisk) != diskCfg {
			t.Fatalf("disk opencode.json modified: err=%v got=%q", err, string(afterDisk))
		}
	})

	t.Run("stricter user limit survives and larger user limit is clamped to advertised cap", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" {
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"object":"list","data":[{"id":"local-direct-model","context_length":32768,"max_output_tokens":4096}]}`)
				return
			}
			http.NotFound(w, r)
		}))
		defer srv.Close()

		ws := t.TempDir()
		t.Chdir(ws)
		t.Setenv("PWD", ws)
		t.Setenv("HOME", ws)
		t.Setenv("USERPROFILE", ws)
		t.Setenv("XDG_CONFIG_HOME", filepath.Join(ws, "xdg"))
		t.Setenv("OPENCODE_CONFIG", "")
		t.Setenv("OPENCODE_CONFIG_CONTENT", `{"provider":{"fak":{"models":{"local-direct-model":{"limit":{"context":8192,"output":512}}}}}}`)

		origRun := opencodeLaunchRun
		t.Cleanup(func() { opencodeLaunchRun = origRun })
		var gotEnv []string
		opencodeLaunchRun = func(_, _ io.Writer, _, env []string) int {
			gotEnv = append([]string(nil), env...)
			return 0
		}

		var stdout, stderr bytes.Buffer
		if code := runOpencode(&stdout, &stderr, []string{"--base-url", srv.URL + "/v1", "--model", "local-direct-model", "--split", "off", "--quiet"}); code != 0 {
			t.Fatalf("runOpencode code=%d stderr=%s", code, stderr.String())
		}
		var cfg map[string]any
		if err := json.Unmarshal([]byte(opencodeEnvValue(gotEnv, "OPENCODE_CONFIG_CONTENT")), &cfg); err != nil {
			t.Fatal(err)
		}
		lim, ok := cfg["provider"].(map[string]any)["fak"].(map[string]any)["models"].(map[string]any)["local-direct-model"].(map[string]any)["limit"].(map[string]any)
		if !ok {
			t.Fatalf("missing limit in %#v", cfg)
		}
		if lim["context"] != float64(8192) || lim["output"] != float64(512) {
			t.Fatalf("stricter user limit = %#v, want 8192/512", lim)
		}

		t.Setenv("OPENCODE_CONFIG_CONTENT", `{"provider":{"fak":{"models":{"local-direct-model":{"limit":{"context":131072,"output":16384}}}}}}`)
		if code := runOpencode(&stdout, &stderr, []string{"--base-url", srv.URL + "/v1", "--model", "local-direct-model", "--split", "off", "--quiet"}); code != 0 {
			t.Fatalf("runOpencode code=%d stderr=%s", code, stderr.String())
		}
		cfg = nil
		if err := json.Unmarshal([]byte(opencodeEnvValue(gotEnv, "OPENCODE_CONFIG_CONTENT")), &cfg); err != nil {
			t.Fatal(err)
		}
		lim, ok = cfg["provider"].(map[string]any)["fak"].(map[string]any)["models"].(map[string]any)["local-direct-model"].(map[string]any)["limit"].(map[string]any)
		if !ok {
			t.Fatalf("missing clamped limit in %#v", cfg)
		}
		if lim["context"] != float64(32768) || lim["output"] != float64(4096) {
			t.Fatalf("clamped limit = %#v, want 32768/4096", lim)
		}
	})

	t.Run("invalid or unavailable catalog metadata fails conservatively", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = io.WriteString(w, `not-json`)
		}))
		defer srv.Close()

		ws := t.TempDir()
		t.Chdir(ws)
		t.Setenv("PWD", ws)
		t.Setenv("HOME", ws)
		t.Setenv("USERPROFILE", ws)
		t.Setenv("XDG_CONFIG_HOME", filepath.Join(ws, "xdg"))
		t.Setenv("OPENCODE_CONFIG", "")
		t.Setenv("OPENCODE_CONFIG_CONTENT", "")

		origRun := opencodeLaunchRun
		t.Cleanup(func() { opencodeLaunchRun = origRun })
		var gotEnv []string
		opencodeLaunchRun = func(_, _ io.Writer, _, env []string) int {
			gotEnv = append([]string(nil), env...)
			return 0
		}

		var stdout, stderr bytes.Buffer
		if code := runOpencode(&stdout, &stderr, []string{"--base-url", srv.URL + "/v1", "--model", "local-direct-model", "--split", "off", "--quiet"}); code != 0 {
			t.Fatalf("runOpencode code=%d stderr=%s", code, stderr.String())
		}
		var cfg map[string]any
		if err := json.Unmarshal([]byte(opencodeEnvValue(gotEnv, "OPENCODE_CONFIG_CONTENT")), &cfg); err != nil {
			t.Fatal(err)
		}
		m := cfg["provider"].(map[string]any)["fak"].(map[string]any)["models"].(map[string]any)["local-direct-model"].(map[string]any)
		if _, hasLimit := m["limit"]; hasLimit {
			t.Fatalf("unexpected invented limit when catalog unavailable: %#v", m["limit"])
		}
	})

	t.Run("installed opencode loopback routes main title and child within cap", func(t *testing.T) {
		opencode, err := exec.LookPath("opencode")
		if err != nil {
			t.Skip("installed opencode not on PATH")
		}
		if opencodeCrossesWSLInterop(opencode) {
			native, ok := lookNativeOpencodeOnWSL()
			if !ok {
				t.Skip("native opencode required under WSL")
			}
			opencode = native
		}

		const (
			modelName = "local-direct-model"
			maxOutCap = 640
		)
		type capturedReq struct {
			Kind      string
			Model     string
			MaxTokens int
			SHA256    string
		}
		var (
			mu       sync.Mutex
			captured []capturedReq
			mainCall int
		)
		writeSSE := func(w http.ResponseWriter, id string, delta map[string]any, finish string) {
			w.Header().Set("Content-Type", "text/event-stream")
			chunk1, _ := json.Marshal(map[string]any{
				"id": id, "object": "chat.completion.chunk", "created": 1, "model": modelName,
				"choices": []any{map[string]any{"index": 0, "delta": delta}},
			})
			chunk2, _ := json.Marshal(map[string]any{
				"id": id, "object": "chat.completion.chunk", "created": 1, "model": modelName,
				"choices": []any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": finish}},
				"usage":   map[string]any{"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
			})
			_, _ = fmt.Fprintf(w, "data: %s\n\ndata: %s\n\ndata: [DONE]\n\n", chunk1, chunk2)
		}
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/v1/models" || r.URL.Path == "/models" {
				w.Header().Set("Content-Type", "application/json")
				_, _ = fmt.Fprintf(w, `{"object":"list","data":[{"id":%q,"context_length":16384,"max_output_tokens":%d}]}`, modelName, maxOutCap)
				return
			}
			if r.URL.Path != "/v1/chat/completions" && r.URL.Path != "/chat/completions" {
				http.NotFound(w, r)
				return
			}
			body, err := io.ReadAll(r.Body)
			if err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			var req struct {
				Model     string `json:"model"`
				MaxTokens int    `json:"max_tokens"`
				Stream    bool   `json:"stream"`
			}
			if err := json.Unmarshal(body, &req); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			kind := "main"
			lowerBody := strings.ToLower(string(body))
			switch {
			case strings.Contains(lowerBody, "title generator"):
				kind = "title"
			case strings.Contains(lowerBody, "child-probe-token"):
				kind = "child"
			}
			sum := sha256.Sum256(body)
			mu.Lock()
			captured = append(captured, capturedReq{
				Kind: kind, Model: req.Model, MaxTokens: req.MaxTokens,
				SHA256: fmt.Sprintf("%x", sum),
			})
			if kind == "main" {
				mainCall++
			}
			curMain := mainCall
			mu.Unlock()

			if kind == "title" {
				if req.Stream {
					writeSSE(w, "cmpl-title", map[string]any{"role": "assistant", "content": "Direct probe"}, "stop")
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(map[string]any{
					"id": "cmpl-title", "object": "chat.completion", "created": 1, "model": modelName,
					"choices": []any{map[string]any{"index": 0, "message": map[string]any{"role": "assistant", "content": "Direct probe"}, "finish_reason": "stop"}},
					"usage":   map[string]any{"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
				})
				return
			}
			if kind == "child" {
				if req.Stream {
					writeSSE(w, "cmpl-child", map[string]any{"role": "assistant", "content": "child-done"}, "stop")
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(map[string]any{
					"id": "cmpl-child", "object": "chat.completion", "created": 1, "model": modelName,
					"choices": []any{map[string]any{"index": 0, "message": map[string]any{"role": "assistant", "content": "child-done"}, "finish_reason": "stop"}},
					"usage":   map[string]any{"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
				})
				return
			}
			if curMain == 1 {
				argsJSON, _ := json.Marshal(map[string]any{
					"description":   "child probe",
					"prompt":        "Reply with child-probe-token",
					"subagent_type": "explore",
				})
				if req.Stream {
					writeSSE(w, "cmpl-main-1", map[string]any{
						"role": "assistant",
						"tool_calls": []any{map[string]any{
							"index": 0, "id": "call_task_1", "type": "function",
							"function": map[string]any{"name": "task", "arguments": string(argsJSON)},
						}},
					}, "tool_calls")
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(map[string]any{
					"id": "cmpl-main-1", "object": "chat.completion", "created": 1, "model": modelName,
					"choices": []any{map[string]any{
						"index": 0,
						"message": map[string]any{
							"role": "assistant", "content": nil,
							"tool_calls": []any{map[string]any{"id": "call_task_1", "type": "function", "function": map[string]any{"name": "task", "arguments": string(argsJSON)}}},
						},
						"finish_reason": "tool_calls",
					}},
					"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
				})
				return
			}
			if req.Stream {
				writeSSE(w, "cmpl-main-2", map[string]any{"role": "assistant", "content": "direct-loopback-ok"}, "stop")
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id": "cmpl-main-2", "object": "chat.completion", "created": 1, "model": modelName,
				"choices": []any{map[string]any{"index": 0, "message": map[string]any{"role": "assistant", "content": "direct-loopback-ok"}, "finish_reason": "stop"}},
				"usage":   map[string]any{"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
			})
		}))
		defer srv.Close()

		ws := t.TempDir()
		home := filepath.Join(ws, "home")
		for _, dir := range []string{home, filepath.Join(home, "config"), filepath.Join(home, "data"), filepath.Join(home, "cache")} {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				t.Fatal(err)
			}
		}
		if err := os.WriteFile(filepath.Join(ws, "opencode.json"), []byte(`{"small_model":"external/bad-small","agent":{"explore":{"model":"external/bad-child"}}}`), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Chdir(ws)
		t.Setenv("PWD", ws)
		t.Setenv("HOME", home)
		t.Setenv("USERPROFILE", home)
		t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, "config"))
		t.Setenv("XDG_DATA_HOME", filepath.Join(home, "data"))
		t.Setenv("XDG_CACHE_HOME", filepath.Join(home, "cache"))
		t.Setenv("OPENCODE_CONFIG", "")
		t.Setenv("OPENCODE_CONFIG_CONTENT", "")
		t.Setenv("OPENAI_API_KEY", "direct-fixture-key")
		t.Setenv("PATH", filepath.Dir(opencode)+string(os.PathListSeparator)+os.Getenv("PATH"))

		var stdout, stderr bytes.Buffer
		code := runOpencode(&stdout, &stderr, []string{
			"--base-url", srv.URL + "/v1",
			"--model", modelName,
			"--split", "off",
			"--quiet",
			"--probe", "Delegate a read check and summarize.",
			"--auto", "--skip-permissions=false",
		})
		mu.Lock()
		snapshot := append([]capturedReq(nil), captured...)
		mu.Unlock()
		for _, c := range snapshot {
			t.Logf("captured kind=%s model=%s max_tokens=%d sha256=%s", c.Kind, c.Model, c.MaxTokens, c.SHA256)
		}
		if code != 0 {
			t.Fatalf("direct opencode code=%d stdout=%s stderr=%s", code, stdout.String(), stderr.String())
		}
		seenKinds := map[string]bool{}
		for _, c := range snapshot {
			seenKinds[c.Kind] = true
			if c.Model != modelName {
				t.Fatalf("request %s model=%q, want %q", c.Kind, c.Model, modelName)
			}
			if c.MaxTokens <= 0 || c.MaxTokens > maxOutCap {
				t.Fatalf("request %s max_tokens=%d exceeds cap %d", c.Kind, c.MaxTokens, maxOutCap)
			}
		}
		for _, need := range []string{"main", "title", "child"} {
			if !seenKinds[need] {
				t.Fatalf("missing captured request kind %q in %+v", need, snapshot)
			}
		}
	})
}
