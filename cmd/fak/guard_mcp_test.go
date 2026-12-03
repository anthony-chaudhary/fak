package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

func TestGuardMCPRegistrationInstallsClaudeConfig(t *testing.T) {
	dir := t.TempDir()
	command, install, err := installGuardMCPRegistrationAt(
		[]string{"claude", "-p", "hello"},
		"http://127.0.0.1:4567",
		dir,
	)
	if err != nil {
		t.Fatalf("install mcp registration: %v", err)
	}
	if !install.Applied {
		t.Fatalf("mcp registration not applied: %+v", install)
	}
	if got, want := install.URL, "http://127.0.0.1:4567/mcp"; got != want {
		t.Fatalf("install.URL = %q, want %q", got, want)
	}
	if got, want := command[1], "--mcp-config"; got != want {
		t.Fatalf("command missing --mcp-config flag: %v", command)
	}
	if got, want := command[2], install.ConfigPath; got != want {
		t.Fatalf("mcp config path = %q, want %q", got, want)
	}
	if got, want := strings.Join(command[3:], "\x00"), strings.Join([]string{"-p", "hello"}, "\x00"); got != want {
		t.Fatalf("user args changed or --mcp-config was appended after prompt args: %v", command)
	}

	data, err := os.ReadFile(install.ConfigPath)
	if err != nil {
		t.Fatalf("read mcp config: %v", err)
	}
	var cfg guardMCPClientConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatalf("unmarshal mcp config: %v\n%s", err, data)
	}
	fak, ok := cfg.MCPServers["fak"]
	if !ok {
		t.Fatalf("mcp config missing fak server: %+v", cfg)
	}
	if fak.Type != "http" || fak.URL != "http://127.0.0.1:4567/mcp" {
		t.Fatalf("fak server = %+v, want http server at .../mcp", fak)
	}
}

func TestGuardMCPConfigKeepsLaunchAndGatewayCredentialsSeparate(t *testing.T) {
	dir := t.TempDir()
	_, install, err := installGuardMCPRegistrationAtWithAuth(
		[]string{"claude"}, "http://127.0.0.1:4567", dir,
		" session-token ", " gateway-token ",
	)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(install.ConfigPath)
	if err != nil {
		t.Fatal(err)
	}
	var cfg guardMCPClientConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	headers := cfg.MCPServers[guardMCPServerName].Headers
	if got := headers[guardMCPSessionHeader]; got != "Bearer session-token" {
		t.Fatalf("launch provenance header = %q", got)
	}
	if got := headers["Authorization"]; got != "Bearer gateway-token" {
		t.Fatalf("gateway authorization header = %q", got)
	}
}

func TestGuardMCPRegistrationSkipsOffAndNonClaude(t *testing.T) {
	for _, tc := range []struct {
		name    string
		enabled bool
		command []string
	}{
		{name: "off", enabled: false, command: []string{"claude"}},
		{name: "off-fak", enabled: false, command: []string{"fak", "agent"}},
		{name: "non-claude", enabled: true, command: []string{"codex"}},
		{name: "empty", enabled: true, command: nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := filepath.Join(t.TempDir(), "unused")
			command, install, err := func() ([]string, guardMCPInstall, error) {
				if !tc.enabled {
					return installGuardMCPRegistration(tc.command, false, "http://127.0.0.1:4567")
				}
				return installGuardMCPRegistrationAt(tc.command, "http://127.0.0.1:4567", dir)
			}()
			if err != nil {
				t.Fatalf("install mcp registration: %v", err)
			}
			if install.Applied {
				t.Fatalf("mcp registration applied unexpectedly: %+v", install)
			}
			if strings.Join(command, "\x00") != strings.Join(tc.command, "\x00") {
				t.Fatalf("command changed: %v -> %v", tc.command, command)
			}
		})
	}
}

func TestGuardMCPURLFromGatewayBase(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"http://127.0.0.1:4567", "http://127.0.0.1:4567/mcp"},
		{"http://127.0.0.1:4567/", "http://127.0.0.1:4567/mcp"},
	} {
		if got := guardMCPURLFromGatewayBase(tc.in); got != tc.want {
			t.Fatalf("guardMCPURLFromGatewayBase(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

// TestGuardMCPRegistrationReachesLiveGatewayMCPEndpoint is the #1499 render witness:
// a real *gateway.Server, served exactly as cmdGuard serves it (Handler() behind an
// httptest listener standing in for the loopback listener guard.go binds), answers
// tools/list over the SAME /mcp endpoint the written --mcp-config file points at —
// proving the wired-up config reaches the live runtime self-query/memory surface,
// not just a config file with the right shape.
func TestGuardMCPRegistrationReachesLiveGatewayMCPEndpoint(t *testing.T) {
	const (
		bearer     = "guard-launch-secret"
		gatewayKey = "guard-gateway-secret"
	)
	srv, err := gateway.New(gateway.Config{
		EngineID:         "inkernel",
		Model:            "guard-mcp-test",
		Invalidation:     "global",
		Logf:             func(string, ...any) {},
		MCPSessionBearer: bearer,
		RequireKey:       gatewayKey,
	})
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	httpSrv := httptest.NewServer(srv.Handler())
	defer httpSrv.Close()

	dir := t.TempDir()
	_, install, err := installGuardMCPRegistrationAtWithAuth([]string{"claude"}, httpSrv.URL, dir, bearer, gatewayKey)
	if err != nil {
		t.Fatalf("install mcp registration: %v", err)
	}
	if !install.Applied {
		t.Fatalf("mcp registration not applied: %+v", install)
	}
	configBytes, err := os.ReadFile(install.ConfigPath)
	if err != nil {
		t.Fatal(err)
	}
	var config guardMCPClientConfig
	if err := json.Unmarshal(configBytes, &config); err != nil {
		t.Fatal(err)
	}
	authHeaders := config.MCPServers[guardMCPServerName].Headers

	body := []byte(`{"jsonrpc":"2.0","id":1,"method":"tools/list"}`)
	req, err := http.NewRequest(http.MethodPost, install.URL, bytes.NewReader(body))
	if err != nil {
		t.Fatalf("build request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	for key, value := range authHeaders {
		req.Header.Set(key, value)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST %s: %v", install.URL, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}

	var rpc struct {
		Result struct {
			Tools []struct {
				Name        string          `json:"name"`
				InputSchema json.RawMessage `json:"inputSchema"`
			} `json:"tools"`
		} `json:"result"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&rpc); err != nil {
		t.Fatalf("decode tools/list response: %v", err)
	}
	names := map[string]bool{}
	for _, tool := range rpc.Result.Tools {
		names[tool.Name] = true
		if bytes.Contains(tool.InputSchema, []byte(`"$schema"`)) || bytes.Contains(tool.InputSchema, []byte(`"additionalProperties"`)) {
			t.Fatalf("tools/list tool %q inputSchema unexpectedly contains $schema or additionalProperties: %s", tool.Name, tool.InputSchema)
		}
	}
	for _, want := range []string{"fak_adjudicate", "fak_read", "fak_tools_search"} {
		if !names[want] {
			t.Fatalf("tools/list at %s missing %s: got %+v", install.URL, want, names)
		}
	}
}

func TestGuardMCPNormalExitRemovesPlaintextCredentialConfig(t *testing.T) {
	root := t.TempDir()
	helperSource := filepath.Join(root, "helper.go")
	helperBinary := filepath.Join(root, "fak-agent")
	if runtime.GOOS == "windows" {
		helperBinary += ".exe"
	}
	const helper = `package main
import ("encoding/json"; "os")
func main() {
	p := os.Getenv("FAK_MCP_CONFIG")
	b, err := os.ReadFile(p); if err != nil { panic(err) }
	out, _ := json.Marshal(map[string]string{"path": p, "body": string(b)})
	if err := os.WriteFile(os.Getenv("FAK_MCP_CAPTURE"), out, 0600); err != nil { panic(err) }
}`
	if err := os.WriteFile(helperSource, []byte(helper), 0o600); err != nil {
		t.Fatal(err)
	}
	build := exec.Command("go", "build", "-o", helperBinary, helperSource)
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build child: %v\n%s", err, out)
	}

	capture := filepath.Join(root, "capture.json")
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	child := exec.CommandContext(ctx, os.Args[0], "guard")
	child.Env = append(os.Environ(),
		guardE2EHelperEnv+"=--quiet --provider anthropic --api-key-env FAK_TEST_MCP_UPSTREAM --require-key-env FAK_TEST_MCP_GATEWAY --audit off -- "+helperBinary,
		"FAK_TEST_MCP_UPSTREAM=upstream-test-only",
		"FAK_TEST_MCP_GATEWAY=gateway-test-only",
		"FAK_MCP_CAPTURE="+capture,
		"FAK_FLEET_BUS="+filepath.Join(root, "fleet-bus"),
		"FAK_SESSION_REGISTRY="+filepath.Join(root, "sessions.jsonl"),
		"FAK_HEADLESS=1", "TMP="+root, "TEMP="+root,
	)
	if out, err := child.CombinedOutput(); err != nil {
		t.Fatalf("guard process: %v\n%s", err, out)
	}
	if ctx.Err() != nil {
		t.Fatal(ctx.Err())
	}
	data, err := os.ReadFile(capture)
	if err != nil {
		t.Fatal(err)
	}
	var observed map[string]string
	if err := json.Unmarshal(data, &observed); err != nil {
		t.Fatal(err)
	}
	var config guardMCPClientConfig
	if err := json.Unmarshal([]byte(observed["body"]), &config); err != nil {
		t.Fatalf("child observed invalid MCP config: %v: %s", err, observed["body"])
	}
	headers := config.MCPServers[guardMCPServerName].Headers
	if got := headers["Authorization"]; got != "Bearer gateway-test-only" {
		t.Fatalf("child gateway credential = %q", got)
	}
	launch := strings.TrimPrefix(headers[guardMCPSessionHeader], "Bearer ")
	if launch == "" || launch == headers[guardMCPSessionHeader] || launch == "gateway-test-only" {
		t.Fatalf("child launch credential was not independently minted: %q", headers[guardMCPSessionHeader])
	}
	if _, err := os.Stat(observed["path"]); !os.IsNotExist(err) {
		t.Fatalf("credential config survived normal child exit: path=%q err=%v", observed["path"], err)
	}
}

func TestGuardMCPRegistrationInstallsFakConfig(t *testing.T) {
	origEnv := os.Getenv("FAK_MCP_CONFIG")
	defer os.Setenv("FAK_MCP_CONFIG", origEnv)

	dir := t.TempDir()
	command, install, err := installGuardMCPRegistrationAt(
		[]string{"fak", "agent", "--task", "hello"},
		"http://127.0.0.1:4567",
		dir,
	)
	if err != nil {
		t.Fatalf("install mcp registration: %v", err)
	}
	if !install.Applied {
		t.Fatalf("mcp registration not applied: %+v", install)
	}
	if !install.IsFak {
		t.Fatalf("expected install.IsFak to be true: %+v", install)
	}
	if got, want := install.Harness, "fak"; got != want {
		t.Fatalf("install.Harness = %q, want %q", got, want)
	}
	if got, want := install.URL, "http://127.0.0.1:4567/mcp"; got != want {
		t.Fatalf("install.URL = %q, want %q", got, want)
	}
	// Verify insertion after "agent" for ["fak", "agent", ...]
	if got, want := strings.Join(command[:4], " "), "fak agent --mcp-config "+install.ConfigPath; got != want {
		t.Fatalf("command prefix = %q, want %q", got, want)
	}
	if got, want := strings.Join(command[4:], " "), "--task hello"; got != want {
		t.Fatalf("command remaining args = %q, want %q", got, want)
	}
	// Verify FAK_MCP_CONFIG env var was set
	if got, want := os.Getenv("FAK_MCP_CONFIG"), install.ConfigPath; got != want {
		t.Fatalf("FAK_MCP_CONFIG = %q, want %q", got, want)
	}

	// Verify written config JSON
	data, err := os.ReadFile(install.ConfigPath)
	if err != nil {
		t.Fatalf("read mcp config: %v", err)
	}
	var cfg guardMCPClientConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatalf("unmarshal mcp config: %v\n%s", err, data)
	}
	fak, ok := cfg.MCPServers["fak"]
	if !ok {
		t.Fatalf("mcp config missing fak server: %+v", cfg)
	}
	if fak.Type != "http" || fak.URL != "http://127.0.0.1:4567/mcp" {
		t.Fatalf("fak server = %+v, want http server at .../mcp", fak)
	}

	// Test fak-agent variant
	cmdFakAgent, install2, err := installGuardMCPRegistrationAt(
		[]string{"fak-agent", "--task", "hello"},
		"http://127.0.0.1:4567",
		t.TempDir(),
	)
	if err != nil {
		t.Fatalf("install fak-agent: %v", err)
	}
	if !install2.Applied || !install2.IsFak || install2.Harness != "fak-agent" {
		t.Fatalf("unexpected install2: %+v", install2)
	}
	if got, want := strings.Join(cmdFakAgent[:3], " "), "fak-agent --mcp-config "+install2.ConfigPath; got != want {
		t.Fatalf("fak-agent prefix = %q, want %q", got, want)
	}

	// Test bare fak variant
	cmdBareFak, install3, err := installGuardMCPRegistrationAt(
		[]string{"fak", "--offline"},
		"http://127.0.0.1:4567",
		t.TempDir(),
	)
	if err != nil {
		t.Fatalf("install bare fak: %v", err)
	}
	if !install3.Applied || !install3.IsFak {
		t.Fatalf("unexpected install3: %+v", install3)
	}
	if got, want := strings.Join(cmdBareFak[:3], " "), "fak --mcp-config "+install3.ConfigPath; got != want {
		t.Fatalf("bare fak prefix = %q, want %q", got, want)
	}

	// Test absolute path to fak with agent subcommand
	cmdAbsFak, install4, err := installGuardMCPRegistrationAt(
		[]string{"/usr/local/bin/fak", "agent", "--task", "work"},
		"http://127.0.0.1:4567",
		t.TempDir(),
	)
	if err != nil {
		t.Fatalf("install abs fak: %v", err)
	}
	if got, want := strings.Join(cmdAbsFak[:4], " "), "/usr/local/bin/fak agent --mcp-config "+install4.ConfigPath; got != want {
		t.Fatalf("abs fak prefix = %q, want %q", got, want)
	}
}

func TestGuardMCPIsFakCommand(t *testing.T) {
	for _, tc := range []struct {
		cmd  []string
		want bool
	}{
		{[]string{"fak"}, true},
		{[]string{"fak", "agent"}, true},
		{[]string{"fak-agent"}, true},
		{[]string{"fak-agent", "-task", "hi"}, true},
		{[]string{"/usr/local/bin/fak", "agent"}, true},
		{[]string{`C:\bin\fak.exe`}, true},
		{[]string{`C:\bin\fak-agent.cmd`}, true},
		{[]string{"FAK", "agent"}, true},
		{[]string{"claude"}, false},
		{[]string{"claude-code"}, false},
		{[]string{"codex"}, false},
		{[]string{"opencode"}, false},
		{nil, false},
		{[]string{}, false},
	} {
		if got := guardIsFakCommand(tc.cmd); got != tc.want {
			t.Errorf("guardIsFakCommand(%v) = %v, want %v", tc.cmd, got, tc.want)
		}
	}
}

func TestGuardMCPNoteMentionsHarness(t *testing.T) {
	var buf bytes.Buffer
	printGuardMCPNote(&buf, guardMCPInstall{
		Applied:    true,
		ConfigPath: "/tmp/mcp.json",
		URL:        "http://127.0.0.1:4567/mcp",
		IsFak:      true,
		Harness:    "fak",
	})
	out := buf.String()
	if !strings.Contains(out, "fak MCP self-query surface registered") {
		t.Errorf("note missing fak label: %q", out)
	}
	if !strings.Contains(out, "FAK_MCP_CONFIG") {
		t.Errorf("note missing FAK_MCP_CONFIG: %q", out)
	}

	buf.Reset()
	printGuardMCPNote(&buf, guardMCPInstall{
		Applied:    true,
		ConfigPath: "/tmp/mcp.json",
		URL:        "http://127.0.0.1:4567/mcp",
		IsFak:      true,
		Harness:    "fak-agent",
	})
	out = buf.String()
	if !strings.Contains(out, "fak-agent MCP self-query surface registered") {
		t.Errorf("note missing fak-agent label: %q", out)
	}

	buf.Reset()
	printGuardMCPNote(&buf, guardMCPInstall{
		Applied:    true,
		ConfigPath: "/tmp/mcp.json",
		URL:        "http://127.0.0.1:4567/mcp",
		IsFak:      false,
	})
	out = buf.String()
	if !strings.Contains(out, "Claude MCP self-query surface registered") {
		t.Errorf("note missing Claude label: %q", out)
	}
}

func TestGuardMCPAgentFlag(t *testing.T) {
	orig := os.Getenv("FAK_MCP_CONFIG")
	defer os.Setenv("FAK_MCP_CONFIG", orig)

	// Case 1: default without env var
	_ = os.Unsetenv("FAK_MCP_CONFIG")
	fs, af := newAgentFlagSet()
	if err := fs.Parse([]string{}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if *af.mcpConfig != "" {
		t.Errorf("default mcpConfig = %q, want empty", *af.mcpConfig)
	}

	// Case 2: default with env var
	_ = os.Setenv("FAK_MCP_CONFIG", "/env/path/mcp.json")
	fs2, af2 := newAgentFlagSet()
	if err := fs2.Parse([]string{}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if *af2.mcpConfig != "/env/path/mcp.json" {
		t.Errorf("env mcpConfig = %q, want /env/path/mcp.json", *af2.mcpConfig)
	}

	// Case 3: flag overrides env var
	fs3, af3 := newAgentFlagSet()
	if err := fs3.Parse([]string{"--mcp-config", "/cli/path/mcp.json"}); err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if *af3.mcpConfig != "/cli/path/mcp.json" {
		t.Errorf("flag mcpConfig = %q, want /cli/path/mcp.json", *af3.mcpConfig)
	}
}
