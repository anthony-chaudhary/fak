package projectassets

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestSyncPiGrep(t *testing.T) {
	root := t.TempDir()
	if err := SyncPiGrep(root); err != nil {
		t.Fatalf("SyncPiGrep: %v", err)
	}
	if err := VerifyPiGrep(root); err != nil {
		t.Fatalf("VerifyPiGrep: %v", err)
	}
	dest := filepath.Join(root, filepath.FromSlash(PiGrepPath))
	got, err := os.ReadFile(dest)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != DefaultPiGrep {
		t.Fatalf("synced content differs from DefaultPiGrep")
	}

	if err := SyncPiGrep(root); err != nil {
		t.Fatalf("idempotent SyncPiGrep: %v", err)
	}

	custom := DefaultPiGrep + "\n// local customization\n"
	if err := os.WriteFile(dest, []byte(custom), 0644); err != nil {
		t.Fatal(err)
	}
	if err := SyncPiGrep(root); err != nil {
		t.Fatalf("anti-clobber SyncPiGrep: %v", err)
	}
	after, err := os.ReadFile(dest)
	if err != nil {
		t.Fatal(err)
	}
	if string(after) != custom {
		t.Fatalf("SyncPiGrep clobbered existing extension")
	}
	if err := VerifyPiGrep(root); !errors.Is(err, ErrPiPluginDrifted) {
		t.Fatalf("VerifyPiGrep = %v, want ErrPiPluginDrifted", err)
	}
}

func TestSyncPiGrepBuildAndDeclaredPlugin(t *testing.T) {
	root := fixture(t)
	if err := os.MkdirAll(filepath.Join(root, ".pi"), 0755); err != nil {
		t.Fatal(err)
	}
	if _, err := Build(root, true); err != nil {
		t.Fatalf("Build(write): %v", err)
	}
	if err := VerifyPiGrep(root); err != nil {
		t.Fatalf("VerifyPiGrep after Build(write): %v", err)
	}
	r := verifyDeclaredPlugin(root, PiGrepPath)
	if r.Status != pluginStatusOK {
		t.Fatalf("verifyDeclaredPlugin status = %q (%s), want ok", r.Status, r.Reason)
	}
	if err := os.WriteFile(filepath.Join(root, filepath.FromSlash(PiGrepPath)), []byte("// drifted\n"), 0644); err != nil {
		t.Fatal(err)
	}
	rDrifted := verifyDeclaredPlugin(root, PiGrepPath)
	if rDrifted.Status != pluginStatusDrifted {
		t.Fatalf("verifyDeclaredPlugin drifted status = %q, want drifted", rDrifted.Status)
	}
}

func TestPiGrepExtensionContract(t *testing.T) {
	required := []string{
		"findRipgrep",
		"rg.exe",
		`pi.on("tool_call"`,
		`"bash"`,
		`"powershell"`,
		"isRecursiveGrepSegment",
		"rewriteRecursiveGrepCommand",
		"--no-config",
		"--glob",
	}
	for _, pat := range required {
		if !strings.Contains(DefaultPiGrep, pat) {
			t.Errorf("DefaultPiGrep missing %q", pat)
		}
	}

	node, err := exec.LookPath("node")
	if err != nil {
		return
	}
	js := strings.NewReplacer(
		"export function findRipgrep(): string | null {", "export function findRipgrep() {",
		") as string[];", ");",
		"export function isRecursiveGrepSegment(seg: string): boolean {", "export function isRecursiveGrepSegment(seg) {",
		"export function rewriteRecursiveGrepCommand(command: string, rgBin: string | null): string | null {", "export function rewriteRecursiveGrepCommand(command, rgBin) {",
		"const rgArgs: string[] = [];", "const rgArgs = [];",
		"export default function fakGrepExtension(pi: any) {", "export default function fakGrepExtension(pi) {",
		"pi.on(\"tool_call\", async (event: any) => {", "pi.on(\"tool_call\", async (event) => {",
	).Replace(DefaultPiGrep)
	driver := `
import assert from "node:assert/strict";
const mod = await import("data:text/javascript;base64," + Buffer.from(process.env.PI_GREP_JS).toString("base64"));
assert.equal(mod.isRecursiveGrepSegment("grep -rn foo ."), true);
assert.equal(mod.isRecursiveGrepSegment("grep -R needle src/"), true);
assert.equal(mod.isRecursiveGrepSegment("grep --recursive needle ."), true);
assert.equal(mod.isRecursiveGrepSegment("grep -n foo bar.txt"), false);
assert.equal(mod.isRecursiveGrepSegment("cat a.txt | grep foo"), false);
assert.equal(mod.rewriteRecursiveGrepCommand("grep -n foo bar.txt", "/usr/bin/rg"), null);
assert.equal(mod.rewriteRecursiveGrepCommand("grep -rn --include=*.go needle .", "/usr/bin/rg"), "/usr/bin/rg --no-config -n --glob *.go needle .");
let handler;
mod.default({ on(ev, fn) { if (ev === "tool_call") handler = fn; } });
assert.equal(typeof handler, "function");
const evNon = { toolName: "bash", input: { command: "echo hi | grep hi" } };
await handler(evNon);
assert.equal(evNon.input.command, "echo hi | grep hi");
`
	cmd := exec.Command(node, "--input-type=module", "-e", driver)
	cmd.Env = append(os.Environ(), "PI_GREP_JS="+js)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("node behavioral check failed: %v\n%s", err, out)
	}
}
