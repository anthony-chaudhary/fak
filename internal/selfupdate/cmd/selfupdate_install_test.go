package selfupdatecmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/selfinstall"
)

func TestSelfUpdateIdentityRecoveryCLI(t *testing.T) {
	const helper = "FAK_TEST_IDENTITY_RECOVERY_HELPER"
	if mode := os.Getenv(helper); mode != "" {
		target := os.Getenv("FAK_TEST_IDENTITY_RECOVERY_TARGET")
		switch mode {
		case "recover":
			Run([]string{"--recover-identity", "--target", target, "--json"})
		case "recover-conflict":
			Run([]string{"--recover-identity", "--target", target, "--force", "--json"})
		case "preflight":
			Run([]string{"--force", "--root", filepath.Join(os.TempDir(), "missing-self-update-repo"), "--target", target, "--json"})
		case "pinned-first":
			Run([]string{"--force", "--pinned-bin", target, "--root", filepath.Join(os.TempDir(), "missing-self-update-repo"), "--target", target, "--json"})
		}
		os.Exit(0)
	}

	dir := t.TempDir()
	target := filepath.Join(dir, "fak")
	targetBody := []byte("installed target bytes")
	if err := os.WriteFile(target, targetBody, 0o755); err != nil {
		t.Fatal(err)
	}
	sidecar := selfinstall.IdentityStatePath(target)
	malformed := []byte(`{"schema":"fak.selfinstall.identity/v1","metadata_generation":1,"selected_source_commit":"abc123","build_input_digest":"sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","artifact_digest":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","app_version":"1.0.0","current_artifact_digest":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","slots":[{"id":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","path":"fak","artifact_source_commit":"dddddddddddddddddddddddddddddddddddddddd","artifact_digest":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","artifact_size":22,"app_version":"1.0.0"}]}`)
	writeMalformed := func() {
		t.Helper()
		if err := os.WriteFile(sidecar, malformed, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	run := func(mode string) ([]byte, []byte, error) {
		t.Helper()
		cmd := exec.Command(os.Args[0], "-test.run=^TestSelfUpdateIdentityRecoveryCLI$")
		cmd.Env = append(os.Environ(), helper+"="+mode, "FAK_TEST_IDENTITY_RECOVERY_TARGET="+target, "FAK_SELF_UPDATE_INSTALLER=native")
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		err := cmd.Run()
		return stdout.Bytes(), stderr.Bytes(), err
	}

	writeMalformed()
	var exitErr *exec.ExitError
	stdout, stderr, err := run("recover-conflict")
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 2 {
		t.Fatalf("conflicting recovery helper exit = %v, want 2: %s", err, stderr)
	}
	if got, err := os.ReadFile(sidecar); err != nil || !bytes.Equal(got, malformed) {
		t.Fatalf("conflicting recovery changed sidecar = %q, %v", got, err)
	}

	exitErr = nil
	stdout, stderr, err = run("pinned-first")
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 2 || !bytes.Contains(stderr, []byte("PIN_SKEW")) {
		t.Fatalf("pinned provenance helper exit = %v, want PIN_SKEW/2: %s", err, stderr)
	}
	if bytes.Contains(stdout, []byte("gate_failed")) {
		t.Fatalf("identity preflight ran before pinned provenance: %s", stdout)
	}

	exitErr = nil
	stdout, stderr, err = run("preflight")
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 1 {
		t.Fatalf("malformed preflight helper exit = %v, want 1: %s", err, stderr)
	}
	var gate selfUpdateReceipt
	if err := json.Unmarshal(stdout, &gate); err != nil {
		t.Fatalf("decode gate receipt: %v: %q", err, stdout)
	}
	if gate.Status != "gate_failed" || gate.Attempted != 0 || gate.Changed != 0 {
		t.Fatalf("malformed preflight receipt = %+v", gate)
	}

	stdout, stderr, err = run("recover")
	if err != nil {
		t.Fatalf("identity recovery helper: %v: %s", err, stderr)
	}
	var receipt struct {
		Outcome       string `json:"outcome"`
		Target        string `json:"target"`
		Sidecar       string `json:"sidecar"`
		TargetSHA256  string `json:"target_sha256"`
		SidecarSHA256 string `json:"sidecar_sha256"`
	}
	if err := json.Unmarshal(stdout, &receipt); err != nil {
		t.Fatalf("decode recovery receipt: %v: %q", err, stdout)
	}
	targetSum := sha256.Sum256(targetBody)
	sidecarSum := sha256.Sum256(malformed)
	if receipt.Outcome != "quarantined" || receipt.Target != target || receipt.Sidecar != sidecar ||
		receipt.TargetSHA256 != hex.EncodeToString(targetSum[:]) || receipt.SidecarSHA256 != hex.EncodeToString(sidecarSum[:]) {
		t.Fatalf("identity recovery receipt = %+v", receipt)
	}
	if got, err := os.ReadFile(target); err != nil || !bytes.Equal(got, targetBody) {
		t.Fatalf("target changed = %q, %v", got, err)
	}

	exitErr = nil
	stdout, stderr, err = run("preflight")
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 1 {
		t.Fatalf("post-recovery ordinary update exit = %v, want source failure 1: %s", err, stderr)
	}
	var next selfUpdateReceipt
	if err := json.Unmarshal(stdout, &next); err != nil {
		t.Fatalf("decode post-recovery receipt: %v: %q", err, stdout)
	}
	if next.Status != "prepare_failed" || bytes.Contains([]byte(next.Detail), []byte("identity")) {
		t.Fatalf("post-recovery ordinary update still failed identity preflight: %+v", next)
	}
}
