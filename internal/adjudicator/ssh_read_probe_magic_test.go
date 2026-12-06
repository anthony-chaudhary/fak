package adjudicator

import (
	"runtime"
	"strings"
	"testing"
)

func TestSSHReadProbeNamedBounds(t *testing.T) {
	sshBin := "/usr/bin/ssh"
	if runtime.GOOS == "windows" {
		sshBin = "C:/Windows/System32/OpenSSH/ssh.exe"
	}
	baseFlags := strings.Join([]string{
		sshBin,
		"-F", "none", "-T", "-a", "-x",
		"-o", "BatchMode=yes",
		"-o", "StrictHostKeyChecking=yes",
		"-o", "UpdateHostKeys=no",
		"-o", "CheckHostIP=no",
		"-o", "ClearAllForwardings=yes",
		"-o", "PermitLocalCommand=no",
		"-o", "ProxyCommand=none",
		"-o", "ProxyJump=none",
		"-o", "ControlMaster=no",
		"-o", "ControlPath=none",
		"-o", "AddKeysToAgent=no",
		"-o", "ConnectTimeout=" + sshProbeConnectTimeoutSeconds,
	}, " ")

	maxUser := strings.Repeat("u", sshProbeMaxUserBytes)
	maxLabel := strings.Repeat("a", dnsMaxLabelBytes)
	validDest := maxUser + "@" + maxLabel + ".example.com"
	if !PositiveSSHReadProbe(baseFlags + " " + validDest + " /bin/hostname") {
		t.Fatalf("expected valid max-user/max-label probe to pass")
	}

	overUser := strings.Repeat("u", sshProbeMaxUserBytes+1) + "@example.com"
	if PositiveSSHReadProbe(baseFlags + " " + overUser + " /bin/hostname") {
		t.Fatalf("expected user > %d bytes to fail", sshProbeMaxUserBytes)
	}

	overLabel := "ops@" + strings.Repeat("a", dnsMaxLabelBytes+1) + ".com"
	if PositiveSSHReadProbe(baseFlags + " " + overLabel + " /bin/hostname") {
		t.Fatalf("expected DNS label > %d bytes to fail", dnsMaxLabelBytes)
	}

	parts := []string{strings.Repeat("a", 60), strings.Repeat("b", 60), strings.Repeat("c", 60), strings.Repeat("d", 60), "abcdefghi"}
	host253 := strings.Join(parts, ".")
	if len(host253) != dnsMaxNameBytes {
		t.Fatalf("test setup host len = %d, want %d", len(host253), dnsMaxNameBytes)
	}
	if !sshReadProbeDestination("ops@" + host253) {
		t.Fatalf("expected %d-byte DNS host to pass", dnsMaxNameBytes)
	}
	if sshReadProbeDestination("ops@" + host253 + "x") {
		t.Fatalf("expected >%d-byte DNS host to fail", dnsMaxNameBytes)
	}

	overCmd := strings.Repeat("a", sshProbeMaxCommandBytes+1)
	if PositiveSSHReadProbe(overCmd) {
		t.Fatalf("expected command > %d bytes to fail", sshProbeMaxCommandBytes)
	}
	if PositiveSSHReadProbe(baseFlags + " ops@example.com\x1f /bin/hostname") {
		t.Fatalf("expected control char < 0x20 to fail")
	}
	if PositiveSSHReadProbe(baseFlags + " ops@example.com\x7f /bin/hostname") {
		t.Fatalf("expected DEL char > 0x7e to fail")
	}
}
