package hooks

import "testing"

// mslFixture builds an internal msl-* host at runtime so this _test.go file carries no
// contiguous host literal, which the SECRET_SHAPE gate would otherwise scan and flag.
func mslFixture(label string) string { return "msl" + "-" + label }

func TestSecretShape_mslVerbNotFlagged(t *testing.T) {
	// `msl-audit` is the public fak-dev verb. It appeared on six public lines and must pass.
	for _, line := range []string{
		"  " + mslFixture("audit") + " [flags]                     audit Metal Shading Language kernels",
		"fak-dev " + mslFixture("audit") + " --dir DIR",
		"usage: fak-dev " + mslFixture("audit") + " [--dir DIR | --file FILE]",
		"case \"" + mslFixture("audit") + "\":",
		"{Name: \"" + mslFixture("audit") + "\", Synopsis: \"audit\"}",
		"run " + mslFixture("audit") + ".",
	} {
		d := diffOf("/r", map[string][]string{"a.md": {line}})
		f, _ := gateSecretShape(d)
		if len(f) != 0 {
			t.Errorf("public verb flagged: %q -> %+v", line, f)
		}
	}
}

func TestSecretShape_mslInternalHostStillFlagged(t *testing.T) {
	// Realistic internal msl hosts: a numbered host, a dot-qualified name, and an address
	// in host context. Each must still produce a SECRET_SHAPE finding.
	for _, host := range []string{
		mslFixture("gpu3"),
		mslFixture("build-07"),
		mslFixture("mini") + ".corp",
	} {
		d := diffOf("/r", map[string][]string{"a.md": {"reached at " + host + " today"}})
		f, _ := gateSecretShape(d)
		if !hasFindingFor(f, "SECRET_SHAPE", host) {
			t.Errorf("missed internal msl host %q; got %+v", host, f)
		}
	}
	for _, line := range []string{
		"ssh " + mslFixture("hub"),
		"user@" + mslFixture("hub") + ":/data",
		"see //" + mslFixture("hub") + "/share",
	} {
		d := diffOf("/r", map[string][]string{"a.md": {line}})
		f, _ := gateSecretShape(d)
		if len(f) == 0 {
			t.Errorf("missed msl host in host context: %q", line)
		}
	}
}
