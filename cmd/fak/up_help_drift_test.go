package main

import (
	"bytes"
	"flag"
	"regexp"
	"strings"
	"testing"
)

// TestUpHelpListsEveryRegisteredFlag guards against printUpHelp drifting from
// the actual `up` flag set. The help string is hand-maintained, so a new flag
// added to runUp without a help line becomes undiscoverable to an operator
// configuring `fak up` (e.g. from launchd).
func TestUpHelpListsEveryRegisteredFlag(t *testing.T) {
	var buf bytes.Buffer
	printUpHelp(&buf)
	help := buf.String()

	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	registerUpFlags(fs)

	fs.VisitAll(func(f *flag.Flag) {
		if f.Name == "help" || f.Name == "h" {
			return
		}
		if !strings.Contains(help, "--"+f.Name) {
			t.Errorf("fak up --help omits registered flag --%s", f.Name)
		}
	})
}

// TestUpHelpDrift fails on any dispatch/usage mismatch for `fak up` and top-level
// verb flags: undocumented registered flags, stale flags in help text, or
// top-level verbs missing from help/usage.
func TestUpHelpDrift(t *testing.T) {
	var buf bytes.Buffer
	printUpHelp(&buf)
	help := buf.String()

	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	registerUpFlags(fs)

	registered := make(map[string]bool)
	fs.VisitAll(func(f *flag.Flag) {
		registered[f.Name] = true
		if f.Name == "help" || f.Name == "h" {
			return
		}
		if !strings.Contains(help, "--"+f.Name) {
			t.Errorf("fak up --help omits registered flag --%s", f.Name)
		}
	})

	// Restrict stale-flag scan to the Flags: section (before service subcommands).
	flagsSection := help
	if idx := strings.Index(flagsSection, "Flags:"); idx >= 0 {
		flagsSection = flagsSection[idx:]
	}
	if idx := strings.Index(flagsSection, "Service subcommands:"); idx >= 0 {
		flagsSection = flagsSection[:idx]
	}
	wrapperFlags := map[string]bool{
		"lock":              true,
		"bundle":            true,
		"bundle-verify-key": true,
		"policy":            true,
		"help":              true,
	}
	flagTokenRe := regexp.MustCompile(`--([a-z0-9][a-z0-9-]*)`)
	for _, line := range strings.Split(flagsSection, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "--") {
			continue
		}
		m := flagTokenRe.FindStringSubmatch(trimmed)
		if len(m) < 2 {
			continue
		}
		name := m[1]
		if !registered[name] && !wrapperFlags[name] {
			t.Errorf("fak up --help documents stale/unregistered flag --%s", name)
		}
	}

	// Verify serve flag registration matches serve help categories (no drift).
	serveFS, _ := newServeFlagSet()
	serveRegistered := make(map[string]bool)
	serveFS.VisitAll(func(f *flag.Flag) {
		serveRegistered[f.Name] = true
	})
	for _, cat := range serveHelpCategories {
		for _, f := range cat.flags {
			if !serveRegistered[f] {
				t.Errorf("serveHelpCategories[%s] lists unregistered flag --%s", cat.name, f)
			}
		}
	}

	// Verify every generated top-level verb has a non-empty summary and appears in usageVerbs.
	var verbsOut bytes.Buffer
	usageVerbs(&verbsOut)
	verbsText := verbsOut.String()
	for _, v := range generatedVerbIndex {
		if strings.TrimSpace(v.Synopsis) == "" {
			t.Errorf("top-level verb %q has empty synopsis", v.Name)
		}
		if !strings.Contains(verbsText, "fak "+v.Name) {
			t.Errorf("usageVerbs omits top-level verb %q", v.Name)
		}
	}
}
