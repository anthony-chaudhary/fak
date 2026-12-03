package main

import (
	"flag"
	"os"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

func TestLiveIntegrityDefaultsAdvisoryAndAllowsOffOptOut(t *testing.T) {
	// serve flagset
	sfs, sf := newServeFlagSet()
	if err := sfs.Parse(nil); err != nil {
		t.Fatalf("serve parse default: %v", err)
	}
	if *sf.liveIntegrity != string(gateway.LiveIntegrityAdvisory) {
		t.Fatalf("serve default --live-integrity = %q, want %q", *sf.liveIntegrity, gateway.LiveIntegrityAdvisory)
	}
	mode, err := gateway.ParseLiveIntegrityMode(*sf.liveIntegrity)
	if err != nil || mode != gateway.LiveIntegrityAdvisory {
		t.Fatalf("serve default parsed mode = (%q, %v), want %q", mode, err, gateway.LiveIntegrityAdvisory)
	}

	sfsOff, sfOff := newServeFlagSet()
	if err := sfsOff.Parse([]string{"--live-integrity", "off"}); err != nil {
		t.Fatalf("serve parse off: %v", err)
	}
	modeOff, err := gateway.ParseLiveIntegrityMode(*sfOff.liveIntegrity)
	if err != nil || modeOff != gateway.LiveIntegrityOff {
		t.Fatalf("serve --live-integrity off = (%q, %v), want %q", modeOff, err, gateway.LiveIntegrityOff)
	}

	// guard flagset
	gfs := flag.NewFlagSet("guard", flag.ContinueOnError)
	gf := defineManageFlags(gfs)
	if err := gfs.Parse(nil); err != nil {
		t.Fatalf("guard parse default: %v", err)
	}
	if *gf.liveIntegrity != string(gateway.LiveIntegrityAdvisory) {
		t.Fatalf("guard default --live-integrity = %q, want %q", *gf.liveIntegrity, gateway.LiveIntegrityAdvisory)
	}
	gMode, err := gateway.ParseLiveIntegrityMode(*gf.liveIntegrity)
	if err != nil || gMode != gateway.LiveIntegrityAdvisory {
		t.Fatalf("guard default parsed mode = (%q, %v), want %q", gMode, err, gateway.LiveIntegrityAdvisory)
	}

	gfsOff := flag.NewFlagSet("guard", flag.ContinueOnError)
	gfOff := defineManageFlags(gfsOff)
	if err := gfsOff.Parse([]string{"--live-integrity", "off"}); err != nil {
		t.Fatalf("guard parse off: %v", err)
	}
	gModeOff, err := gateway.ParseLiveIntegrityMode(*gfOff.liveIntegrity)
	if err != nil || gModeOff != gateway.LiveIntegrityOff {
		t.Fatalf("guard --live-integrity off = (%q, %v), want %q", gModeOff, err, gateway.LiveIntegrityOff)
	}
}

func TestLiveIntegritySourceWiredInServeAndGuard(t *testing.T) {
	for _, rel := range []string{"serve_gateway.go", "guard_manage_stages.go"} {
		src, err := os.ReadFile(rel)
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		if !strings.Contains(string(src), "LiveIntegrityMode:") {
			t.Fatalf("%s must wire LiveIntegrityMode into gateway.New(gateway.Config{...})", rel)
		}
	}
}
