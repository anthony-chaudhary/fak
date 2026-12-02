package main

import (
	"errors"
	"os"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/processlock"
)

func TestUpServiceMarkerMutationLock(t *testing.T) {
	t.Run("marker mutation reports lock contention", func(t *testing.T) {
		f := newFakeUpLaunchdRunning(fakeUpServicePlistArgs)
		stateDir := t.TempDir()
		deps := f.deps(t, stateDir)
		release, err := processlock.Try(stateDir, "com.fak.up.dev-off.lock")
		if err != nil {
			t.Fatal(err)
		}
		defer release()
		marker := &upDevOffMarker{Schema: upDevOffMarkerSchema, Label: "com.fak.up", Since: f.now, Token: "contended", CreatedBy: "fak up off"}
		if err := writeUpDevOffMarker(marker, deps); !errors.Is(err, processlock.ErrBusy) {
			t.Fatalf("contended marker write = %v, want processlock.ErrBusy", err)
		}
	})

	t.Run("cleared marker cannot be resurrected by waker pid update", func(t *testing.T) {
		f := newFakeUpLaunchdRunning(fakeUpServicePlistArgs)
		deps := f.deps(t, t.TempDir())
		marker := &upDevOffMarker{Schema: upDevOffMarkerSchema, Label: "com.fak.up", Since: f.now, Token: "old-off", CreatedBy: "fak up off"}
		if err := writeUpDevOffMarker(marker, deps); err != nil {
			t.Fatal(err)
		}
		if _, removed, err := removeUpDevOffMarkerIfToken(marker.Label, marker.Token, deps); err != nil || !removed {
			t.Fatalf("conditional clear removed=%v err=%v", removed, err)
		}
		replacement := *marker
		replacement.WakerPID = 4242
		if updated, err := updateUpDevOffMarkerIfToken(marker.Label, marker.Token, &replacement, deps); err != nil || updated {
			t.Fatalf("post-clear update updated=%v err=%v", updated, err)
		}
		if _, err := readUpDevOffMarker(marker.Label, deps); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("waker update resurrected marker: %v", err)
		}
	})
}
