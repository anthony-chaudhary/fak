package ggufload

import (
	"testing"
	"time"
)

func TestGGMLRecheckWave2ResidencyKeepAlive(t *testing.T) {
	t.Parallel()
	var s ResidencyKeepAliveState
	t0 := time.Unix(1000, 0)

	if s.ShouldKeepResident(t0) {
		t.Fatal("uninitialized residency state should not keep resident")
	}

	s.Refresh(t0)
	if !s.ShouldKeepResident(t0.Add(179 * time.Second)) {
		t.Fatal("expected resident within 180s keep-alive")
	}
	if s.ShouldKeepResident(t0.Add(181 * time.Second)) {
		t.Fatal("expected expired after 180s keep-alive")
	}
}
