package main

import "testing"

func TestLoadInkling2FromWeightKeeperBadSocketFallsBack(t *testing.T) {
	if _, _, err := loadInkling2FromWeightKeeper("/nonexistent/fak-wk-test.sock", "", nil); err == nil {
		t.Fatal("expected error for missing weight-keeper socket")
	}
}

func TestLoadModelFromWeightKeeperBadSocketFallsBack(t *testing.T) {
	if _, _, err := LoadModelFromWeightKeeper("/nonexistent/fak-wk-generic-test.sock", "", nil); err == nil {
		t.Fatal("expected error for missing generic weight-keeper socket")
	}
}
