package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestOOMSafetyContract(t *testing.T) {
	if serveGGUFDeviceHeadroom != compute.DefaultDeviceHeadroomFraction {
		t.Fatalf("serveGGUFDeviceHeadroom = %v, want %v", serveGGUFDeviceHeadroom, compute.DefaultDeviceHeadroomFraction)
	}
	if serveGGUFHostHeadroom != compute.DefaultHostHeadroomFraction {
		t.Fatalf("serveGGUFHostHeadroom = %v, want %v", serveGGUFHostHeadroom, compute.DefaultHostHeadroomFraction)
	}
	if serveGGUFExpertParallelDeviceHeadroom != compute.DefaultDeviceHeadroomFraction {
		t.Fatalf("serveGGUFExpertParallelDeviceHeadroom = %v, want %v", serveGGUFExpertParallelDeviceHeadroom, compute.DefaultDeviceHeadroomFraction)
	}

	const giB = int64(1 << 30)
	if got, want := compute.BudgetAfterHeadroomFloor(4*giB, compute.DefaultDeviceHeadroomFraction, compute.DefaultDeviceHeadroomFloorBytes), 3*giB; got != want {
		t.Fatalf("4 GiB device floor budget = %d, want %d", got, want)
	}
	if got, want := compute.BudgetAfterHeadroomFloor(32*giB, compute.DefaultHostHeadroomFraction, compute.DefaultHostHeadroomFloorBytes), 16*giB; got != want {
		t.Fatalf("32 GiB host floor budget = %d, want %d", got, want)
	}

	docPath := filepath.Join("..", "..", "docs", "oom-as-memory-safety.md")
	if _, err := os.Stat(docPath); err != nil {
		t.Fatalf("expected OOM-as-memory-safety doctrine at %s: %v", docPath, err)
	}
}
