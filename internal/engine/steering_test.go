package engine

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestSteeringRegistryHooks(t *testing.T) {
	var nilReg *SteeringRegistry
	h := []float32{1, 2}
	if nilReg.Active("default") || nilReg.ApplyResidual("default", 0, h) {
		t.Fatalf("nil registry must be inactive")
	}
	reg := NewSteeringRegistry()
	set, err := model.NewSteeringSet("caa", []model.SteeringVector{
		{Layer: 2, Strength: 0.25, Vector: []float32{4, 0}},
	})
	if err != nil {
		t.Fatal(err)
	}
	reg.Set("steered-lane", set)
	if !reg.Active("steered-lane") || reg.Active("stock") {
		t.Fatalf("lane isolation failed")
	}
	if !reg.ApplyResidual("steered-lane", 2, h) || h[0] != 2 {
		t.Fatalf("expected residual steering update, got %v", h)
	}
	if reg.ApplyResidual("stock", 2, h) {
		t.Fatalf("stock lane must remain untouched")
	}
}
