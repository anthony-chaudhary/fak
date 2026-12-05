package model

import (
	"math"
	"path/filepath"
	"testing"
)

func TestCAASteeringAndCASTGating(t *testing.T) {
	set, err := NewSteeringSet("test-steer", []SteeringVector{
		{Layer: 0, Strength: 0.5, Vector: []float32{2, 0, 0}},
		{Layer: 1, Strength: 1.0, Vector: []float32{0, 1, 0}, ConditionVector: []float32{1, 0, 0}, Threshold: 0.8, UseCAST: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	h0 := []float32{1, 1, 1}
	if !set.Apply(0, h0) || math.Abs(float64(h0[0]-2.0)) > 1e-5 {
		t.Fatalf("unexpected CAA result: %v", h0)
	}
	h1Low := []float32{0, 1, 0}
	if set.Apply(1, h1Low) {
		t.Fatalf("expected CAST to gate off orthogonal activation")
	}
	h1High := []float32{1, 0, 0}
	if !set.Apply(1, h1High) || math.Abs(float64(h1High[1]-1.0)) > 1e-5 {
		t.Fatalf("expected CAST to apply above threshold: %v", h1High)
	}
	var nilSet *SteeringSet
	if nilSet.Apply(0, h0) {
		t.Fatalf("nil set must be no-op")
	}
	p := filepath.Join(t.TempDir(), "steer.json")
	if err := SaveSteeringSet(p, set); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadSteeringSet(p)
	if err != nil {
		t.Fatal(err)
	}
	if !loaded.Active() || len(loaded.Vectors) != 2 {
		t.Fatalf("unexpected loaded set: %+v", loaded)
	}
}
