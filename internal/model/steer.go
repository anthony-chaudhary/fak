package model

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

type SteeringVector struct {
	Layer           int       `json:"layer"`
	Strength        float32   `json:"strength"`
	Vector          []float32 `json:"vector"`
	ConditionVector []float32 `json:"condition_vector,omitempty"`
	Threshold       float64   `json:"threshold,omitempty"`
	UseCAST         bool      `json:"use_cast,omitempty"`
}

type SteeringSet struct {
	Name    string           `json:"name"`
	Vectors []SteeringVector `json:"vectors"`
	byLayer map[int]*SteeringVector
}

func NewSteeringSet(name string, vectors []SteeringVector) (*SteeringSet, error) {
	s := &SteeringSet{
		Name:    name,
		Vectors: append([]SteeringVector(nil), vectors...),
		byLayer: make(map[int]*SteeringVector, len(vectors)),
	}
	for i := range s.Vectors {
		v := &s.Vectors[i]
		if len(v.Vector) == 0 {
			return nil, fmt.Errorf("steer: layer %d has empty vector", v.Layer)
		}
		if v.UseCAST && len(v.ConditionVector) != len(v.Vector) {
			return nil, fmt.Errorf("steer: layer %d condition_vector len %d != %d", v.Layer, len(v.ConditionVector), len(v.Vector))
		}
		s.byLayer[v.Layer] = v
	}
	return s, nil
}

func (s *SteeringSet) Active() bool {
	return s != nil && len(s.Vectors) > 0
}

func (s *SteeringSet) Apply(layer int, hidden []float32) bool {
	if s == nil || len(s.byLayer) == 0 {
		return false
	}
	v, ok := s.byLayer[layer]
	if !ok || len(v.Vector) != len(hidden) || v.Strength == 0 {
		return false
	}
	if v.UseCAST {
		if cosineSimilarityF32(hidden, v.ConditionVector) < v.Threshold {
			return false
		}
	}
	for i := range hidden {
		hidden[i] += v.Strength * v.Vector[i]
	}
	return true
}

func cosineSimilarityF32(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		fa, fb := float64(a[i]), float64(b[i])
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func SaveSteeringSet(path string, s *SteeringSet) error {
	if path == "" || s == nil {
		return fmt.Errorf("steer: path and set required")
	}
	raw, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, raw, 0o644)
}

func LoadSteeringSet(path string) (*SteeringSet, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var s SteeringSet
	if err := json.Unmarshal(raw, &s); err != nil {
		return nil, fmt.Errorf("steer: parse: %w", err)
	}
	return NewSteeringSet(s.Name, s.Vectors)
}
