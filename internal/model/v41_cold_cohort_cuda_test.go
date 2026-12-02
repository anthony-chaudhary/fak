//go:build cuda

package model

import (
	"math"
	"os"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// TestV41ColdCohortCUDA is the physical CUDA witness for the model primitive.
// It uses the same supported layered V4.1 fixture as prefix-snapshot CUDA
// qualification and compares the cohort to independent ordinary cold Prefill.
// fak-test:justify why=integration when=changed:internal/model/**
// fak-test:runtime slow est=60s lane=optin
func TestV41ColdCohortCUDA(t *testing.T) {
	if os.Getenv("FAK_CUDA_REQUIRE_DEVICE") != "1" {
		t.Skip("physical V4.1 cold-cohort witness requires FAK_CUDA_REQUIRE_DEVICE=1")
	}
	be, ok := compute.Lookup("cuda")
	if !ok || be == nil || be.Name() != "cuda" || !be.Caps().DeviceMemory {
		t.Fatal("required actual CUDA device unavailable")
	}
	if expected := os.Getenv("FAK_CUDA_EXPECT_DEVICE"); expected != "" {
		snap, available, err := compute.CaptureBackendExecutionSnapshot(be)
		if err != nil || !available || snap.Identity.Device != expected {
			t.Fatalf("physical device=%q want=%q (available=%t err=%v)", snap.Identity.Device, expected, available, err)
		}
	}
	m := v41DecodeSubmitsLayeredFixture(t, 2, true)
	defer func() {
		if err := m.CloseWeights(); err != nil {
			t.Error(err)
		}
	}()
	prompts := [][]int{
		v41DecodeSubmitsPrompt(3, m.Cfg.VocabSize),
		v41DecodeSubmitsPrompt(5, m.Cfg.VocabSize),
	}
	lanes := make([]V41ColdPrefillLane, len(prompts))
	refs := make([]*Session, len(prompts))
	for i := range prompts {
		s, err := m.NewBackendSessionChecked(be)
		if err != nil {
			t.Fatal(err)
		}
		ref, err := m.NewBackendSessionChecked(be)
		if err != nil {
			s.Close()
			t.Fatal(err)
		}
		defer s.Close()
		defer ref.Close()
		lanes[i] = V41ColdPrefillLane{ID: uint64(i + 1), Session: s, IDs: prompts[i]}
		refs[i] = ref
	}
	got, err := m.PrefillV41ColdCohort(lanes)
	if err != nil || !got.Selected {
		t.Fatalf("selected=%v err=%v", got.Selected, err)
	}
	for i := range prompts {
		want := append([]float32(nil), refs[i].Prefill(prompts[i])...)
		if !got.Lanes[i].Committed || got.Lanes[i].Err != nil || !v41ColdBitwiseEqual(got.Lanes[i].Logits, want) ||
			!v41ColdBitwiseEqual(captureV41ForwardSnapshot(lanes[i].Session.v41Forward), captureV41ForwardSnapshot(refs[i].v41Forward)) {
			t.Fatalf("lane %d cold output/state differs", i)
		}
		token := (prompts[i][len(prompts[i])-1] + 7) % m.Cfg.VocabSize
		cohortNext := append([]float32(nil), lanes[i].Session.Step(token)...)
		serialNext := append([]float32(nil), refs[i].Step(token)...)
		if !v41ColdBitwiseEqual(cohortNext, serialNext) || v41ColdCUDAArgmax(cohortNext) != v41ColdCUDAArgmax(serialNext) {
			t.Fatalf("lane %d subsequent logits/greedy token differ", i)
		}
	}
}

// v41ColdBitwiseEqual compares continuation snapshots recursively while treating
// floating-point values by payload bits, so +0/-0 cannot pass as equal.
func v41ColdBitwiseEqual(a, b any) bool {
	return v41ColdBitwiseValue(reflect.ValueOf(a), reflect.ValueOf(b), make(map[[2]uintptr]bool))
}

func v41ColdBitwiseValue(a, b reflect.Value, seen map[[2]uintptr]bool) bool {
	if !a.IsValid() || !b.IsValid() {
		return a.IsValid() == b.IsValid()
	}
	if a.Type() != b.Type() {
		return false
	}
	switch a.Kind() {
	case reflect.Interface:
		if a.IsNil() || b.IsNil() {
			return a.IsNil() == b.IsNil()
		}
		return v41ColdBitwiseValue(a.Elem(), b.Elem(), seen)
	case reflect.Pointer:
		if a.IsNil() || b.IsNil() {
			return a.IsNil() == b.IsNil()
		}
		pair := [2]uintptr{a.Pointer(), b.Pointer()}
		if seen[pair] {
			return true
		}
		seen[pair] = true
		return v41ColdBitwiseValue(a.Elem(), b.Elem(), seen)
	case reflect.Float32:
		return math.Float32bits(float32(a.Float())) == math.Float32bits(float32(b.Float()))
	case reflect.Float64:
		return math.Float64bits(a.Float()) == math.Float64bits(b.Float())
	case reflect.Bool:
		return a.Bool() == b.Bool()
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return a.Int() == b.Int()
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return a.Uint() == b.Uint()
	case reflect.String:
		return a.String() == b.String()
	case reflect.Slice:
		if a.IsNil() != b.IsNil() || a.Len() != b.Len() {
			return false
		}
		for i := 0; i < a.Len(); i++ {
			if !v41ColdBitwiseValue(a.Index(i), b.Index(i), seen) {
				return false
			}
		}
		return true
	case reflect.Array:
		for i := 0; i < a.Len(); i++ {
			if !v41ColdBitwiseValue(a.Index(i), b.Index(i), seen) {
				return false
			}
		}
		return true
	case reflect.Struct:
		for i := 0; i < a.NumField(); i++ {
			if !v41ColdBitwiseValue(a.Field(i), b.Field(i), seen) {
				return false
			}
		}
		return true
	case reflect.Map:
		if a.IsNil() != b.IsNil() || a.Len() != b.Len() {
			return false
		}
		for _, key := range a.MapKeys() {
			bv := b.MapIndex(key)
			if !bv.IsValid() || !v41ColdBitwiseValue(a.MapIndex(key), bv, seen) {
				return false
			}
		}
		return true
	case reflect.Func, reflect.Chan:
		return a.IsNil() && b.IsNil()
	default:
		return reflect.DeepEqual(a.Interface(), b.Interface())
	}
}

func v41ColdCUDAArgmax(values []float32) int {
	best := 0
	for i := 1; i < len(values); i++ {
		if !math.IsNaN(float64(values[i])) && values[i] > values[best] {
			best = i
		}
	}
	return best
}
