package ffn

import (
	"errors"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// fak-test:runtime fast est=1ms
func TestReLU2ScalarValues(t *testing.T) {
	tests := []struct {
		in   float32
		want float32
	}{
		{in: -3.5, want: 0},
		{in: -0.001, want: 0},
		{in: 0, want: 0},
		{in: 0.5, want: 0.25},
		{in: 2, want: 4},
		{in: 3, want: 9},
	}
	for _, tt := range tests {
		if got := ReLU2(tt.in); got != tt.want {
			t.Fatalf("ReLU2(%v) = %v, want %v", tt.in, got, tt.want)
		}
	}
}

// fak-test:runtime fast est=1ms
func TestNonGatedReLU2ValidatesBeforeMutation(t *testing.T) {
	up := []float32{2, -3}
	upBefore := append([]float32(nil), up...)
	_, err := NonGatedReLU2(up, nil)
	if err == nil || !strings.Contains(strings.ToLower(err.Error()), "down") {
		t.Fatalf("NonGatedReLU2(nil down) = %v, want down error", err)
	}
	if !slices.Equal(up, upBefore) {
		t.Fatalf("NonGatedReLU2 mutated up on nil down: got %v want %v", up, upBefore)
	}

	downCalls := 0
	_, err = NonGatedReLU2([]float32{}, func(x []float32) ([]float32, error) {
		downCalls++
		return x, nil
	})
	if err == nil || !strings.Contains(strings.ToLower(err.Error()), "nonempty") {
		t.Fatalf("NonGatedReLU2(empty) = %v, want nonempty error", err)
	}
	if downCalls != 0 {
		t.Fatalf("down called %d times on invalid input", downCalls)
	}

	wantErr := errors.New("down boom")
	_, err = NonGatedReLU2([]float32{3}, func([]float32) ([]float32, error) {
		return nil, wantErr
	})
	if err != wantErr {
		t.Fatalf("NonGatedReLU2 error = %v, want %v", err, wantErr)
	}
}

// fak-test:runtime fast est=1ms
func TestNonGatedReLU2ForwardOracle(t *testing.T) {
	// x = [1, -2]
	// wUp (3x2) = [[2, 1], [-1, 1], [0.5, -0.5]]
	// wUp @ x = [0, -3, 1.5] -> ReLU2 = [0, 0, 2.25]
	// wDown (2x3) = [[1, 2, 4], [-1, 3, -2]]
	// out = [4*2.25, -2*2.25] = [9, -4.5]
	x := []float32{1, -2}
	wUp := []float32{
		2, 1,
		-1, 1,
		0.5, -0.5,
	}
	wDown := []float32{
		1, 2, 4,
		-1, 3, -2,
	}
	got, err := NonGatedReLU2Forward(x, wUp, wDown, 2, 3, 2)
	if err != nil {
		t.Fatalf("NonGatedReLU2Forward: %v", err)
	}
	want := []float32{9, -4.5}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("NonGatedReLU2Forward = %v, want %v", got, want)
	}
	for _, v := range got {
		if math.IsNaN(float64(v)) {
			t.Fatalf("unexpected NaN in %v", got)
		}
	}
}
