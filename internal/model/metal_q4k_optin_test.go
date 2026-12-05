//go:build darwin && arm64 && cgo

package model

import "testing"

func TestQ4KM5OptInDefaultsOn(t *testing.T) {
	defer SetQ4KM5OptIn(true)
	if got := q4kM5OptIn(); got != true {
		t.Errorf("q4kM5OptIn with the seam undeclared = %t, want true (default ON)", got)
	}
	for _, tc := range []struct {
		on   bool
		want bool
	}{
		{true, true},   // explicit enable
		{false, false}, // explicit opt-out
	} {
		SetQ4KM5OptIn(tc.on)
		if got := q4kM5OptIn(); got != tc.want {
			t.Errorf("q4kM5OptIn with SetQ4KM5OptIn(%t) = %t, want %t", tc.on, got, tc.want)
		}
	}
	SetQ4KM5OptIn(true)
	if got := q4kM5OptIn(); got != true {
		t.Errorf("q4kM5OptIn after re-enable = %t, want true", got)
	}
}

func TestQ4KMMOptInDefaultsOff(t *testing.T) {
	for _, tc := range []struct {
		env  string
		want bool
	}{
		{"", false},     // unset: default OFF
		{"1", true},     // explicit enable
		{"0", false},    // explicit disable
		{"true", false}, // only the exact token "1" enables it
	} {
		t.Setenv("FAK_Q4K_MM", tc.env)
		if got := q4kMMOptIn(); got != tc.want {
			t.Errorf("q4kMMOptIn with FAK_Q4K_MM=%q = %t, want %t", tc.env, got, tc.want)
		}
	}
}
