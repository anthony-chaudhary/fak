package model

import "testing"

func TestNormalizeIndexerBudget(t *testing.T) {
	cases := []struct {
		name string
		in   int
		want int
	}{
		{name: "zero defaults", in: 0, want: 2048},
		{name: "negative defaults", in: -100, want: 2048},
		{name: "below min clamps", in: 512, want: 2048},
		{name: "exact min", in: 2048, want: 2048},
		{name: "unaligned rounds down", in: 2063, want: 2048},
		{name: "aligned mid", in: 4096, want: 4096},
		{name: "unaligned mid rounds down", in: 4105, want: 4096},
		{name: "exact max", in: 8192, want: 8192},
		{name: "above max clamps", in: 16384, want: 8192},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := NormalizeIndexerBudget(tc.in); got != tc.want {
				t.Fatalf("NormalizeIndexerBudget(%d) = %d, want %d", tc.in, got, tc.want)
			}
		})
	}
}

func TestResolveIndexerBudget(t *testing.T) {
	t.Run("unset returns default", func(t *testing.T) {
		got, err := ResolveIndexerBudget(func(string) (string, bool) { return "", false })
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if got != DefaultIndexerBudget {
			t.Fatalf("got %d, want %d", got, DefaultIndexerBudget)
		}
	})

	t.Run("blank returns default", func(t *testing.T) {
		got, err := ResolveIndexerBudget(func(string) (string, bool) { return "   ", true })
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if got != DefaultIndexerBudget {
			t.Fatalf("got %d, want %d", got, DefaultIndexerBudget)
		}
	})

	t.Run("valid value normalized", func(t *testing.T) {
		got, err := ResolveIndexerBudget(func(k string) (string, bool) {
			if k == EnvHalogenIndexerBudget {
				return " 3000 ", true
			}
			return "", false
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		// 3000 / 16 * 16 = 2992
		if got != 2992 {
			t.Fatalf("got %d, want 2992", got)
		}
	})

	t.Run("invalid value returns error and default", func(t *testing.T) {
		got, err := ResolveIndexerBudget(func(string) (string, bool) { return "abc", true })
		if err == nil {
			t.Fatal("expected error for non-integer env value")
		}
		if got != DefaultIndexerBudget {
			t.Fatalf("got %d, want %d", got, DefaultIndexerBudget)
		}
	})
}
