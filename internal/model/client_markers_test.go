package model

import "testing"

func TestParseClientMarkerSpecs(t *testing.T) {
	specs, err := ParseClientMarkerSpecs("[[CLIENT]]; <<|...|>>, <ctx>")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(specs) != 3 {
		t.Fatalf("got %d specs, want 3", len(specs))
	}
	if specs[0].Start != "[[CLIENT]]" || specs[0].End != "" {
		t.Fatalf("unexpected spec[0]: %+v", specs[0])
	}
	if specs[1].Start != "<<|" || specs[1].End != "|>>" {
		t.Fatalf("unexpected spec[1]: %+v", specs[1])
	}
	if specs[2].Start != "<ctx>" || specs[2].End != "" {
		t.Fatalf("unexpected spec[2]: %+v", specs[2])
	}

	if _, err := ParseClientMarkerSpecs("...end"); err == nil {
		t.Fatalf("expected error for empty start in span")
	}
	if _, err := ParseClientMarkerSpecs("a...b...c"); err == nil {
		t.Fatalf("expected error for multiple '...' delimiters")
	}
}

func TestStripClientMarkersFromEnv(t *testing.T) {
	env := func(k string) string {
		if k == EnvHalogenClientMarkers {
			return "<<|...|>>, [MARKER]"
		}
		return ""
	}

	input := "Hello <<|injected:123|>> world [MARKER]! Trailing <<|unclosed"
	cleaned, count, err := StripClientMarkersFromEnv(input, env)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	want := "Hello  world ! Trailing <<|unclosed"
	if cleaned != want {
		t.Fatalf("got %q, want %q", cleaned, want)
	}
	if count != 2 {
		t.Fatalf("got stripped count %d, want 2", count)
	}
}
