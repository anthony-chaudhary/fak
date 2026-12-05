package model

import (
	"errors"
	"testing"
)

func TestPlacementOverrideFirstMatchWins(t *testing.T) {
	name := "model.layers.0.self_attn.o_proj.weight"

	first, err := parsePlacementOverride(`self_attn\.=host;proj\.weight=device`)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if onHost, matched := first.resolve(name); !matched || !onHost {
		t.Fatalf("first-order resolve(%q) = (onHost=%v, matched=%v); want (true, true)", name, onHost, matched)
	}

	second, err := parsePlacementOverride(`proj\.weight=device;self_attn\.=host`)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if onHost, matched := second.resolve(name); !matched || onHost {
		t.Fatalf("second-order resolve(%q) = (onHost=%v, matched=%v); want (false, true)", name, onHost, matched)
	}
}

func TestPlacementOverrideNoMatchDefault(t *testing.T) {
	o, err := parsePlacementOverride(`o_proj\.weight=host`)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}

	if _, matched := o.resolve("model.layers.0.mlp.gate.weight"); matched {
		t.Fatalf("resolve of unmatched name reported matched=true; want false")
	}

	onHost := o.onHostWith(isExpertWeight)

	if !onHost("model.layers.0.self_attn.o_proj.weight") {
		t.Fatalf("override should pin o_proj to host, got device")
	}
	if !onHost("model.layers.0.mlp.experts.3.gate_proj.weight") {
		t.Fatalf("unmatched expert weight should fall through to isExpertWeight (host)")
	}
	if onHost(routerName(0)) {
		t.Fatalf("unmatched router weight should fall through to isExpertWeight (device)")
	}

	var empty placementOverride
	fb := isExpertWeight
	got := empty.onHostWith(fb)
	for _, n := range []string{routerName(0), "model.layers.0.mlp.experts.1.up_proj.weight"} {
		if got(n) != fb(n) {
			t.Fatalf("empty override changed placement of %q: got %v want %v", n, got(n), fb(n))
		}
	}
}

func TestPlacementOverrideParseFailsClosed(t *testing.T) {
	bad := []string{
		`experts\.[0-9=host`,       // unbalanced '[' — invalid regexp
		`=host`,                    // empty pattern
		`self_attn`,                // missing '=<target>'
		`o_proj\.weight=somewhere`, // unknown target
	}
	for _, spec := range bad {
		o, err := parsePlacementOverride(spec)
		if err == nil {
			t.Fatalf("parsePlacementOverride(%q) = nil error; want failure", spec)
		}
		var pe *overrideParseError
		if !errors.As(err, &pe) {
			t.Fatalf("parsePlacementOverride(%q) error type = %T; want *overrideParseError", spec, err)
		}
		if len(o.rules) != 0 {
			t.Fatalf("parsePlacementOverride(%q) returned %d rules on failure; want 0 (no partial override)", spec, len(o.rules))
		}
	}

	ok, err := parsePlacementOverride(`experts\.=cpu;o_proj\.weight=gpu`)
	if err != nil {
		t.Fatalf("valid spec failed: %v", err)
	}
	if len(ok.rules) != 2 {
		t.Fatalf("valid spec parsed %d rules; want 2", len(ok.rules))
	}

	if o, err := parsePlacementOverride("   "); err != nil || len(o.rules) != 0 {
		t.Fatalf("empty spec = (%d rules, %v); want (0, nil)", len(o.rules), err)
	}
}
