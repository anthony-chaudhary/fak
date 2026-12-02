package compute

import (
	"math"
	"testing"
)

// validRoutedGroups is a 2-expert, 3-token grouping that every check must accept: expert 1 takes tokens
// 0 and 2, expert 4 takes token 1. T=3, E=8.
func validRoutedGroups() V41RoutedGroups {
	return V41RoutedGroups{
		Experts:  []int{1, 4},
		GroupOff: []int32{0, 2, 3},
		Rows:     []float32{0, 2, 1},
		Weights:  []float32{0.5, 0.25, 1},
	}
}

func TestV41BuildRoutedGroupsBoundedRefusals(t *testing.T) {
	ok := [][]V41RoutedPick{{{Expert: 1, Weight: 1}}, {{Expert: 7, Weight: 1}}}
	if _, err := V41BuildRoutedGroupsBounded(ok, 2, 8); err != nil {
		t.Fatalf("in-bounds grouping refused: %v", err)
	}
	if _, err := V41BuildRoutedGroupsBounded(ok, 1, 8); err == nil {
		t.Fatal("token count above T was accepted")
	}
	if _, err := V41BuildRoutedGroupsBounded([][]V41RoutedPick{{{Expert: 8, Weight: 1}}}, 4, 8); err == nil {
		t.Fatal("expert id >= E was accepted")
	}
	if _, err := V41BuildRoutedGroupsBounded(ok, 0, 8); err == nil {
		t.Fatal("T=0 was accepted")
	}
	if _, err := V41BuildRoutedGroupsBounded(ok, 2, 0); err == nil {
		t.Fatal("E=0 was accepted")
	}
	if _, err := V41BuildRoutedGroupsBounded([][]V41RoutedPick{{{Expert: 2, Weight: 1}, {Expert: 2, Weight: 1}}}, 4, 8); err == nil {
		t.Fatal("duplicate expert within a token was accepted")
	}
}

func TestV41CheckRoutedGroupsAcceptsValid(t *testing.T) {
	if err := V41CheckRoutedGroups(validRoutedGroups(), 3, 8); err != nil {
		t.Fatalf("valid grouping refused: %v", err)
	}
}

func TestV41CheckRoutedGroupsRefusals(t *testing.T) {
	cases := map[string]func(g *V41RoutedGroups){
		"empty experts":      func(g *V41RoutedGroups) { g.Experts = nil; g.GroupOff = []int32{0} },
		"offsets length":     func(g *V41RoutedGroups) { g.GroupOff = []int32{0, 2} },
		"weights length":     func(g *V41RoutedGroups) { g.Weights = g.Weights[:2] },
		"offsets not from 0": func(g *V41RoutedGroups) { g.GroupOff = []int32{1, 2, 3} },
		"offsets not span P": func(g *V41RoutedGroups) { g.GroupOff = []int32{0, 2, 2} },
		"offsets decrease":   func(g *V41RoutedGroups) { g.GroupOff = []int32{0, 3, 2} },
		"interior offset above P": func(g *V41RoutedGroups) {
			g.Experts = []int{1, 4, 6}
			g.GroupOff = []int32{0, 5, 2, 2}
			g.Rows = []float32{0, 2}
			g.Weights = []float32{0.5, 0.25}
		},
		"experts not ascending":  func(g *V41RoutedGroups) { g.Experts = []int{4, 1} },
		"expert equal to E":      func(g *V41RoutedGroups) { g.Experts = []int{1, 8} },
		"negative expert":        func(g *V41RoutedGroups) { g.Experts = []int{-1, 4} },
		"row equal to T":         func(g *V41RoutedGroups) { g.Rows[1] = 3 },
		"row negative":           func(g *V41RoutedGroups) { g.Rows[2] = -1 },
		"row not integral":       func(g *V41RoutedGroups) { g.Rows[0] = 0.5 },
		"row duplicate in group": func(g *V41RoutedGroups) { g.Rows[1] = 0 },
		"row descending":         func(g *V41RoutedGroups) { g.Rows[0], g.Rows[1] = 2, 0 },
		"group larger than T": func(g *V41RoutedGroups) {
			g.Experts = []int{1, 4}
			g.GroupOff = []int32{0, 4, 4}
			g.Rows = []float32{0, 1, 2, 0}
			g.Weights = []float32{1, 1, 1, 1}
		},
		"NaN weight": func(g *V41RoutedGroups) { g.Weights[0] = float32(math.NaN()) },
	}
	for name, mutate := range cases {
		g := validRoutedGroups()
		mutate(&g)
		if err := V41CheckRoutedGroups(g, 3, 8); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if err := V41CheckRoutedGroups(validRoutedGroups(), 0, 8); err == nil {
		t.Error("T=0 bounds accepted")
	}
}

func TestV41CheckRoutedLayerRefusals(t *testing.T) {
	good := V41RoutedGeometry{T: 3, H: 256, I: 256, E: 8, XLen: 3 * 256, RowsLen: 3, WeightsLen: 3, BlobBytes: 2 * 100, ExpertStride: 100}
	if err := V41CheckRoutedLayer(validRoutedGroups(), good); err != nil {
		t.Fatalf("valid layer refused: %v", err)
	}
	cases := map[string]func(geo *V41RoutedGeometry){
		"x shorter than T*H":  func(geo *V41RoutedGeometry) { geo.XLen = 3*256 - 1 },
		"rows shorter than P": func(geo *V41RoutedGeometry) { geo.RowsLen = 2 },
		"weights shorter":     func(geo *V41RoutedGeometry) { geo.WeightsLen = 2 },
		"blob too small":      func(geo *V41RoutedGeometry) { geo.BlobBytes = 2*100 - 1 },
		"zero H":              func(geo *V41RoutedGeometry) { geo.H = 0 },
		"zero stride":         func(geo *V41RoutedGeometry) { geo.ExpertStride = 0 },
	}
	for name, mutate := range cases {
		geo := good
		mutate(&geo)
		if err := V41CheckRoutedLayer(validRoutedGroups(), geo); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	bad := validRoutedGroups()
	bad.Rows[0] = 3
	if err := V41CheckRoutedLayer(bad, good); err == nil {
		t.Error("row >= T accepted at layer level")
	}
}

func TestV41PrefillFP16FallbackSentinel(t *testing.T) {
	if ErrV41PrefillFP16Fallback == nil || V41PrefillFP16Bound != 60000 {
		t.Fatal("fp16 guard sentinel or bound changed")
	}
}

// TestV41CheckRoutedGroupsInteriorOffsetAboveP is the reviewer case: GroupOff=[0,5,2,2] with P=2. The
// group-size bound T=8 admits the first group, so only the offset-range check stops it before Rows[2..4]
// would be read out of bounds.
func TestV41CheckRoutedGroupsInteriorOffsetAboveP(t *testing.T) {
	g := V41RoutedGroups{
		Experts:  []int{1, 4, 6},
		GroupOff: []int32{0, 5, 2, 2},
		Rows:     []float32{0, 2},
		Weights:  []float32{0.5, 0.25},
	}
	if err := V41CheckRoutedGroups(g, 8, 8); err == nil {
		t.Fatal("interior offset above P was accepted")
	}
	if err := V41CheckRoutedLayer(g, V41RoutedGeometry{T: 8, H: 4, I: 4, E: 8, XLen: 32, RowsLen: 2, WeightsLen: 2, BlobBytes: 1 << 20, ExpertStride: 16}); err == nil {
		t.Fatal("layer check accepted interior offset above P")
	}
}
