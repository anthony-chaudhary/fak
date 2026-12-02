package compute

import "testing"

// TestV41BuildRoutedGroupsExpertMajor pins the grouping contract the device routed layer relies on:
// experts ascend, each group keeps ascending token order, offsets are exact, and every pick appears once.
func TestV41BuildRoutedGroupsExpertMajor(t *testing.T) {
	perToken := [][]V41RoutedPick{
		{{Expert: 5, Weight: 0.5}, {Expert: 2, Weight: 0.25}},
		{{Expert: 2, Weight: 0.75}},
		{{Expert: 5, Weight: 0.125}, {Expert: 9, Weight: 1}},
	}
	g, err := V41BuildRoutedGroups(perToken)
	if err != nil {
		t.Fatalf("V41BuildRoutedGroups: %v", err)
	}
	wantExperts := []int{2, 5, 9}
	wantOff := []int32{0, 2, 4, 5}
	wantRows := []float32{0, 1, 0, 2, 2}
	wantW := []float32{0.25, 0.75, 0.5, 0.125, 1}
	if len(g.Experts) != len(wantExperts) {
		t.Fatalf("experts=%v want %v", g.Experts, wantExperts)
	}
	for i := range wantExperts {
		if g.Experts[i] != wantExperts[i] {
			t.Fatalf("experts=%v want %v", g.Experts, wantExperts)
		}
	}
	for i := range wantOff {
		if g.GroupOff[i] != wantOff[i] {
			t.Fatalf("off=%v want %v", g.GroupOff, wantOff)
		}
	}
	for i := range wantRows {
		if g.Rows[i] != wantRows[i] || g.Weights[i] != wantW[i] {
			t.Fatalf("pair %d = (%v,%v) want (%v,%v)", i, g.Rows[i], g.Weights[i], wantRows[i], wantW[i])
		}
	}
}

// TestV41BuildRoutedGroupsRefusesDuplicateAndNegative keeps a token from landing twice in one group,
// which the device scatter does not serialize, and refuses a negative expert id.
func TestV41BuildRoutedGroupsRefusesDuplicateAndNegative(t *testing.T) {
	if _, err := V41BuildRoutedGroups([][]V41RoutedPick{{{Expert: 3, Weight: 1}, {Expert: 3, Weight: 1}}}); err == nil {
		t.Fatal("duplicate expert within a token was accepted")
	}
	if _, err := V41BuildRoutedGroups([][]V41RoutedPick{{{Expert: -1, Weight: 1}}}); err == nil {
		t.Fatal("negative expert was accepted")
	}
}
