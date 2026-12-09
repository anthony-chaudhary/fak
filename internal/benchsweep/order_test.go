package benchsweep

import "testing"

func TestSortCombosOrdersByConfigKey(t *testing.T) {
	combos := []Combo{
		{ID: "c1", ConfigKey: "b"},
		{ID: "c2", ConfigKey: "a"},
		{ID: "c3", ConfigKey: "b"},
	}
	got := SortCombos(combos)
	want := []Combo{
		{ID: "c2", ConfigKey: "a"},
		{ID: "c1", ConfigKey: "b"},
		{ID: "c3", ConfigKey: "b"},
	}
	if len(got) != len(want) {
		t.Fatalf("got %v", got)
	}
	for i := range want {
		if got[i].ID != want[i].ID || got[i].ConfigKey != want[i].ConfigKey {
			t.Fatalf("got %v, want %v", got, want)
		}
	}
}

func TestSortCombosIsStable(t *testing.T) {
	combos := []Combo{
		{ID: "first", ConfigKey: "a"},
		{ID: "second", ConfigKey: "a"},
		{ID: "third", ConfigKey: "a"},
	}
	got := SortCombos(combos)
	if got[0].ID != "first" || got[1].ID != "second" || got[2].ID != "third" {
		t.Fatalf("not stable: %v", got)
	}
}

func TestSortCombosDoesNotMutateInput(t *testing.T) {
	combos := []Combo{
		{ID: "b", ConfigKey: "b"},
		{ID: "a", ConfigKey: "a"},
	}
	original := make([]Combo, len(combos))
	copy(original, combos)
	_ = SortCombos(combos)
	if len(combos) != 2 || combos[0].ID != original[0].ID || combos[1].ID != original[1].ID {
		t.Fatalf("input mutated: %v", combos)
	}
}

func TestSortCombosEmpty(t *testing.T) {
	if got := SortCombos(nil); len(got) != 0 {
		t.Fatalf("got %v", got)
	}
}

func TestRestartPlanExcludesFailedConfigs(t *testing.T) {
	combos := []Combo{
		{ID: "c1", ConfigKey: "a"},
		{ID: "c2", ConfigKey: "b"},
		{ID: "c3", ConfigKey: "a"},
	}
	failed := map[string]string{"b": "server crashed"}
	plan := BuildRestartPlan(combos, failed)
	if len(plan.Excluded) != 1 {
		t.Fatalf("excluded: %v", plan.Excluded)
	}
	if plan.Excluded[0].Combo.ID != "c2" || plan.Excluded[0].ConfigKey != "b" || plan.Excluded[0].Reason != "server crashed" {
		t.Fatalf("excluded record: %+v", plan.Excluded[0])
	}
	if len(plan.Ordered) != 2 {
		t.Fatalf("ordered: %v", plan.Ordered)
	}
}

func TestRestartPlanGroupsConsecutively(t *testing.T) {
	combos := []Combo{
		{ID: "c1", ConfigKey: "b"},
		{ID: "c2", ConfigKey: "a"},
		{ID: "c3", ConfigKey: "b"},
		{ID: "c4", ConfigKey: "a"},
	}
	plan := BuildRestartPlan(combos, nil)
	if len(plan.Groups) != 2 {
		t.Fatalf("groups: %v", plan.Groups)
	}
	if plan.Groups[0].ConfigKey != "a" || len(plan.Groups[0].Combos) != 2 {
		t.Fatalf("group0: %+v", plan.Groups[0])
	}
	if plan.Groups[1].ConfigKey != "b" || len(plan.Groups[1].Combos) != 2 {
		t.Fatalf("group1: %+v", plan.Groups[1])
	}
	if plan.DistinctGroups != 2 {
		t.Fatalf("distinct: %d", plan.DistinctGroups)
	}
	if plan.Restarts != 1 {
		t.Fatalf("restarts: %d", plan.Restarts)
	}
}

func TestRestartPlanRestartsZeroForSingleGroup(t *testing.T) {
	combos := []Combo{
		{ID: "c1", ConfigKey: "a"},
		{ID: "c2", ConfigKey: "a"},
	}
	plan := BuildRestartPlan(combos, nil)
	if plan.Restarts != 0 {
		t.Fatalf("restarts: %d", plan.Restarts)
	}
	if plan.DistinctGroups != 1 {
		t.Fatalf("distinct: %d", plan.DistinctGroups)
	}
}

func TestRestartPlanRestartsZeroForEmpty(t *testing.T) {
	plan := BuildRestartPlan(nil, nil)
	if plan.Restarts != 0 || plan.DistinctGroups != 0 || len(plan.Groups) != 0 || len(plan.Ordered) != 0 {
		t.Fatalf("plan: %+v", plan)
	}
}

func TestRestartPlanAllExcluded(t *testing.T) {
	combos := []Combo{
		{ID: "c1", ConfigKey: "a"},
		{ID: "c2", ConfigKey: "b"},
	}
	failed := map[string]string{"a": "down", "b": "down"}
	plan := BuildRestartPlan(combos, failed)
	if len(plan.Excluded) != 2 {
		t.Fatalf("excluded: %v", plan.Excluded)
	}
	if plan.Restarts != 0 || plan.DistinctGroups != 0 || len(plan.Ordered) != 0 || len(plan.Groups) != 0 {
		t.Fatalf("plan: %+v", plan)
	}
}

func TestRestartPlanOrderedMatchesGroups(t *testing.T) {
	combos := []Combo{
		{ID: "c1", ConfigKey: "b"},
		{ID: "c2", ConfigKey: "a"},
		{ID: "c3", ConfigKey: "b"},
	}
	plan := BuildRestartPlan(combos, nil)
	if len(plan.Ordered) != 3 {
		t.Fatalf("ordered: %v", plan.Ordered)
	}
	if plan.Ordered[0].ConfigKey != "a" || plan.Ordered[1].ConfigKey != "b" || plan.Ordered[2].ConfigKey != "b" {
		t.Fatalf("ordered: %v", plan.Ordered)
	}
	total := 0
	for _, g := range plan.Groups {
		total += len(g.Combos)
	}
	if total != len(plan.Ordered) {
		t.Fatalf("group total %d != ordered %d", total, len(plan.Ordered))
	}
}
