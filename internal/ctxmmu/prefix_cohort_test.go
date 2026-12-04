package ctxmmu

import (
	"slices"
	"testing"
)

// fak-test:runtime fast est=2s
func TestPrefixCohortMixedBatchPartition(t *testing.T) {
	reqs := []PrefixCohortRequest{
		{ID: 1, Tokens: []int{10, 20, 30, 1}},
		{ID: 2, Tokens: []int{99, 98, 97}},
		{ID: 3, Tokens: []int{10, 20, 30, 2}},
		{ID: 4, Tokens: []int{50, 60, 70, 80}},
		{ID: 5, Tokens: []int{50, 60, 70, 81}},
		{ID: 6, Tokens: []int{50, 60, 70, 82}},
		{ID: 7, Tokens: []int{10, 20, 999}},
	}

	p := PartitionPrefixCohorts(reqs, PrefixCohortConfig{
		MinCohortSize:   2,
		MinPrefixTokens: 3,
	})
	if err := VerifyNoCrossCohortLeakage(reqs, p); err != nil {
		t.Fatalf("leakage check failed: %v", err)
	}
	if len(p.Cohorts) != 2 {
		t.Fatalf("cohorts = %d, want 2", len(p.Cohorts))
	}
	if !slices.Equal(p.Cohorts[0].SharedPrefix, []int{10, 20, 30}) {
		t.Fatalf("cohort[0] prefix = %v, want [10 20 30]", p.Cohorts[0].SharedPrefix)
	}
	if !slices.Equal(p.Cohorts[0].Indices, []int{0, 2}) {
		t.Fatalf("cohort[0] indices = %v, want [0 2]", p.Cohorts[0].Indices)
	}
	if !slices.Equal(p.Cohorts[1].SharedPrefix, []int{50, 60, 70}) {
		t.Fatalf("cohort[1] prefix = %v, want [50 60 70]", p.Cohorts[1].SharedPrefix)
	}
	if !slices.Equal(p.Cohorts[1].Indices, []int{3, 4, 5}) {
		t.Fatalf("cohort[1] indices = %v, want [3 4 5]", p.Cohorts[1].Indices)
	}
	if !slices.Equal(p.SingletonIndices, []int{1, 6}) {
		t.Fatalf("singletons = %v, want [1 6]", p.SingletonIndices)
	}
}

// fak-test:runtime fast est=2s
func TestPrefixCohortThresholdAndExactMatch(t *testing.T) {
	reqs := []PrefixCohortRequest{
		{ID: 10, Tokens: []int{1, 2, 3, 4}},
		{ID: 11, Tokens: []int{1, 2, 3, 4}},
		{ID: 12, Tokens: []int{1, 2, 9, 8}},
	}

	p2 := PartitionPrefixCohorts(reqs, PrefixCohortConfig{MinCohortSize: 2, MinPrefixTokens: 2})
	if err := VerifyNoCrossCohortLeakage(reqs, p2); err != nil {
		t.Fatalf("p2 leakage: %v", err)
	}
	if len(p2.Cohorts) != 1 || !slices.Equal(p2.Cohorts[0].Indices, []int{0, 1}) {
		t.Fatalf("p2 cohorts = %+v, want [0 1]", p2.Cohorts)
	}
	if !slices.Equal(p2.SingletonIndices, []int{2}) {
		t.Fatalf("p2 singletons = %v, want [2]", p2.SingletonIndices)
	}

	p3 := PartitionPrefixCohorts(reqs, PrefixCohortConfig{MinCohortSize: 3, MinPrefixTokens: 2})
	if err := VerifyNoCrossCohortLeakage(reqs, p3); err != nil {
		t.Fatalf("p3 leakage: %v", err)
	}
	if len(p3.Cohorts) != 1 || !slices.Equal(p3.Cohorts[0].Indices, []int{0, 1, 2}) {
		t.Fatalf("p3 cohorts = %+v, want [0 1 2]", p3.Cohorts)
	}
	if !slices.Equal(p3.Cohorts[0].SharedPrefix, []int{1, 2}) {
		t.Fatalf("p3 prefix = %v, want [1 2]", p3.Cohorts[0].SharedPrefix)
	}
	if len(p3.SingletonIndices) != 0 {
		t.Fatalf("p3 singletons = %v, want empty", p3.SingletonIndices)
	}
}

// fak-test:runtime fast est=2s
func TestPrefixCohortEmptyAndAllSingletons(t *testing.T) {
	empty := PartitionPrefixCohorts(nil, PrefixCohortConfig{})
	if len(empty.Cohorts) != 0 || len(empty.Singletons) != 0 {
		t.Fatalf("empty = %+v, want empty", empty)
	}

	reqs := []PrefixCohortRequest{
		{ID: 1, Tokens: []int{1, 2, 3}},
		{ID: 2, Tokens: []int{4, 5, 6}},
		{ID: 3, Tokens: []int{7, 8, 9}},
	}
	p := PartitionPrefixCohorts(reqs, PrefixCohortConfig{MinCohortSize: 2, MinPrefixTokens: 1})
	if err := VerifyNoCrossCohortLeakage(reqs, p); err != nil {
		t.Fatalf("leakage: %v", err)
	}
	if len(p.Cohorts) != 0 || len(p.SingletonIndices) != 3 {
		t.Fatalf("all-singletons = %+v, want 0 cohorts and 3 singletons", p)
	}
}
