package agent

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestInKernelDecodeCoordinatorMultiModel(t *testing.T) {
	families := []struct {
		name        string
		maxCohort   int
		decodeShare float64
		rowBudget   int
	}{
		{name: "deepseek-v4.1", maxCohort: 4, decodeShare: 0.5, rowBudget: 2},
		{name: "qwen3.8-hybrid", maxCohort: 8, decodeShare: 0.75, rowBudget: 4},
	}

	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			var batchCalls int
			coord := NewInKernelDecodeCoordinator(
				InKernelDecodeCoordinatorSpec{
					ModelFamily:     fam.name,
					MaxCohort:       fam.maxCohort,
					DecodeShare:     fam.decodeShare,
					PromptRowBudget: fam.rowBudget,
				},
				InKernelDecodeOps{
					Batch: func(in []model.V41BatchLane) (model.V41BatchResult, error) {
						batchCalls++
						res := model.V41BatchResult{
							Selected:         true,
							SharedHeadPanels: 1,
							SharedHeadRows:   len(in),
							Lanes:            make([]model.V41BatchLaneResult, len(in)),
						}
						for i, l := range in {
							res.Lanes[i] = model.V41BatchLaneResult{
								ID:        l.ID,
								Logits:    []float32{0.1, 0.9},
								Committed: true,
							}
						}
						return res, nil
					},
					Serial: func(*model.Session, int) ([]float32, error) {
						return []float32{0.1, 0.9}, nil
					},
					Wait: func(context.Context) error { return nil },
				},
			)

			if coord.Spec().ModelFamily != fam.name || coord.Spec().MaxCohort != fam.maxCohort {
				t.Fatalf("unexpected spec: %+v", coord.Spec())
			}

			policy := coord.SharePolicy()
			policy.Stepped(1000, true)
			if policy.Due(true) {
				t.Fatalf("expected debt to defer next prompt step")
			}
			if policy.VisitLimit(10) != fam.rowBudget {
				t.Fatalf("VisitLimit(10)=%d want %d", policy.VisitLimit(10), fam.rowBudget)
			}
			policy.Rounded(100000)
			if !policy.Due(true) {
				t.Fatalf("expected debt paid down")
			}
			policy.Stepped(1000, true)
			policy.Retired(false)
			if policy.DebtNs() != 0 {
				t.Fatalf("expected debt reset on last decoder retire")
			}

			tooMany := make([]*decodeLane, fam.maxCohort+1)
			if _, err := coord.RunLanes(context.Background(), tooMany); err == nil {
				t.Fatalf("expected cohort limit error for %d lanes", len(tooMany))
			}

			receipt, err := coord.RunLanes(context.Background(), nil)
			if err != nil || receipt.SharedPanels != 0 || batchCalls != 0 {
				t.Fatalf("empty RunLanes=(%v, %+v, calls=%d)", err, receipt, batchCalls)
			}
		})
	}
}
