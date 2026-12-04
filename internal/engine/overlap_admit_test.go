package engine

import (
	"context"
	"testing"
)

func TestOverlapLookaheadCofetchHook(t *testing.T) {
	ctx := context.Background()
	runner := NewOverlapRunnerWithConfig[int](OverlapConfig{
		InFlightDepth:    2,
		TransferCapC:     4,
		SuccessorCofetch: true,
	})
	defer runner.Close()

	res, err := runner.SubmitLookahead(ctx, "lookahead-1", nil, func(_ context.Context, capC int, cofetch bool) (int, error) {
		if capC != 4 || !cofetch {
			t.Fatalf("unexpected hook args: capC=%d cofetch=%v", capC, cofetch)
		}
		return capC, nil
	})
	if err != nil {
		t.Fatalf("SubmitLookahead failed: %v", err)
	}
	if res != nil && res.Value != 4 {
		t.Fatalf("unexpected immediate yield: %+v", res)
	}

	drained, err := runner.Drain(ctx)
	if err != nil {
		t.Fatalf("Drain failed: %v", err)
	}
	if len(drained) != 1 || drained[0].Value != 4 || !drained[0].Committed {
		t.Fatalf("unexpected drained results: %+v", drained)
	}
}

func TestAdmitCappedTransfer(t *testing.T) {
	t.Run("AdmitsUpToTransferCapC", func(t *testing.T) {
		cc := CacheCapability{
			Engine:          "fak-native",
			Verdict:         CacheActiveWarm,
			Provenance:      ProvenanceKernel,
			ColdPathCorrect: true,
		}
		adm := AdmitCappedTransfer(cc, CacheActiveWarm, 7, 3)
		if adm.Refusal != RefusalNone {
			t.Fatalf("unexpected refusal: %q", adm.Refusal)
		}
		if adm.AdmittedCount != 3 || adm.RefusedCount != 4 {
			t.Fatalf("got admitted=%d refused=%d, want 3/4", adm.AdmittedCount, adm.RefusedCount)
		}
	})

	t.Run("FailClosedOnUnknownCapability", func(t *testing.T) {
		cc := CacheCapability{
			Engine:          "unknown-engine",
			Verdict:         CacheUnknown,
			Provenance:      ProvenanceKernel,
			ColdPathCorrect: true,
		}
		adm := AdmitCappedTransfer(cc, CacheActiveWarm, 5, 3)
		if adm.Refusal != RefusalCapabilityUnknown {
			t.Fatalf("Refusal = %q, want %q", adm.Refusal, RefusalCapabilityUnknown)
		}
		if adm.AdmittedCount != 0 || adm.RefusedCount != 5 {
			t.Fatalf("got admitted=%d refused=%d, want 0/5", adm.AdmittedCount, adm.RefusedCount)
		}
	})
}
