package metalgemm

import "testing"

func TestB11RegisterGDNVerifyWidthPromotion(t *testing.T) {
	for _, width := range []int{1, 4, 8, 16} {
		cfg := RegisterGDNConfig{
			VerifyWidth:    width,
			Heads:          4,
			HeadDim:        64,
			RegisterBudget: DefaultRegisterBudgetPerThread,
			Tolerance:      DefaultRegisterGDNTolerance,
		}
		receipt, err := PromoteRegisterGDN(cfg)
		if err != nil {
			t.Fatalf("PromoteRegisterGDN(width=%d) error: %v", width, err)
		}
		if !receipt.DefaultOn || !receipt.SelfCheckPassed || receipt.RefusalReason != "" {
			t.Fatalf("expected default-on promotion at width=%d, got %+v", width, receipt)
		}
		if receipt.MaxAbsDiff > DefaultRegisterGDNTolerance {
			t.Fatalf("expected MaxAbsDiff <= %g, got %g", DefaultRegisterGDNTolerance, receipt.MaxAbsDiff)
		}
	}
}

func TestB11RegisterGDNFailsClosedOnFaultBudgetOrKillSwitch(t *testing.T) {
	base := RegisterGDNConfig{
		VerifyWidth:    8,
		Heads:          2,
		HeadDim:        64,
		RegisterBudget: DefaultRegisterBudgetPerThread,
		Tolerance:      DefaultRegisterGDNTolerance,
	}

	// Self-check fault -> stays off.
	faultCfg := base
	faultCfg.InjectSelfCheckFault = true
	rFault, err := PromoteRegisterGDN(faultCfg)
	if err != nil {
		t.Fatalf("unexpected error on fault check: %v", err)
	}
	if rFault.DefaultOn || rFault.SelfCheckPassed || rFault.RefusalReason == "" {
		t.Fatalf("expected fail-closed on self-check fault, got %+v", rFault)
	}

	// Register budget overflow -> stays off.
	overCfg := base
	overCfg.RegisterBudget = 32
	rOver, err := PromoteRegisterGDN(overCfg)
	if err != nil {
		t.Fatalf("unexpected error on budget overflow: %v", err)
	}
	if rOver.DefaultOn || rOver.Plan.FitsRegisterBudget {
		t.Fatalf("expected fail-closed on register budget overflow, got %+v", rOver)
	}

	// Kill switch -> stays off.
	killCfg := base
	killCfg.ForceDisable = true
	rKill, err := PromoteRegisterGDN(killCfg)
	if err != nil {
		t.Fatalf("unexpected error on kill switch: %v", err)
	}
	if rKill.DefaultOn || rKill.RefusalReason == "" {
		t.Fatalf("expected fail-closed on kill switch, got %+v", rKill)
	}
}
