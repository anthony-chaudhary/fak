package compute

import (
	"errors"
	"testing"
	"time"
)

// fak-test:runtime fast est=1ms
func TestConversionLedgerW3BudgetAlarm(t *testing.T) {
	ledger := NewConversionLedger()

	// 1.5% host overhead is within the 2% W3 tau budget.
	within, alarm, err := ledger.RecordGated(ConversionSampleInput{
		Meta: ConversionNodeMeta{
			Label:   "q4k-resident",
			Regime:  ConversionRegimeQ4K,
			NumGPUs: 1,
		},
		Tokens:       128,
		Dispatches:   64,
		Submits:      4,
		GPUDuration:  9850 * time.Microsecond,
		HostDuration: 150 * time.Microsecond,
		WallDuration: 10000 * time.Microsecond,
	}, 0)
	if err != nil {
		t.Fatalf("expected within-budget sample to pass, got %v", err)
	}
	if alarm.Exceeded || alarm.BudgetFraction != DefaultW3HostConversionBudgetFraction {
		t.Fatalf("unexpected alarm for within-budget sample: %+v", alarm)
	}
	if within.HostOverheadFraction >= 0.02 {
		t.Fatalf("expected HostOverheadFraction < 0.02, got %v", within.HostOverheadFraction)
	}

	// 5.0% host overhead exceeds the 2% W3 tau budget and triggers hard alarm.
	_, overAlarm, err := ledger.RecordGated(ConversionSampleInput{
		Meta: ConversionNodeMeta{
			Label:   "host-transpose-fallback",
			Regime:  ConversionRegimeFP8,
			NumGPUs: 1,
		},
		Tokens:       128,
		Dispatches:   64,
		Submits:      8,
		HostReads:    16,
		GPUDuration:  9500 * time.Microsecond,
		HostDuration: 500 * time.Microsecond,
		WallDuration: 10000 * time.Microsecond,
	}, 0)
	if !errors.Is(err, ErrW3ConversionBudgetExceeded) {
		t.Fatalf("expected ErrW3ConversionBudgetExceeded, got %v", err)
	}
	if !overAlarm.Exceeded || overAlarm.HostOverheadFraction != 0.05 {
		t.Fatalf("expected exceeded alarm at 0.05, got %+v", overAlarm)
	}

	alarms := ledger.W3Alarms(0)
	if len(alarms) != 1 || alarms[0].Regime != ConversionRegimeFP8 {
		t.Fatalf("expected 1 W3 alarm for FP8, got %+v", alarms)
	}
}
