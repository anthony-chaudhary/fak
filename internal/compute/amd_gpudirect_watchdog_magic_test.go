package compute

import "testing"

func TestWatchdogDefaultSLADeadline(t *testing.T) {
	w := NewLinkHealthWatchdog(WatchdogConfig{}, nil)
	if w.cfg.SignalSLADeadline != defaultWatchdogSLADeadline {
		t.Fatalf("SignalSLADeadline = %v, want %v", w.cfg.SignalSLADeadline, defaultWatchdogSLADeadline)
	}
	if w.cfg.CQSLADeadline != defaultWatchdogSLADeadline {
		t.Fatalf("CQSLADeadline = %v, want %v", w.cfg.CQSLADeadline, defaultWatchdogSLADeadline)
	}
}

func TestNewQPAutoHealerUsesDefaultAutoHealerConfig(t *testing.T) {
	def := DefaultAutoHealerConfig()
	h := NewQPAutoHealer(AutoHealerConfig{})
	if h.cfg.InitialBackoff != def.InitialBackoff {
		t.Fatalf("InitialBackoff = %v, want %v", h.cfg.InitialBackoff, def.InitialBackoff)
	}
	if h.cfg.MaxBackoff != def.MaxBackoff {
		t.Fatalf("MaxBackoff = %v, want %v", h.cfg.MaxBackoff, def.MaxBackoff)
	}
	if h.cfg.BackoffFactor != def.BackoffFactor {
		t.Fatalf("BackoffFactor = %v, want %v", h.cfg.BackoffFactor, def.BackoffFactor)
	}
	if h.cfg.JitterFraction != def.JitterFraction {
		t.Fatalf("JitterFraction = %v, want %v", h.cfg.JitterFraction, def.JitterFraction)
	}
	if h.cfg.MaxRetries != def.MaxRetries {
		t.Fatalf("MaxRetries = %d, want %d", h.cfg.MaxRetries, def.MaxRetries)
	}
}
