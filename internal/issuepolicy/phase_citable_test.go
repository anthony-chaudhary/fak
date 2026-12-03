package issuepolicy

import (
	"strings"
	"testing"
)

func TestPhaseCitable(t *testing.T) {
	cases := []struct {
		name, in, wantReason string
	}{
		{"conflated agentic", "The M3 Pro sustains 88 tok/s prefill, so 88 tokens per second for agentic work.", "PREFILL_AS_DECODE"},
		{"conflated decode", "Prefill plateau of 88.13 tok/s is our decode throughput.", "PREFILL_AS_DECODE"},
		{"untagged", "Local serving runs at 88 tok/s.", "UNTAGGED_PHASE"},
		{"prefill tagged", "Prefill phase plateau: 88.13 tok/s at P=512 (n_gen=0).", ""},
		{"prefill disclaimed", "Prefill 88.13 tok/s; this is not decode or agentic throughput.", ""},
		{"decode tagged", "Decode: 1.22 tok/s post-TTFT.", ""},
		{"no figure", "Prefill and decode are separate claimable units.", ""},
	}
	for _, c := range cases {
		ok, reason := PhaseCitable(c.in)
		if (c.wantReason == "") != ok || !strings.HasPrefix(reason, c.wantReason) {
			t.Errorf("%s: ok=%v reason=%q, want reason prefix %q", c.name, ok, reason, c.wantReason)
		}
	}
}
