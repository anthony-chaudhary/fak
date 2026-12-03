package perfledger

import "testing"

func TestAIPerfMetrics25LookupAndImmutability(t *testing.T) {
	ttft, ok := LookupOTelGenAISemconvEntry("time_to_first_token")
	if !ok {
		t.Fatalf("expected time_to_first_token entry to exist")
	}
	if ttft.MetricName != "gen_ai.client.time_to_first_token" || ttft.Unit != "s" || ttft.Instrument != SemconvHistogram {
		t.Fatalf("unexpected TTFT semconv entry: %+v", ttft)
	}
	if len(ttft.BucketBoundaries) == 0 {
		t.Fatalf("expected non-empty TTFT bucket boundaries")
	}

	// Mutating the returned slice must not affect subsequent lookups.
	origFirst := ttft.BucketBoundaries[0]
	ttft.BucketBoundaries[0] = 999.0
	ttftAgain, _ := LookupOTelGenAISemconvEntry("time_to_first_token")
	if ttftAgain.BucketBoundaries[0] != origFirst {
		t.Fatalf("table mutated through returned slice: got %v want %v", ttftAgain.BucketBoundaries[0], origFirst)
	}
}

func TestAIPerfMetrics25AllEntriesAndUnknown(t *testing.T) {
	if _, ok := LookupOTelGenAISemconvEntry("nonexistent_tag"); ok {
		t.Fatalf("expected false for unknown tag")
	}
	all := AllOTelGenAISemconvEntries()
	if len(all) < 5 {
		t.Fatalf("expected at least 5 semconv entries, got %d", len(all))
	}
	for _, entry := range all {
		if entry.Tag == "" || entry.MetricName == "" || entry.Unit == "" || entry.Instrument == "" {
			t.Fatalf("incomplete semconv entry: %+v", entry)
		}
		if entry.Instrument == SemconvHistogram && len(entry.BucketBoundaries) == 0 {
			t.Fatalf("histogram entry %q missing bucket boundaries", entry.Tag)
		}
	}
}
