package agent

import (
	"bytes"
	"testing"
)

func TestUnrealWave3ATIFExport(t *testing.T) {
	obs := BuildUnrealATIFObservation(3, 2, []byte("png-bytes"), "result")
	if obs.Schema != "atif/1.7" || obs.Sequence != 3 || obs.AvailableBeforeTurn != 2 {
		t.Fatalf("unexpected obs metadata: %+v", obs)
	}
	if obs.ImageSHA256 == "" || obs.CostUSD != nil {
		t.Fatalf("expected non-empty sha256 and nil cost_usd, got %+v", obs)
	}
	raw, err := obs.MarshalJSONLine()
	if err != nil {
		t.Fatalf("marshal error: %v", err)
	}
	if !bytes.Contains(raw, []byte(`"cost_usd":null`)) {
		t.Fatalf("expected honest null cost_usd in %s", raw)
	}
}
