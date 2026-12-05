package perfledger

import "testing"

func TestAIPerfMetrics12GoodputWiring(t *testing.T) {
	slos, err := NewGoodputSLOs(map[string]float64{
		GoodputTagTTFT:      0.5, // 500ms after DisplayToInternal=1000
		GoodputTagDecodeTPS: 40,  // LargerIsBetter=true
	}, RecordGoodputMetrics())
	if err != nil {
		t.Fatalf("NewGoodputSLOs: %v", err)
	}

	records := []Record{
		{TTFTMS: 300, DecodeTPS: 55},                 // good
		{TTFTMS: 600, DecodeTPS: 55},                 // fails ttft
		{TTFTMS: 300, DecodeTPS: 25},                 // fails decode_tps (LargerIsBetter)
		{TTFTMS: 300, DecodeTPS: 55, Error: "abort"}, // errored -> fails both
	}

	summary := EvaluateGoodput(records, slos, 2.0)
	if !summary.Configured {
		t.Fatal("expected Configured=true")
	}
	if summary.TotalRecords != 4 || summary.GoodRecords != 1 {
		t.Fatalf("unexpected counts: %+v", summary)
	}
	if summary.GoodputRatio != 0.25 {
		t.Fatalf("expected GoodputRatio=0.25, got %v", summary.GoodputRatio)
	}
	if summary.GoodputRPS != 0.5 {
		t.Fatalf("expected GoodputRPS=0.5, got %v", summary.GoodputRPS)
	}
	if summary.PerSLOPassCounts[GoodputTagTTFT] != 2 || summary.PerSLOPassCounts[GoodputTagDecodeTPS] != 2 {
		t.Fatalf("unexpected PerSLOPassCounts: %+v", summary.PerSLOPassCounts)
	}
}

func TestAIPerfMetrics12MissingTagAndEmptySLOs(t *testing.T) {
	if _, err := NewGoodputSLOs(map[string]float64{"unknown_tag": 1.0}, RecordGoodputMetrics()); err == nil {
		t.Fatal("expected error for unknown tag")
	}

	summary := EvaluateGoodput([]Record{{TTFTMS: 100}}, nil, 1.0)
	if summary.Configured || summary.GoodRecords != 0 {
		t.Fatalf("expected unconfigured zero summary, got %+v", summary)
	}
}
