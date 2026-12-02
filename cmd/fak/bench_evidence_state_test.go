package main

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/bench"
)

// fak-test:runtime fast est=50ms lane=default
func TestBenchEvidenceStateReceipt(t *testing.T) {
	baseline := bench.EvidenceObservation{Successes: 95, Samples: 100, Counterexamples: 2, CounterexampleIDs: []string{"known-inversion", "known-timeout"}}
	for _, tt := range []struct {
		name      string
		candidate bench.EvidenceObservation
		baseline  *bench.EvidenceObservation
		exit      int
	}{
		{
			name:      "certified",
			candidate: baseline,
			exit:      0,
		},
		{
			name:      "lost coverage",
			candidate: bench.EvidenceObservation{Successes: 100, Samples: 100},
			baseline:  &baseline,
			exit:      1,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			wantRequest := bench.EvidenceRequest{
				Metric: "judge agreement", Target: .8, Candidate: tt.candidate, Baseline: tt.baseline,
			}
			wire := map[string]any{
				"schema": benchEvidenceRequestSchema, "metric": wantRequest.Metric,
				"target": wantRequest.Target, "candidate": tt.candidate,
			}
			if tt.baseline != nil {
				wire["baseline"] = tt.baseline
			}
			raw, err := json.Marshal(wire)
			if err != nil {
				t.Fatal(err)
			}
			var out, diagnostic bytes.Buffer
			if code := runBenchEvidenceState(bytes.NewReader(raw), &out, &diagnostic, nil); code != tt.exit {
				t.Fatalf("exit=%d want=%d, output=%s, diagnostics=%s", code, tt.exit, &out, &diagnostic)
			}
			var got bench.EvidenceReceipt
			if err := json.Unmarshal(out.Bytes(), &got); err != nil {
				t.Fatal(err)
			}
			want := bench.AssessEvidence(wantRequest)
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("receipt does not match assessment for input %+v: %s", wantRequest, &out)
			}
		})
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestBenchEvidenceStateRefusesAmbiguousJSON(t *testing.T) {
	const valid = `{"schema":"fak.bench-evidence-request/1","metric":"judge","target":0.8,"candidate":{"successes":95,"samples":100,"counterexamples":1,"counterexample_ids":["known-inversion"]}}`
	for _, tt := range []struct {
		name string
		in   string
		want string
	}{
		{"duplicate", strings.Replace(valid, `"samples":100`, `"samples":100,"samples":101`, 1), "unique field names"},
		{"case alias", strings.Replace(valid, `"samples":100`, `"samples":100,"Samples":101`, 1), "unknown field"},
		{"missing coverage", strings.Replace(valid, `,"counterexamples":1`, "", 1), "missing field"},
		{"null count", strings.Replace(valid, `"counterexamples":1`, `"counterexamples":null`, 1), "is null"},
		{"null coverage identities", strings.Replace(valid, `["known-inversion"]`, `null`, 1), "is null"},
		{"trailing object", valid + "{}", "one JSON object"},
		{"unknown schema", strings.Replace(valid, "request/1", "request/2", 1), "expected schema"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var out, diagnostic bytes.Buffer
			code := runBenchEvidenceState(strings.NewReader(tt.in), &out, &diagnostic, nil)
			if code != 2 || out.Len() != 0 || !strings.Contains(diagnostic.String(), tt.want) {
				t.Fatalf("exit=%d, output=%s, diagnostics=%s", code, &out, &diagnostic)
			}
		})
	}
}
