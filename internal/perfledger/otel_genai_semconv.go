package perfledger

// SemconvInstrumentKind identifies the OTel metric instrument type.
type SemconvInstrumentKind string

const (
	SemconvHistogram     SemconvInstrumentKind = "histogram"
	SemconvCounter       SemconvInstrumentKind = "counter"
	SemconvUpDownCounter SemconvInstrumentKind = "updowncounter"
	SemconvGauge         SemconvInstrumentKind = "gauge"
)

// OTelGenAISemconvEntry maps a benchmark metric tag to its OTel GenAI semantic
// convention name, unit, instrument kind, and histogram bucket boundaries.
type OTelGenAISemconvEntry struct {
	Tag              string                `json:"tag"`
	MetricName       string                `json:"metric_name"`
	Unit             string                `json:"unit"`
	Instrument       SemconvInstrumentKind `json:"instrument"`
	BucketBoundaries []float64             `json:"bucket_boundaries,omitempty"`
	Description      string                `json:"description"`
}

var otelGenAISemconvTable = []OTelGenAISemconvEntry{
	{
		Tag:              "time_to_first_token",
		MetricName:       "gen_ai.client.time_to_first_token",
		Unit:             "s",
		Instrument:       SemconvHistogram,
		BucketBoundaries: []float64{0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1, 2.5, 5, 7.5, 10},
		Description:      "Time to generate the first token for a successful GenAI request.",
	},
	{
		Tag:              "inter_token_latency",
		MetricName:       "gen_ai.client.time_per_output_token",
		Unit:             "s",
		Instrument:       SemconvHistogram,
		BucketBoundaries: []float64{0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1, 2.5},
		Description:      "Time between consecutive output tokens.",
	},
	{
		Tag:              "request_latency",
		MetricName:       "gen_ai.client.operation.duration",
		Unit:             "s",
		Instrument:       SemconvHistogram,
		BucketBoundaries: []float64{0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92},
		Description:      "End-to-end GenAI operation duration.",
	},
	{
		Tag:              "input_tokens",
		MetricName:       "gen_ai.client.token.usage",
		Unit:             "{token}",
		Instrument:       SemconvHistogram,
		BucketBoundaries: []float64{1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576},
		Description:      "Number of input tokens processed per GenAI operation.",
	},
	{
		Tag:              "output_tokens",
		MetricName:       "gen_ai.client.token.usage",
		Unit:             "{token}",
		Instrument:       SemconvHistogram,
		BucketBoundaries: []float64{1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576},
		Description:      "Number of output tokens generated per GenAI operation.",
	},
	{
		Tag:         "request_count",
		MetricName:  "gen_ai.client.operation.count",
		Unit:        "{request}",
		Instrument:  SemconvCounter,
		Description: "Total count of completed GenAI operations.",
	},
}

func cloneSemconvEntry(e OTelGenAISemconvEntry) OTelGenAISemconvEntry {
	if len(e.BucketBoundaries) > 0 {
		cp := make([]float64, len(e.BucketBoundaries))
		copy(cp, e.BucketBoundaries)
		e.BucketBoundaries = cp
	}
	return e
}

// LookupOTelGenAISemconvEntry looks up an OTel GenAI semconv entry by tag.
func LookupOTelGenAISemconvEntry(tag string) (OTelGenAISemconvEntry, bool) {
	for _, entry := range otelGenAISemconvTable {
		if entry.Tag == tag {
			return cloneSemconvEntry(entry), true
		}
	}
	return OTelGenAISemconvEntry{}, false
}

// AllOTelGenAISemconvEntries returns a copy of all OTel GenAI semconv entries.
func AllOTelGenAISemconvEntries() []OTelGenAISemconvEntry {
	out := make([]OTelGenAISemconvEntry, len(otelGenAISemconvTable))
	for i, entry := range otelGenAISemconvTable {
		out[i] = cloneSemconvEntry(entry)
	}
	return out
}
