package perfledger

import (
	"fmt"
	"math"
)

// DCGMFieldSpec defines the Prometheus-to-telemetry field mapping and unit
// scaling factor for a DCGM metric.
type DCGMFieldSpec struct {
	PromMetric  string
	FieldName   string
	Unit        string
	ScaleFactor float64
}

var dcgmFieldSpecs = map[string]DCGMFieldSpec{
	"DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION": {
		PromMetric:  "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION",
		FieldName:   "energy_consumption_mj",
		Unit:        "MJ",
		ScaleFactor: 1e-9, // mJ -> MJ
	},
	"DCGM_FI_DEV_FB_USED": {
		PromMetric:  "DCGM_FI_DEV_FB_USED",
		FieldName:   "gpu_memory_used_gb",
		Unit:        "GB",
		ScaleFactor: 1048576.0 / 1e9, // MiB -> GB
	},
	"DCGM_FI_DEV_FB_FREE": {
		PromMetric:  "DCGM_FI_DEV_FB_FREE",
		FieldName:   "gpu_memory_free_gb",
		Unit:        "GB",
		ScaleFactor: 1048576.0 / 1e9, // MiB -> GB
	},
	"DCGM_FI_PROF_SM_ACTIVE": {
		PromMetric:  "DCGM_FI_PROF_SM_ACTIVE",
		FieldName:   "sm_active_pct",
		Unit:        "%",
		ScaleFactor: 100.0, // ratio (0..1) -> %
	},
	"DCGM_FI_PROF_SM_OCCUPANCY": {
		PromMetric:  "DCGM_FI_PROF_SM_OCCUPANCY",
		FieldName:   "sm_occupancy_pct",
		Unit:        "%",
		ScaleFactor: 100.0, // ratio (0..1) -> %
	},
	"DCGM_FI_DEV_GPU_UTIL": {
		PromMetric:  "DCGM_FI_DEV_GPU_UTIL",
		FieldName:   "gpu_utilization_pct",
		Unit:        "%",
		ScaleFactor: 1.0,
	},
	"DCGM_FI_DEV_POWER_USAGE": {
		PromMetric:  "DCGM_FI_DEV_POWER_USAGE",
		FieldName:   "gpu_power_w",
		Unit:        "W",
		ScaleFactor: 1.0,
	},
	"DCGM_FI_DEV_XID_ERRORS": {
		PromMetric:  "DCGM_FI_DEV_XID_ERRORS",
		FieldName:   "xid_errors",
		Unit:        "count",
		ScaleFactor: 1.0,
	},
}

// DCGMPromSample represents a single raw DCGM Prometheus sample.
type DCGMPromSample struct {
	MetricName  string  `json:"metric_name"`
	GPU         string  `json:"gpu"`
	UUID        string  `json:"uuid"`
	TimestampMS int64   `json:"timestamp_ms"`
	Value       float64 `json:"value"`
}

// DCGMTelemetryPoint represents a normalized, scaled DCGM telemetry point.
type DCGMTelemetryPoint struct {
	FieldName   string  `json:"field_name"`
	Unit        string  `json:"unit"`
	GPU         string  `json:"gpu"`
	UUID        string  `json:"uuid"`
	TimestampMS int64   `json:"timestamp_ms"`
	Value       float64 `json:"value"`
}

// LookupDCGMFieldSpec returns the mapping spec for a DCGM Prometheus metric name.
func LookupDCGMFieldSpec(promMetric string) (DCGMFieldSpec, bool) {
	spec, ok := dcgmFieldSpecs[promMetric]
	return spec, ok
}

// NormalizeDCGMPromSamples maps raw DCGM Prometheus samples to scaled
// telemetry points, skipping unknown metrics and non-finite values, and
// deduplicating repeated (field, gpu, uuid, timestamp_ms) scrapes.
func NormalizeDCGMPromSamples(samples []DCGMPromSample) []DCGMTelemetryPoint {
	if len(samples) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(samples))
	out := make([]DCGMTelemetryPoint, 0, len(samples))
	for _, s := range samples {
		if math.IsNaN(s.Value) || math.IsInf(s.Value, 0) {
			continue
		}
		spec, ok := dcgmFieldSpecs[s.MetricName]
		if !ok {
			continue
		}
		dedupKey := fmt.Sprintf("%s|%s|%s|%d", spec.FieldName, s.GPU, s.UUID, s.TimestampMS)
		if _, dup := seen[dedupKey]; dup {
			continue
		}
		seen[dedupKey] = struct{}{}
		out = append(out, DCGMTelemetryPoint{
			FieldName:   spec.FieldName,
			Unit:        spec.Unit,
			GPU:         s.GPU,
			UUID:        s.UUID,
			TimestampMS: s.TimestampMS,
			Value:       s.Value * spec.ScaleFactor,
		})
	}
	return out
}
