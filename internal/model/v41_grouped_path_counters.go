package model

import (
	"expvar"
	"os"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const v41GroupedPathVar = "fak_v41_grouped_paths"

type v41UnionDecline int

const (
	v41UnionDeclineEnvOff v41UnionDecline = iota
	v41UnionDeclineDtype
	v41UnionDeclineNoSwigluPanel
	v41UnionDeclineNoDownPanel
	v41UnionDeclineNoOptions
	v41UnionDeclineRowsLT2
	v41UnionDeclineOther
	v41UnionDeclineCurrentNeChunkStart
	v41UnionDeclineTilePresent
	v41UnionDeclineNoGroupBackend
	v41UnionDeclineRowsOutOfRange
	v41UnionDeclineNilBackend
	v41UnionDeclineGroupGatherMissing
	v41UnionDeclineDeviceRouteOff
	v41UnionDeclineCount
)

// v41GroupedMaxRows is the grouped-union row ceiling (CUDA grid.y, cudaIQGEMVMaxTokens).
const v41GroupedMaxRows = 65535

var v41UnionDeclineNames = [v41UnionDeclineCount]string{
	v41UnionDeclineEnvOff:              "env_off",
	v41UnionDeclineDtype:               "dtype",
	v41UnionDeclineNoSwigluPanel:       "no_swiglu_panel",
	v41UnionDeclineNoDownPanel:         "no_down_panel",
	v41UnionDeclineNoOptions:           "no_options",
	v41UnionDeclineRowsLT2:             "rows_lt2",
	v41UnionDeclineOther:               "other",
	v41UnionDeclineCurrentNeChunkStart: "current_ne_chunkstart",
	v41UnionDeclineTilePresent:         "tile_present",
	v41UnionDeclineNoGroupBackend:      "no_group_backend",
	v41UnionDeclineRowsOutOfRange:      "rows_out_of_range",
	v41UnionDeclineNilBackend:          "nil_backend",
	v41UnionDeclineGroupGatherMissing:  "group_gather_missing",
	v41UnionDeclineDeviceRouteOff:      "device_route_off",
}

type v41GroupedPathCounters struct {
	unionProjections atomic.Int64
	unionChunks      atomic.Int64
	historicalChunks atomic.Int64
	perRowMatMuls    atomic.Int64
	unionPerRowGate  atomic.Int64
	unionPerRowUp    atomic.Int64
	unionPerRowDown  atomic.Int64
	declines         [v41UnionDeclineCount]atomic.Int64
}

var v41GroupedPaths v41GroupedPathCounters

func init() {
	expvar.Publish(v41GroupedPathVar, expvar.Func(func() any { return v41GroupedPathSnapshot() }))
}

func v41UnionCohortAdmitted() bool {
	if !v41GroupedUnionEnvOn() || compute.V41DeviceRouteOptedIn() {
		return true
	}
	v41NoteUnionDecline(v41UnionDeclineDeviceRouteOff)
	return false
}

func v41GroupedUnionEnvOn() bool {
	return os.Getenv("FAK_CUDA_V41_GROUPED_UNION") == "on"
}

func v41NoteUnionDecline(reason v41UnionDecline) {
	v41GroupedPaths.declines[reason].Add(1)
}

func v41UnionDeclined(union bool, reason v41UnionDecline) bool {
	if union {
		v41NoteUnionDecline(reason)
	}
	return false
}

func v41UnionGroupedDtype(dtype compute.Dtype) bool {
	return dtype == compute.IQ2_XXS || dtype == compute.IQ2_XS || dtype == compute.IQ1_M
}

func v41UnionSupportDecline(dtype compute.Dtype, rows int) v41UnionDecline {
	switch {
	case !v41GroupedUnionEnvOn():
		return v41UnionDeclineEnvOff
	case !v41UnionGroupedDtype(dtype):
		return v41UnionDeclineDtype
	case rows < 1 || rows > v41GroupedMaxRows:
		return v41UnionDeclineRowsOutOfRange
	default:
		return v41UnionDeclineNilBackend
	}
}

func v41CountProjection(t compute.Tensor, err error) (compute.Tensor, error) {
	if err == nil {
		v41GroupedPaths.unionProjections.Add(1)
	}
	return t, err
}

func v41CountPerRowMatMul(t compute.Tensor) compute.Tensor {
	v41GroupedPaths.perRowMatMuls.Add(1)
	return t
}

func v41NoteUnionPerRowGate() { v41GroupedPaths.unionPerRowGate.Add(1) }
func v41NoteUnionPerRowUp()   { v41GroupedPaths.unionPerRowUp.Add(1) }
func v41NoteUnionPerRowDown() { v41GroupedPaths.unionPerRowDown.Add(1) }

func v41NoteUnionChunk() {
	v41GroupedPaths.unionChunks.Add(1)
}

func v41NoteHistoricalChunk() {
	v41GroupedPaths.historicalChunks.Add(1)
}

func V41GroupedPathSnapshot() map[string]int64 { return v41GroupedPathSnapshot() }

func v41GroupedPathSnapshot() map[string]int64 {
	out := map[string]int64{
		"union_projections": v41GroupedPaths.unionProjections.Load(),
		"union_chunks":      v41GroupedPaths.unionChunks.Load(),
		"historical_chunks": v41GroupedPaths.historicalChunks.Load(),
		"per_row_matmul":    v41GroupedPaths.perRowMatMuls.Load(),

		"union_projection_per_row_gate": v41GroupedPaths.unionPerRowGate.Load(),
		"union_projection_per_row_up":   v41GroupedPaths.unionPerRowUp.Load(),
		"union_projection_per_row_down": v41GroupedPaths.unionPerRowDown.Load(),
	}
	for i := range v41GroupedPaths.declines {
		out["union_decline_"+v41UnionDeclineNames[i]] = v41GroupedPaths.declines[i].Load()
	}
	return out
}
