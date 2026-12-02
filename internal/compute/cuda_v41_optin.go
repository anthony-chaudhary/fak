// SPDX-License-Identifier: Apache-2.0
package compute

import "os"

// V4.1 CUDA candidate admission is default-off. Every tag and -D define stays
// compiled; each runtime admission point below answers with the plain-build
// result unless its own opt-in env is exactly "on".
//
// The grouped-union switch (FAK_CUDA_V41_GROUPED_UNION) implies none of these
// gates. Its grouped GEMV is gated by its own switch (cuda_v41_routed_group.go)
// and is bit-identical to the host GEMV. The device routed SwiGLU and BF16
// publish seams compute with different numerics (expf, __fdiv_rn, BF16
// rounding), so the union cohort runs only when both are opted in explicitly;
// see V41DeviceRouteOptedIn and the model-side cohort gate.
const (
	v41EnvBF16Publish  = "FAK_CUDA_V41_BF16_PUBLISH"
	v41EnvRoutedSwiGLU = "FAK_CUDA_V41_ROUTED_SWIGLU"
	v41EnvRoutedLayer  = "FAK_CUDA_V41_ROUTED_LAYER"
	v41EnvDeferredRead = "FAK_CUDA_V41_DEFERRED_READ"
	v41EnvGroupedUnion = "FAK_CUDA_V41_GROUPED_UNION"
)

// v41OptIn reports whether the named V4.1 opt-in env is exactly "on".
func v41OptIn(name string) bool { return os.Getenv(name) == "on" }

// v41UnionEnabled reports the grouped-union switch.
func v41UnionEnabled() bool { return v41OptIn(v41EnvGroupedUnion) }

// V41DeviceRouteOptedIn reports whether the device routed SwiGLU and the BF16
// publish seams are both opted in by their own envs. Model code consults it
// before offering the grouped-union cohort, which dispatches through both.
func V41DeviceRouteOptedIn() bool { return v41RoutedSwiGLUAdmitted() && v41BF16PublishAdmitted() }

// v41BF16PublishAdmitted gates the BF16 publication backend and the tail-RoPE
// BF16 state probe.
func v41BF16PublishAdmitted() bool { return v41OptIn(v41EnvBF16Publish) }

// v41RoutedSwiGLUAdmitted gates the routed SwiGLU backend.
func v41RoutedSwiGLUAdmitted() bool { return v41OptIn(v41EnvRoutedSwiGLU) }

// v41RoutedLayerAdmitted gates the routed-layer qualification seam, the routed
// id/fused capability probes, and the routed deferred status.
func v41RoutedLayerAdmitted() bool { return v41OptIn(v41EnvRoutedLayer) }

// v41DeferredReadAdmitted gates the model-facing deferred status provider.
func v41DeferredReadAdmitted() bool { return v41OptIn(v41EnvDeferredRead) }
