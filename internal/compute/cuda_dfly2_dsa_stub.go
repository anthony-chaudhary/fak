//go:build !(cuda && cgo)

// SPDX-License-Identifier: MIT

package compute

// CUDADFly2Available reports whether the CUDA DFly2 DSA kernels are compiled in.
func CUDADFly2Available() bool { return false }
