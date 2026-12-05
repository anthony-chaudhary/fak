//go:build cuda && awqcuda

package model

import (
	"unsafe"
)

/*
#cgo CFLAGS: -I${SRCDIR}/../compute
#cgo LDFLAGS: -L${SRCDIR}/../compute -lfakcuda -lcudart -lcublas -lstdc++ -lm
#include <stdlib.h>
#include "../compute/cuda_backend.h"
*/
import "C"

func awqUploadDeviceBuffers(qt *awqTensor, x []float32, yLen int) (dW, dScales, dX, dY unsafe.Pointer) {
	// Allocate device memory
	dW = C.fcuda_malloc(C.size_t(len(qt.raw)))
	dScales = C.fcuda_malloc(C.size_t(len(qt.scales) * 4))
	dX = C.fcuda_malloc(C.size_t(len(x) * 4))
	dY = C.fcuda_malloc(C.size_t(yLen * 4))

	// Copy data to device
	C.fcuda_h2d(dW, unsafe.Pointer(&qt.raw[0]), C.size_t(len(qt.raw)))
	C.fcuda_h2d(dScales, unsafe.Pointer(&qt.scales[0]), C.size_t(len(qt.scales)*4))
	C.fcuda_h2d(dX, unsafe.Pointer(&x[0]), C.size_t(len(x)*4))

	return dW, dScales, dX, dY
}

func awqFreeDeviceBuffers(dW, dScales, dX, dY unsafe.Pointer) {
	C.fcuda_free(dW)
	C.fcuda_free(dScales)
	C.fcuda_free(dX)
	C.fcuda_free(dY)
}

func awqMatRowsCUDA(qt *awqTensor, x []float32) []float32 {
	out, in := qt.out, qt.in
	y := make([]float32, out)

	if len(x) == 0 || out == 0 {
		return y
	}

	dW, dScales, dX, dY := awqUploadDeviceBuffers(qt, x, out)

	// Run AWQ GEMV kernel
	C.fcuda_awq_gemv((*C.uint8_t)(dW), (*C.float)(dScales), (*C.float)(dX), (*C.float)(dY), C.int(out), C.int(in))

	// Copy result back
	C.fcuda_d2h(unsafe.Pointer(&y[0]), dY, C.size_t(len(y)*4))

	awqFreeDeviceBuffers(dW, dScales, dX, dY)

	return y
}

// awqGemmCUDA computes Y = X @ AWQ^T on GPU for P tokens.
func awqGemmCUDA(qt *awqTensor, X []float32, P int) []float32 {
	out, in := qt.out, qt.in
	Y := make([]float32, P*out)

	if len(X) == 0 || out == 0 || P == 0 {
		return Y
	}

	dW, dScales, dX, dY := awqUploadDeviceBuffers(qt, X, P*out)

	// Run AWQ GEMM kernel
	C.fcuda_awq_gemm((*C.uint8_t)(dW), (*C.float)(dScales), (*C.float)(dX), (*C.float)(dY), C.int(out), C.int(in), C.int(P))

	// Copy result back
	C.fcuda_d2h(unsafe.Pointer(&Y[0]), dY, C.size_t(len(Y)*4))

	awqFreeDeviceBuffers(dW, dScales, dX, dY)

	return Y
}
