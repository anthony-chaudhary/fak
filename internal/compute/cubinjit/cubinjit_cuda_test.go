//go:build cuda && cgo

package cubinjit

/*
#cgo LDFLAGS: -lcuda
#include <cuda.h>
#include <stdint.h>
#include <stdlib.h>

static CUresult cubinjit_run_saxpy(const void *cubin, const char *name, const float *hx, float *hy, float alpha, uint32_t n) {
	CUresult r = cuInit(0);
	if (r != CUDA_SUCCESS) return r;
	CUdevice dev;
	r = cuDeviceGet(&dev, 0);
	if (r != CUDA_SUCCESS) return r;
	CUcontext ctx;
	r = cuCtxCreate(&ctx, 0, dev);
	if (r != CUDA_SUCCESS) return r;

	CUmodule mod = NULL;
	CUfunction fn = NULL;
	CUdeviceptr dx = 0, dy = 0;
	size_t bytes = (size_t)n * sizeof(float);

	r = cuModuleLoadData(&mod, cubin);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuModuleGetFunction(&fn, mod, name);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemAlloc(&dx, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemAlloc(&dy, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyHtoD(dx, hx, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyHtoD(dy, hy, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;

	void *args[] = { &dx, &dy, &alpha, &n };
	unsigned int threads = 256;
	unsigned int blocks = (n + threads - 1) / threads;
	r = cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, 0, args, NULL);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuCtxSynchronize();
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyDtoH(hy, dy, bytes);

cleanup:
	if (dx) cuMemFree(dx);
	if (dy) cuMemFree(dy);
	if (mod) cuModuleUnload(mod);
	cuCtxDestroy(ctx);
	return r;
}

static CUresult cubinjit_run_silu_mul(const void *cubin, const char *name, const float *hgate, const float *hup, float *hout, uint32_t n) {
	CUresult r = cuInit(0);
	if (r != CUDA_SUCCESS) return r;
	CUdevice dev;
	r = cuDeviceGet(&dev, 0);
	if (r != CUDA_SUCCESS) return r;
	CUcontext ctx;
	r = cuCtxCreate(&ctx, 0, dev);
	if (r != CUDA_SUCCESS) return r;

	CUmodule mod = NULL;
	CUfunction fn = NULL;
	CUdeviceptr dg = 0, du = 0, dout = 0;
	size_t bytes = (size_t)n * sizeof(float);

	r = cuModuleLoadData(&mod, cubin);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuModuleGetFunction(&fn, mod, name);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemAlloc(&dg, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemAlloc(&du, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemAlloc(&dout, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyHtoD(dg, hgate, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyHtoD(du, hup, bytes);
	if (r != CUDA_SUCCESS) goto cleanup;

	void *args[] = { &dg, &du, &dout, &n };
	unsigned int threads = 256;
	unsigned int blocks = (n + threads - 1) / threads;
	r = cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, 0, args, NULL);
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuCtxSynchronize();
	if (r != CUDA_SUCCESS) goto cleanup;
	r = cuMemcpyDtoH(hout, dout, bytes);

cleanup:
	if (dg) cuMemFree(dg);
	if (du) cuMemFree(du);
	if (dout) cuMemFree(dout);
	if (mod) cuModuleUnload(mod);
	cuCtxDestroy(ctx);
	return r;
}
*/
import "C"

import (
	"math"
	"testing"
	"unsafe"
)

func TestCUDALiveSAXPYAndSiLUMul(t *testing.T) {
	const n = 256
	t.Run("saxpy", func(t *testing.T) {
		k, err := Compile(BuildSAXPY(), CompileOptions{SM: 120, Vectorize128: true})
		if err != nil {
			t.Fatalf("Compile(saxpy): %v", err)
		}
		x := make([]float32, n)
		y := make([]float32, n)
		want := make([]float32, n)
		const alpha float32 = 2.5
		for i := 0; i < n; i++ {
			x[i] = float32(i) * 0.25
			y[i] = float32(i) * 0.5
			want[i] = alpha*x[i] + y[i]
		}
		cname := C.CString(k.Name)
		defer C.free(unsafe.Pointer(cname))
		res := C.cubinjit_run_saxpy(
			unsafe.Pointer(&k.Cubin[0]),
			cname,
			(*C.float)(unsafe.Pointer(&x[0])),
			(*C.float)(unsafe.Pointer(&y[0])),
			C.float(alpha),
			C.uint32_t(n),
		)
		if res != C.CUDA_SUCCESS {
			t.Fatalf("cuModuleLoadData/cuLaunchKernel saxpy failed: CUresult=%d", int(res))
		}
		for i := 0; i < n; i++ {
			if math.Abs(float64(y[i]-want[i])) > 1e-4 {
				t.Fatalf("saxpy[%d]=%v want %v", i, y[i], want[i])
			}
		}
	})

	t.Run("silu_mul", func(t *testing.T) {
		k, err := Compile(BuildSiLUMul(), CompileOptions{SM: 120, Vectorize128: true})
		if err != nil {
			t.Fatalf("Compile(silu_mul): %v", err)
		}
		gate := make([]float32, n)
		up := make([]float32, n)
		out := make([]float32, n)
		want := make([]float32, n)
		for i := 0; i < n; i++ {
			g := float32(i-128) * 0.05
			u := float32(i) * 0.1
			gate[i] = g
			up[i] = u
			silu := g / (1.0 + float32(math.Exp(float64(-g))))
			want[i] = silu * u
		}
		cname := C.CString(k.Name)
		defer C.free(unsafe.Pointer(cname))
		res := C.cubinjit_run_silu_mul(
			unsafe.Pointer(&k.Cubin[0]),
			cname,
			(*C.float)(unsafe.Pointer(&gate[0])),
			(*C.float)(unsafe.Pointer(&up[0])),
			(*C.float)(unsafe.Pointer(&out[0])),
			C.uint32_t(n),
		)
		if res != C.CUDA_SUCCESS {
			t.Fatalf("cuModuleLoadData/cuLaunchKernel silu_mul failed: CUresult=%d", int(res))
		}
		for i := 0; i < n; i++ {
			if math.Abs(float64(out[i]-want[i])) > 1e-3 {
				t.Fatalf("silu_mul[%d]=%v want %v", i, out[i], want[i])
			}
		}
	})
}
