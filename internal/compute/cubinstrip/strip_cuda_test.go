//go:build cuda && cgo && linux

package cubinstrip

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>

typedef int cu_result_t;
typedef int cu_device_t;
typedef void* cu_context_t;
typedef void* cu_module_t;
typedef void* cu_function_t;

typedef cu_result_t (*pfn_cuInit)(unsigned int);
typedef cu_result_t (*pfn_cuDeviceGet)(cu_device_t*, int);
typedef cu_result_t (*pfn_cuDevicePrimaryCtxRetain)(cu_context_t*, cu_device_t);
typedef cu_result_t (*pfn_cuCtxSetCurrent)(cu_context_t);
typedef cu_result_t (*pfn_cuModuleLoadData)(cu_module_t*, const void*);
typedef cu_result_t (*pfn_cuModuleGetFunction)(cu_function_t*, cu_module_t, const char*);
typedef cu_result_t (*pfn_cuModuleUnload)(cu_module_t);

static int cubinstrip_load_and_resolve(const void* image, const char* kernel_name, int* out_stage) {
	void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
	if (!lib) {
		*out_stage = 1;
		return -1;
	}
	pfn_cuInit fn_init = (pfn_cuInit)dlsym(lib, "cuInit");
	pfn_cuDeviceGet fn_dev = (pfn_cuDeviceGet)dlsym(lib, "cuDeviceGet");
	pfn_cuDevicePrimaryCtxRetain fn_ctx = (pfn_cuDevicePrimaryCtxRetain)dlsym(lib, "cuDevicePrimaryCtxRetain");
	pfn_cuCtxSetCurrent fn_set = (pfn_cuCtxSetCurrent)dlsym(lib, "cuCtxSetCurrent");
	pfn_cuModuleLoadData fn_load = (pfn_cuModuleLoadData)dlsym(lib, "cuModuleLoadData");
	pfn_cuModuleGetFunction fn_get = (pfn_cuModuleGetFunction)dlsym(lib, "cuModuleGetFunction");
	pfn_cuModuleUnload fn_unload = (pfn_cuModuleUnload)dlsym(lib, "cuModuleUnload");
	if (!fn_init || !fn_dev || !fn_ctx || !fn_set || !fn_load || !fn_get || !fn_unload) {
		*out_stage = 2;
		return -1;
	}
	cu_result_t rc = fn_init(0);
	if (rc != 0) {
		*out_stage = 3;
		return rc;
	}
	cu_device_t dev = 0;
	rc = fn_dev(&dev, 0);
	if (rc != 0) {
		*out_stage = 4;
		return rc;
	}
	cu_context_t ctx = NULL;
	rc = fn_ctx(&ctx, dev);
	if (rc != 0) {
		*out_stage = 5;
		return rc;
	}
	rc = fn_set(ctx);
	if (rc != 0) {
		*out_stage = 6;
		return rc;
	}
	cu_module_t mod = NULL;
	rc = fn_load(&mod, image);
	if (rc != 0) {
		*out_stage = 7;
		return rc;
	}
	cu_function_t fn = NULL;
	rc = fn_get(&fn, mod, kernel_name);
	fn_unload(mod);
	if (rc != 0) {
		*out_stage = 8;
		return rc;
	}
	*out_stage = 0;
	return 0;
}
*/
import "C"

import (
	"os"
	"testing"
	"unsafe"
)

func TestCUDACuModuleLoadDataParity(t *testing.T) {
	fixturePath := os.Getenv("FAK_CUBIN_FIXTURE")
	if fixturePath == "" {
		t.Skip("FAK_CUBIN_FIXTURE not set")
	}
	raw, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	res, err := Strip(raw)
	if err != nil {
		t.Fatalf("Strip: %v", err)
	}
	if len(res.Manifest.Kernels) == 0 {
		t.Fatalf("expected at least one kernel in manifest")
	}
	kernelName := C.CString(res.Manifest.Kernels[0].Kernel)
	defer C.free(unsafe.Pointer(kernelName))

	var origStage C.int
	origRC := C.cubinstrip_load_and_resolve(unsafe.Pointer(&raw[0]), kernelName, &origStage)
	if origStage == 1 || origStage == 3 || origStage == 4 {
		t.Skipf("CUDA driver unavailable (stage=%d rc=%d)", int(origStage), int(origRC))
	}
	if origRC != 0 {
		t.Fatalf("original cubin cuModuleLoadData failed: stage=%d rc=%d", int(origStage), int(origRC))
	}

	var strippedStage C.int
	strippedRC := C.cubinstrip_load_and_resolve(unsafe.Pointer(&res.Data[0]), kernelName, &strippedStage)
	if strippedRC != 0 {
		t.Fatalf("stripped cubin cuModuleLoadData failed: stage=%d rc=%d", int(strippedStage), int(strippedRC))
	}
}
