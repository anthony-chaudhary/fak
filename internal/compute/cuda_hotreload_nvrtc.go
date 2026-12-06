//go:build cuda && cgo

package compute

/* #include "cuda_backend.h" */
import "C"

import (
	"fmt"
	"strings"
	"sync"
	"unsafe"
)

var nvrtcInitMu sync.Mutex

func nvrtcArchFlag(arch string) string {
	arch = strings.TrimSpace(arch)
	if arch == "" {
		return ""
	}
	if strings.HasPrefix(arch, "sm_") {
		arch = "compute_" + strings.TrimPrefix(arch, "sm_")
	}
	return "--gpu-architecture=" + arch
}

func compilePTXViaNVRTC(src []byte, arch string) ([]byte, error) {
	nvrtcInitMu.Lock()
	avail := C.fcuda_nvrtc_init()
	nvrtcInitMu.Unlock()
	if avail == 0 {
		return nil, errNVRTCUnavailable
	}

	cSrc := C.CString(string(src))
	defer C.fcuda_nvrtc_free(unsafe.Pointer(cSrc))

	var cArch *C.char
	if flag := nvrtcArchFlag(arch); flag != "" {
		cArch = C.CString(flag)
		defer C.fcuda_nvrtc_free(unsafe.Pointer(cArch))
	}

	var outPTX *C.char
	var outLen C.size_t
	var outLog *C.char
	rc := C.fcuda_nvrtc_compile(cSrc, cArch, &outPTX, &outLen, &outLog)
	if outLog != nil {
		defer C.fcuda_nvrtc_free(unsafe.Pointer(outLog))
	}
	if outPTX != nil {
		defer C.fcuda_nvrtc_free(unsafe.Pointer(outPTX))
	}
	if rc == -1 {
		return nil, errNVRTCUnavailable
	}
	if rc != 0 {
		msg := ""
		if outLog != nil {
			msg = strings.TrimSpace(C.GoString(outLog))
		}
		if msg != "" {
			return nil, fmt.Errorf("nvrtc compile failed (code %d): %s", int(rc), msg)
		}
		return nil, fmt.Errorf("nvrtc compile failed (code %d)", int(rc))
	}
	if outPTX == nil || outLen == 0 {
		return nil, fmt.Errorf("nvrtc produced empty ptx")
	}
	return C.GoBytes(unsafe.Pointer(outPTX), C.int(outLen)), nil
}
