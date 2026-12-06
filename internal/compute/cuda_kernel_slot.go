//go:build cuda && cgo

package compute

// #include "cuda_backend.h"
import "C"

import (
	"errors"
	"fmt"
	"sync/atomic"
	"unsafe"
)

const HotKernelArgmaxF32 = "argmax_f32"

var cudaArgmaxSlot = NewHotKernelSlot(HotKernelArgmaxF32)

type cudaPTXModule struct {
	lib      unsafe.Pointer
	kern     unsafe.Pointer
	unloaded atomic.Bool
}

func (m *cudaPTXModule) Unload() error {
	if !m.unloaded.CompareAndSwap(false, true) {
		return nil
	}
	if rc := int(C.fcuda_kslot_unload(m.lib)); rc != 0 {
		return fmt.Errorf("cuda: cudaLibraryUnload rc=%d", rc)
	}
	return nil
}

func cudaLoadPTX(image []byte, entry string) (*cudaPTXModule, error) {
	if int(C.fcuda_kslot_supported()) == 0 {
		return nil, errors.New("cuda: runtime library API requires CUDA 12+")
	}
	if len(image) == 0 || entry == "" {
		return nil, errors.New("cuda: empty PTX image or entry")
	}
	buf := C.CBytes(append(append([]byte(nil), image...), 0))
	defer C.free(buf)
	ce := C.CString(entry)
	defer C.free(unsafe.Pointer(ce))
	var lib, kern unsafe.Pointer
	cudaMu.Lock()
	rc := int(C.fcuda_kslot_load(buf, ce, &lib, &kern))
	cudaMu.Unlock()
	if rc != 0 {
		return nil, fmt.Errorf("cuda: load PTX entry %q rc=%d", entry, rc)
	}
	return &cudaPTXModule{lib: lib, kern: kern}, nil
}

func cudaPTXArgmaxLocked(m *cudaPTXModule, logits unsafe.Pointer, n int) (int, error) {
	idx := int(C.fcuda_kslot_argmax_f32(m.kern, (*C.float)(logits), C.int(n)))
	if idx < 0 {
		return -1, fmt.Errorf("cuda: slot argmax rc=%d", idx)
	}
	return idx, nil
}

func syncCUDAArgmaxSlotBinding(mod HotKernelModule) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_graph_reset()
	if mod == nil {
		_ = C.fcuda_hotreload_bind_slot(C.FCUDA_HR_ARGMAX, nil, nil, 0, 0)
		atomic.AddUint64(&cudaHRGraphGeneration, 1)
		return
	}
	if m, ok := mod.(*cudaPTXModule); ok {
		_ = C.fcuda_hotreload_bind_slot(C.FCUDA_HR_ARGMAX, m.lib, m.kern, 256, 0)
		atomic.AddUint64(&cudaHRGraphGeneration, 1)
	}
}

func (c *cudaBackend) slotArgmaxLocked(logits Tensor) (int, bool) {
	id := -1
	var lerr error
	armed := cudaArgmaxSlot.With(func(mod HotKernelModule) {
		id, lerr = cudaPTXArgmaxLocked(mod.(*cudaPTXModule), unsafe.Pointer(c.cf(logits)), logits.Numel())
	})
	if !armed {
		return 0, false
	}
	if lerr != nil {
		panic(&CUDAOpError{Op: "Argmax", Site: "kernel-slot", Msg: lerr.Error()})
	}
	return id, true
}

type cudaArgmaxStager struct{}

func (cudaArgmaxStager) Slot() *HotKernelSlot { return cudaArgmaxSlot }

func (cudaArgmaxStager) Stage(image []byte, entry string) (*HotKernelCandidate, error) {
	be, ok := Lookup("cuda")
	if !ok {
		return nil, errors.New("cuda: backend not registered")
	}
	c, ok := be.(*cudaBackend)
	if !ok {
		return nil, fmt.Errorf("cuda: unexpected backend type %T", be)
	}
	mod, err := cudaLoadPTX(image, entry)
	if err != nil {
		return nil, err
	}
	run := func(v []float32, cand bool) (int, error) {
		host := NewF32(Default(), []int{len(v)}, v)
		dev := c.UploadClass(host, F32, MemoryActivation, "upload-kslot-probe")
		defer c.Free(dev)
		if !cand {
			cudaMu.Lock()
			defer cudaMu.Unlock()
			id := int(C.fcuda_argmax_f32(c.cf(dev), C.int(len(v))))
			if id < 0 {
				return -1, fmt.Errorf("incumbent argmax rc=%d", id)
			}
			return id, nil
		}
		cudaMu.Lock()
		defer cudaMu.Unlock()
		return cudaPTXArgmaxLocked(mod, unsafe.Pointer(c.cf(dev)), len(v))
	}
	parity := CheckArgmaxParity(ArgmaxParityProbes(),
		func(v []float32) (int, error) { return run(v, false) },
		func(v []float32) (int, error) { return run(v, true) })
	return NewHotKernelCandidate(cudaArgmaxSlot, mod, image, parity), nil
}

func init() {
	cudaArgmaxSlot.onSwap = syncCUDAArgmaxSlotBinding
	RegisterHotKernelStager(HotKernelArgmaxF32, cudaArgmaxStager{})
}
