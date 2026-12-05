//go:build cuda && cgo && fak_cuda_fp8_kv_qualification

package compute

/*
#include "cuda_kv_fp8_append.h"
*/
import "C"

func cudaKVFP8NativeAppendInput(in kvFP8AppendInput) C.fcuda_kv_fp8_append_input {
	return C.fcuda_kv_fp8_append_input{raw: (*C.float)(in.raw.ptr),
		key: (*C.float)(in.key.ptr), value: (*C.float)(in.value.ptr), bytes: C.size_t(in.raw.bytes)}
}

func (a *cudaKVFP8Adapter) appendOperations() kvFP8AppendOps {
	return kvFP8AppendOps{
		eager: a.operations(),
		validate: func(in kvFP8AppendInput, status kvFP8Allocation) int {
			native := cudaKVFP8NativeAppendInput(in)
			r := C.fcuda_kv_fp8_append_validate_owned(&native, C.int(in.raw.bytes/4), (*C.int)(status.ptr))
			a.observe(r)
			return a.selectedStatus(int(r.status), int(C.FCUDA_KV_FP8_PHASE_APPEND_VALIDATE))
		},
		ingest: func(dst [kvFP8Planes]kvFP8Allocation, prefix int, in kvFP8AppendInput, status kvFP8Allocation) int {
			native := cudaKVFP8NativeAppendInput(in)
			var destination C.fcuda_kv_fp8_append_destination
			for i, p := range dst {
				destination.plane[i] = p.ptr
				destination.bytes[i] = C.size_t(p.bytes)
			}
			r := C.fcuda_kv_fp8_append_ingest_owned(&destination, &native, C.int(prefix),
				C.int(in.tokens), C.int(4), C.int(in.contract.headDim), (*C.int)(status.ptr))
			a.observe(r)
			return a.selectedStatus(int(r.status), int(C.FCUDA_KV_FP8_PHASE_APPEND_INGEST))
		},
		stop: func(code int) { a.selectedStatus(code, int(C.FCUDA_KV_FP8_PHASE_APPEND_INGEST)) },
	}
}

// appendLocked is uncalled and qualification-only. It never acquires the
// non-reentrant ForwardExecutionOwner/cudaMu domain. Public model/serve routes,
// attention Q/output lifetime, complete opaque-view ingress, native fault
// bridging and build/device qualification remain separate activation gates.
func (a *cudaKVFP8Adapter) appendLocked(o *kvFP8Owner, first, tokens int, peakBudget int64,
	run func(*kvFP8AppendTransaction) error) error {
	if !a.owns(o) {
		return errKVFP8Owner
	}
	if err := o.usable(); err != nil {
		return err
	}
	if err := a.admitLocked(); err != nil {
		return err
	}
	return kvFP8AppendEager(o, first, tokens, peakBudget, a.appendOperations(), run)
}
