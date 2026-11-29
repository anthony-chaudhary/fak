package radixkv

import "errors"

var (
	ErrDirectReadNilSlot      = errors.New("radixkv: direct demand read target slot is nil")
	ErrDirectReadSizeMismatch = errors.New("radixkv: direct demand read source size exceeds slot")
)

// DirectDemandReadResult records that a miss read went straight from host scratch
// into the destination slot without an intermediate staging scatter or extra sync.
type DirectDemandReadResult struct {
	BytesCopied int
	UsedStaging bool
	ExtraSyncs  int
}

// DirectDemandReadIntoSlot copies a demand-read payload directly from host scratch
// into a shared-storage destination slot, avoiding staging and scatter overhead.
func DirectDemandReadIntoSlot(dstSlot, hostScratch []byte) (DirectDemandReadResult, error) {
	if dstSlot == nil {
		return DirectDemandReadResult{}, ErrDirectReadNilSlot
	}
	if len(hostScratch) > len(dstSlot) {
		return DirectDemandReadResult{}, ErrDirectReadSizeMismatch
	}
	n := copy(dstSlot, hostScratch)
	return DirectDemandReadResult{
		BytesCopied: n,
		UsedStaging: false,
		ExtraSyncs:  0,
	}, nil
}
