package radixkv

import (
	"bytes"
	"errors"
	"testing"
)

func TestSlotstreamExtraDirectDemandRead(t *testing.T) {
	slot := make([]byte, 16)
	scratch := []byte("direct-kv-chunk!")
	res, err := DirectDemandReadIntoSlot(slot, scratch)
	if err != nil {
		t.Fatalf("DirectDemandReadIntoSlot err=%v", err)
	}
	if res.BytesCopied != len(scratch) || res.UsedStaging || res.ExtraSyncs != 0 {
		t.Fatalf("unexpected result=%+v", res)
	}
	if !bytes.Equal(slot, scratch) {
		t.Fatalf("slot=%q, want %q", slot, scratch)
	}
	if _, err := DirectDemandReadIntoSlot(nil, scratch); !errors.Is(err, ErrDirectReadNilSlot) {
		t.Fatalf("expected ErrDirectReadNilSlot, got %v", err)
	}
	if _, err := DirectDemandReadIntoSlot(make([]byte, 4), scratch); !errors.Is(err, ErrDirectReadSizeMismatch) {
		t.Fatalf("expected ErrDirectReadSizeMismatch, got %v", err)
	}
}
