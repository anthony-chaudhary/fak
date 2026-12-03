package radixkv

import (
	"bytes"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"
)

func TestMagnitude12OpenWeightFileWithFallback(t *testing.T) {
	var seenFlags []uint32
	opener := func(_ string, flags uint32) (io.ReadCloser, error) {
		seenFlags = append(seenFlags, flags)
		if flags&FileFlagNoBuffering != 0 {
			return nil, &os.PathError{Op: "open", Path: "weights.bin", Err: ErrInvalidParameter}
		}
		return io.NopCloser(bytes.NewReader([]byte("ok"))), nil
	}

	res, err := OpenWeightFileWithFallback("weights.bin", true, opener)
	if err != nil {
		t.Fatalf("OpenWeightFileWithFallback direct->fallback: %v", err)
	}
	defer res.Reader.Close()

	if !res.UsedFallback || res.RequestedFlags != FileFlagNoBuffering || res.EffectiveFlags != FileFlagRandomAccess {
		t.Fatalf("unexpected result: %+v", res)
	}
	if len(seenFlags) != 2 || seenFlags[0] != FileFlagNoBuffering || seenFlags[1] != FileFlagRandomAccess {
		t.Fatalf("unexpected open flags sequence: %v", seenFlags)
	}

	// Non-direct path should open once with FileFlagRandomAccess.
	seenFlags = nil
	resCached, err := OpenWeightFileWithFallback("weights.bin", false, opener)
	if err != nil {
		t.Fatalf("OpenWeightFileWithFallback cached: %v", err)
	}
	defer resCached.Reader.Close()
	if resCached.UsedFallback || resCached.EffectiveFlags != FileFlagRandomAccess || len(seenFlags) != 1 {
		t.Fatalf("unexpected cached result: %+v flags=%v", resCached, seenFlags)
	}

	// Non-ERROR_INVALID_PARAMETER errors must propagate without fallback.
	errPerm := errors.New("permission denied")
	_, err = OpenWeightFileWithFallback("weights.bin", true, func(_ string, _ uint32) (io.ReadCloser, error) {
		return nil, errPerm
	})
	if !errors.Is(err, errPerm) {
		t.Fatalf("expected errPerm, got %v", err)
	}

	// Default OS opener smoke check on a real temp file.
	tmp := filepath.Join(t.TempDir(), "slab.bin")
	if err := os.WriteFile(tmp, []byte("weights"), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	resReal, err := OpenWeightFileWithFallback(tmp, true, nil)
	if err != nil {
		t.Fatalf("OpenWeightFileWithFallback real file: %v", err)
	}
	defer resReal.Reader.Close()
	got, err := io.ReadAll(resReal.Reader)
	if err != nil || string(got) != "weights" {
		t.Fatalf("read real file: got=%q err=%v", got, err)
	}
}
