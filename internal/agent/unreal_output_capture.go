package agent

import (
	"errors"
	"fmt"
	"io"
	"os"
)

const (
	DefaultUnrealMaxOutputBytes = 40_000
	MaxUnrealMaxOutputBytes     = 1_000_000
)

var ErrCaptureSizeChanged = errors.New("agent: capture file size changed during bounded read")

// CaptureUnrealOutputHeadTail reads up to maxBytes (clamped to
// [1, MaxUnrealMaxOutputBytes], defaulting to DefaultUnrealMaxOutputBytes)
// from path using head+tail range reads bounded by stat size, failing if size
// changes mid-read, and emitting a truncation marker naming path.
func CaptureUnrealOutputHeadTail(path string, maxBytes int) (string, bool, error) {
	if maxBytes <= 0 {
		maxBytes = DefaultUnrealMaxOutputBytes
	}
	if maxBytes > MaxUnrealMaxOutputBytes {
		maxBytes = MaxUnrealMaxOutputBytes
	}

	f, err := os.Open(path)
	if err != nil {
		return "", false, err
	}
	defer f.Close()

	st1, err := f.Stat()
	if err != nil {
		return "", false, err
	}
	total := st1.Size()
	if total <= int64(maxBytes) {
		buf := make([]byte, total)
		if _, err := io.ReadFull(f, buf); err != nil {
			return "", false, err
		}
		st2, err := f.Stat()
		if err != nil {
			return "", false, err
		}
		if st2.Size() != total {
			return "", false, ErrCaptureSizeChanged
		}
		return string(buf), false, nil
	}

	headLen := maxBytes / 2
	tailLen := maxBytes - headLen
	head := make([]byte, headLen)
	if _, err := io.ReadFull(f, head); err != nil {
		return "", false, err
	}
	tail := make([]byte, tailLen)
	if _, err := f.ReadAt(tail, total-int64(tailLen)); err != nil {
		return "", false, err
	}

	st2, err := f.Stat()
	if err != nil {
		return "", false, err
	}
	if st2.Size() != total {
		return "", false, ErrCaptureSizeChanged
	}

	marker := fmt.Sprintf("\n... [truncated %d bytes; full output at %s] ...\n", total-int64(maxBytes), path)
	return string(head) + marker + string(tail), true, nil
}
