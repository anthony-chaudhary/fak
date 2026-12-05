package model

import (
	"errors"
	"io"
)

var errMmapUnsupported = errors.New("model: mmap unsupported on this platform")

type closerFunc func() error

func (f closerFunc) Close() error { return f() }

func MmapOpen(path string) (data []byte, closer io.Closer, ok bool, err error) {
	data, closer, err = mmapOpen(path)
	if err != nil {
		if errors.Is(err, errMmapUnsupported) {
			return nil, nil, false, nil
		}
		return nil, nil, false, err
	}
	return data, closer, true, nil
}
