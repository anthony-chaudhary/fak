//go:build !darwin && !dragonfly && !freebsd && !linux && !netbsd && !openbsd && !solaris

package model

import "io"

func mmapOpen(path string) ([]byte, io.Closer, error) {
	return nil, nil, errMmapUnsupported
}
