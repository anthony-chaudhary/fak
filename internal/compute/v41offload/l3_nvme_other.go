//go:build !linux

package v41offload

import "os"

func openShardFile(path string, requireDirect bool, allowFallback bool) (*os.File, bool, error) {
	_ = requireDirect
	_ = allowFallback
	f, err := os.Open(path)
	if err != nil {
		return nil, false, err
	}
	return f, false, nil
}
