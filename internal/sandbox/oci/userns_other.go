//go:build !linux

package oci

func checkUsernsRestriction() error {
	return nil
}
