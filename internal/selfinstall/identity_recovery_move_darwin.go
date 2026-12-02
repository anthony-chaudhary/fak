//go:build darwin

package selfinstall

import "golang.org/x/sys/unix"

func moveIdentityQuarantineNoReplace(source, destination string) error {
	return unix.RenamexNp(source, destination, unix.RENAME_EXCL)
}
