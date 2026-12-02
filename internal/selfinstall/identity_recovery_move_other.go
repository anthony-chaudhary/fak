//go:build !windows && !linux && !darwin

package selfinstall

import "errors"

func moveIdentityQuarantineNoReplace(string, string) error {
	return errors.New("identity recovery atomic no-replace move is unsupported on this platform")
}
