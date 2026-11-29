package radixkv

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

var ErrModelProcessAlreadyActive = errors.New("radixkv: another model process holds the residency lock")

// SingleInstanceGuard prevents double weight residency across overlapping
// model-process restarts via an exclusive lockfile.
type SingleInstanceGuard struct {
	path string
}

// AcquireSingleInstanceGuard attempts to claim lockPath exclusively for pid.
func AcquireSingleInstanceGuard(lockPath string, pid int) (*SingleInstanceGuard, error) {
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o755); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		if errors.Is(err, os.ErrExist) {
			raw, _ := os.ReadFile(lockPath)
			return nil, fmt.Errorf("%w (holder pid=%s)", ErrModelProcessAlreadyActive, strings.TrimSpace(string(raw)))
		}
		return nil, err
	}
	_, werr := f.WriteString(strconv.Itoa(pid))
	cerr := f.Close()
	if werr != nil {
		_ = os.Remove(lockPath)
		return nil, werr
	}
	if cerr != nil {
		_ = os.Remove(lockPath)
		return nil, cerr
	}
	return &SingleInstanceGuard{path: lockPath}, nil
}

// Release removes the exclusive lockfile.
func (g *SingleInstanceGuard) Release() error {
	if g == nil || g.path == "" {
		return nil
	}
	err := os.Remove(g.path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}
