//go:build windows

package workerworktree

import (
	"path/filepath"
	"strings"
	"syscall"
	"unsafe"
)

var (
	spawnStatsKernel32        = syscall.NewLazyDLL("kernel32.dll")
	procGetVolumePathNameW    = spawnStatsKernel32.NewProc("GetVolumePathNameW")
	procGetVolumeInformationW = spawnStatsKernel32.NewProc("GetVolumeInformationW")
)

func detectVolumeFilesystem(path string) string {
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		return ""
	}
	abs, err := filepath.Abs(trimmed)
	if err != nil {
		abs = filepath.Clean(trimmed)
	}
	var rootPtr *uint16
	if pathPtr, err := syscall.UTF16PtrFromString(abs); err == nil {
		var volPath [syscall.MAX_PATH + 1]uint16
		if r1, _, _ := procGetVolumePathNameW.Call(
			uintptr(unsafe.Pointer(pathPtr)),
			uintptr(unsafe.Pointer(&volPath[0])),
			uintptr(len(volPath)),
		); r1 != 0 {
			rootPtr = &volPath[0]
		}
	}
	if rootPtr == nil {
		vol := filepath.VolumeName(abs)
		if vol == "" {
			return ""
		}
		p, err := syscall.UTF16PtrFromString(vol + `\`)
		if err != nil {
			return ""
		}
		rootPtr = p
	}
	var fsName [256]uint16
	r1, _, _ := procGetVolumeInformationW.Call(
		uintptr(unsafe.Pointer(rootPtr)),
		0, 0, 0, 0, 0,
		uintptr(unsafe.Pointer(&fsName[0])),
		uintptr(len(fsName)),
	)
	if r1 == 0 {
		return ""
	}
	return syscall.UTF16ToString(fsName[:])
}
