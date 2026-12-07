//go:build windows

package procctl

import (
	"errors"
	"fmt"
	"syscall"

	"github.com/anthony-chaudhary/fak/pkg/procalive"
	"golang.org/x/sys/windows"
)

const (
	processSuspendResume = 0x0800
	statusSuccess        = 0x00000000
)

var (
	procNtSuspendProcess = modNtdll.NewProc("NtSuspendProcess")
	procNtResumeProcess  = modNtdll.NewProc("NtResumeProcess")
	procEmptyWorkingSet  = modPsapi.NewProc("EmptyWorkingSet")
)

func interruptProcess(pid int) error {
	if pid <= 0 || pid == 4 {
		return fmt.Errorf("invalid pid: %d", pid)
	}
	// Windows does not provide a safe per-PID SIGTERM without disrupting shared consoles.
	return errors.New("per-pid interrupt unsupported on windows")
}

func terminateProcess(pid int) error {
	if pid <= 0 || pid == 4 {
		return fmt.Errorf("invalid pid: %d", pid)
	}
	h, err := windows.OpenProcess(windows.PROCESS_TERMINATE|windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil || h == 0 {
		if !procalive.Alive(pid) {
			return nil
		}
		if err != nil {
			return err
		}
		return fmt.Errorf("OpenProcess pid %d returned 0 handle", pid)
	}
	defer windows.CloseHandle(h)

	if err := windows.TerminateProcess(h, 1); err != nil {
		if !procalive.Alive(pid) {
			return nil
		}
		return err
	}
	return nil
}

func suspendProcess(pid int) error {
	if pid <= 0 || pid == 4 {
		return fmt.Errorf("invalid pid: %d", pid)
	}
	if !procalive.Alive(pid) {
		return syscall.ESRCH
	}
	h, err := windows.OpenProcess(processSuspendResume|windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil || h == 0 {
		if !procalive.Alive(pid) {
			return syscall.ESRCH
		}
		if err != nil {
			return err
		}
		return fmt.Errorf("OpenProcess pid %d returned 0 handle", pid)
	}
	defer windows.CloseHandle(h)

	r, _, _ := procNtSuspendProcess.Call(uintptr(h))
	if uint32(r) != statusSuccess {
		if !procalive.Alive(pid) {
			return syscall.ESRCH
		}
		return fmt.Errorf("NtSuspendProcess failed: NTSTATUS 0x%08X", uint32(r))
	}
	return nil
}

func resumeProcess(pid int) error {
	if pid <= 0 || pid == 4 {
		return fmt.Errorf("invalid pid: %d", pid)
	}
	if !procalive.Alive(pid) {
		return syscall.ESRCH
	}
	h, err := windows.OpenProcess(processSuspendResume|windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil || h == 0 {
		if !procalive.Alive(pid) {
			return syscall.ESRCH
		}
		if err != nil {
			return err
		}
		return fmt.Errorf("OpenProcess pid %d returned 0 handle", pid)
	}
	defer windows.CloseHandle(h)

	r, _, _ := procNtResumeProcess.Call(uintptr(h))
	if uint32(r) != statusSuccess {
		if !procalive.Alive(pid) {
			return syscall.ESRCH
		}
		return fmt.Errorf("NtResumeProcess failed: NTSTATUS 0x%08X", uint32(r))
	}
	return nil
}

func yieldProcessMemory(pid int) error {
	if pid <= 0 || pid == 4 {
		return errors.New("invalid pid")
	}
	h, err := windows.OpenProcess(windows.PROCESS_SET_QUOTA|windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil || h == 0 {
		h, err = windows.OpenProcess(windows.PROCESS_SET_QUOTA|windows.PROCESS_QUERY_INFORMATION, false, uint32(pid))
	}
	if err != nil || h == 0 {
		return err
	}
	defer windows.CloseHandle(h)
	r, _, callErr := procEmptyWorkingSet.Call(uintptr(h))
	if r == 0 {
		return callErr
	}
	return nil
}
