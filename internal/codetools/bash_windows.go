//go:build windows

package codetools

import (
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"

	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

const (
	jobObjectBasicProcessIdListClass       = 3
	jobObjectExtendedLimitInformationClass = 9
	jobObjectLimitKillOnJobClose           = 0x00002000
)

var (
	kernel32DLL                   = windows.NewLazySystemDLL("kernel32.dll")
	procCreateJobObjectW          = kernel32DLL.NewProc("CreateJobObjectW")
	procSetInformationJobObject   = kernel32DLL.NewProc("SetInformationJobObject")
	procQueryInformationJobObject = kernel32DLL.NewProc("QueryInformationJobObject")
	procAssignProcessToJobObject  = kernel32DLL.NewProc("AssignProcessToJobObject")
	procTerminateJobObject        = kernel32DLL.NewProc("TerminateJobObject")
)

type jobObjectBasicLimitInformation struct {
	PerProcessUserTimeLimit int64
	PerJobUserTimeLimit     int64
	LimitFlags              uint32
	MinimumWorkingSetSize   uintptr
	MaximumWorkingSetSize   uintptr
	ActiveProcessLimit      uint32
	Affinity                uintptr
	PriorityClass           uint32
	SchedulingClass         uint32
}

type ioCounters struct {
	ReadOperationCount  uint64
	WriteOperationCount uint64
	OtherOperationCount uint64
	ReadTransferCount   uint64
	WriteTransferCount  uint64
	OtherTransferCount  uint64
}

type jobObjectExtendedLimitInformation struct {
	BasicLimitInformation jobObjectBasicLimitInformation
	IoInfo                ioCounters
	ProcessMemoryLimit    uintptr
	JobMemoryLimit        uintptr
	PeakProcessMemoryUsed uintptr
	PeakJobMemoryUsed     uintptr
}

var processTreeRegistry sync.Map

type bashProcessTree struct {
	mu           sync.Mutex
	cmd          *exec.Cmd
	rootPID      int
	job          windows.Handle
	canceled     atomic.Bool
	canceledPIDs []int
}

func configureProcessTree(cmd *exec.Cmd) {
	windowgate.ConfigureWorkerCommand(cmd)
	pt := &bashProcessTree{cmd: cmd}
	processTreeRegistry.Store(cmd, pt)
	cmd.Cancel = pt.cancel
	cmd.WaitDelay = 2 * time.Second
}

func attachProcessTree(cmd *exec.Cmd) *bashProcessTree {
	var pt *bashProcessTree
	if v, ok := processTreeRegistry.LoadAndDelete(cmd); ok {
		pt = v.(*bashProcessTree)
	} else {
		pt = &bashProcessTree{cmd: cmd}
	}
	if cmd == nil || cmd.Process == nil {
		return pt
	}

	pt.mu.Lock()
	defer pt.mu.Unlock()
	pt.rootPID = cmd.Process.Pid

	hJob, _, _ := procCreateJobObjectW.Call(0, 0)
	if hJob == 0 {
		return pt
	}
	job := windows.Handle(hJob)

	var info jobObjectExtendedLimitInformation
	info.BasicLimitInformation.LimitFlags = jobObjectLimitKillOnJobClose
	ok, _, _ := procSetInformationJobObject.Call(
		uintptr(job),
		jobObjectExtendedLimitInformationClass,
		uintptr(unsafe.Pointer(&info)),
		unsafe.Sizeof(info),
	)
	if ok == 0 {
		_ = windows.CloseHandle(job)
		return pt
	}

	hProc, err := windows.OpenProcess(windows.PROCESS_SET_QUOTA|windows.PROCESS_TERMINATE, false, uint32(pt.rootPID))
	if err != nil {
		_ = windows.CloseHandle(job)
		return pt
	}
	defer windows.CloseHandle(hProc)

	ok, _, _ = procAssignProcessToJobObject.Call(uintptr(job), uintptr(hProc))
	if ok == 0 {
		_ = windows.CloseHandle(job)
		return pt
	}

	pt.job = job
	if pt.canceled.Load() {
		pt.canceledPIDs = queryJobPIDs(job, pt.rootPID)
		_, _, _ = procTerminateJobObject.Call(uintptr(job), 1)
	}
	return pt
}

func (pt *bashProcessTree) cancel() error {
	pt.canceled.Store(true)
	pt.mu.Lock()
	job := pt.job
	rootPID := pt.rootPID
	if job != 0 {
		if len(pt.canceledPIDs) == 0 {
			pt.canceledPIDs = queryJobPIDs(job, rootPID)
		}
		_, _, _ = procTerminateJobObject.Call(uintptr(job), 1)
		pt.mu.Unlock()
		return nil
	}
	pt.mu.Unlock()

	if pt.cmd == nil || pt.cmd.Process == nil {
		return nil
	}
	killCmd := exec.Command("taskkill.exe", "/T", "/F", "/PID", fmt.Sprint(pt.cmd.Process.Pid))
	windowgate.ConfigureBackgroundCommand(killCmd)
	_ = killCmd.Run()
	return pt.cmd.Process.Kill()
}

func (pt *bashProcessTree) Cleanup() ([]int, []int) {
	processTreeRegistry.Delete(pt.cmd)
	pt.mu.Lock()
	job := pt.job
	pt.job = 0
	rootPID := pt.rootPID
	canceledPIDs := pt.canceledPIDs
	pt.mu.Unlock()

	if job == 0 {
		return nil, nil
	}

	pids := queryJobPIDs(job, rootPID)
	hadActive := len(pids) > 0
	if hadActive {
		_, _, _ = procTerminateJobObject.Call(uintptr(job), 1)
	}
	_ = windows.CloseHandle(job)

	if !hadActive {
		pids = canceledPIDs
	} else {
		pids = mergeUniquePIDs(pids, canceledPIDs)
	}
	if len(pids) == 0 {
		return nil, nil
	}

	deadline := time.Now().Add(300 * time.Millisecond)
	for {
		allDead := true
		for _, pid := range pids {
			if isWindowsProcessAlive(pid) {
				allDead = false
				break
			}
		}
		if allDead || time.Now().After(deadline) {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}

	var reaped, lingering []int
	for _, pid := range pids {
		if isWindowsProcessAlive(pid) {
			lingering = append(lingering, pid)
		} else {
			reaped = append(reaped, pid)
		}
	}
	return reaped, lingering
}

func queryJobPIDs(job windows.Handle, rootPID int) []int {
	const ptrSize = unsafe.Sizeof(uintptr(0))
	capPIDs := 64
	for attempt := 0; attempt < 3; attempt++ {
		buf := make([]byte, 8+capPIDs*int(ptrSize))
		var retLen uint32
		ok, _, callErr := procQueryInformationJobObject.Call(
			uintptr(job),
			jobObjectBasicProcessIdListClass,
			uintptr(unsafe.Pointer(&buf[0])),
			uintptr(len(buf)),
			uintptr(unsafe.Pointer(&retLen)),
		)
		if ok == 0 {
			if errors.Is(callErr, windows.ERROR_MORE_DATA) {
				assigned := int(*(*uint32)(unsafe.Pointer(&buf[0])))
				if assigned > capPIDs {
					capPIDs = assigned + 16
					continue
				}
			}
			return nil
		}
		count := int(*(*uint32)(unsafe.Pointer(&buf[4])))
		pids := make([]int, 0, count)
		for i := 0; i < count; i++ {
			pid := int(*(*uintptr)(unsafe.Pointer(&buf[8+i*int(ptrSize)])))
			if pid <= 0 {
				continue
			}
			if pid == rootPID && !isWindowsProcessAlive(pid) {
				continue
			}
			if isConsoleHostProcess(pid) {
				continue
			}
			pids = append(pids, pid)
		}
		return pids
	}
	return nil
}

func isPIDAlive(pid int) bool {
	return isWindowsProcessAlive(pid)
}

func isConsoleHostProcess(pid int) bool {
	h, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil {
		return false
	}
	defer windows.CloseHandle(h)
	var buf [windows.MAX_PATH]uint16
	n := uint32(len(buf))
	if err := windows.QueryFullProcessImageName(h, 0, &buf[0], &n); err != nil {
		return false
	}
	base := strings.ToLower(filepath.Base(windows.UTF16ToString(buf[:n])))
	return base == "conhost.exe" || base == "openconsole.exe"
}

func isWindowsProcessAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	h, err := windows.OpenProcess(windows.SYNCHRONIZE|windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil {
		return !errors.Is(err, windows.ERROR_INVALID_PARAMETER)
	}
	defer windows.CloseHandle(h)
	waitRes, err := windows.WaitForSingleObject(h, 0)
	if err != nil {
		return false
	}
	return waitRes == uint32(windows.WAIT_TIMEOUT)
}

func mergeUniquePIDs(a, b []int) []int {
	if len(b) == 0 {
		return a
	}
	seen := make(map[int]struct{}, len(a)+len(b))
	out := make([]int, 0, len(a)+len(b))
	for _, pid := range a {
		if _, ok := seen[pid]; !ok {
			seen[pid] = struct{}{}
			out = append(out, pid)
		}
	}
	for _, pid := range b {
		if _, ok := seen[pid]; !ok {
			seen[pid] = struct{}{}
			out = append(out, pid)
		}
	}
	return out
}
