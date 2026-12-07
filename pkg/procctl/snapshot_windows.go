//go:build windows

package procctl

import (
	"fmt"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

const (
	ntProcessBasicInformationClass = 0
	maxRemoteCommandLineBytes      = 64 * 1024
)

var (
	modKernel32                   = windows.NewLazySystemDLL("kernel32.dll")
	modPsapi                      = windows.NewLazySystemDLL("psapi.dll")
	modNtdll                      = windows.NewLazySystemDLL("ntdll.dll")
	procGetProcessHandleCount     = modKernel32.NewProc("GetProcessHandleCount")
	procReadProcessMemory         = modKernel32.NewProc("ReadProcessMemory")
	procGetProcessMemoryInfo      = modPsapi.NewProc("GetProcessMemoryInfo")
	procGetPerformanceInfo        = modPsapi.NewProc("GetPerformanceInfo")
	procNtQueryInformationProcess = modNtdll.NewProc("NtQueryInformationProcess")
)

type processMemoryCounters struct {
	CB                         uint32
	PageFaultCount             uint32
	PeakWorkingSetSize         uintptr
	WorkingSetSize             uintptr
	QuotaPeakPagedPoolUsage    uintptr
	QuotaPagedPoolUsage        uintptr
	QuotaPeakNonPagedPoolUsage uintptr
	QuotaNonPagedPoolUsage     uintptr
	PagefileUsage              uintptr
	PeakPagefileUsage          uintptr
}

type performanceInformation struct {
	CB                uint32
	CommitTotal       uintptr
	CommitLimit       uintptr
	CommitPeak        uintptr
	PhysicalTotal     uintptr
	PhysicalAvailable uintptr
	SystemCache       uintptr
	KernelTotal       uintptr
	KernelPaged       uintptr
	KernelNonpaged    uintptr
	PageSize          uintptr
	HandleCount       uint32
	ProcessCount      uint32
	ThreadCount       uint32
}

type processBasicInformation struct {
	Reserved1       uintptr
	PebBaseAddress  uintptr
	Reserved2       [2]uintptr
	UniqueProcessID uintptr
	Reserved3       uintptr
}

type unicodeString struct {
	Length        uint16
	MaximumLength uint16
	Buffer        uintptr
}

// Snapshot collects live Windows process metrics and host memory pressure via pure Win32 APIs.
func Snapshot(opts SnapshotOptions) ([]ProcessInfo, HostPressure, error) {
	hSnap, err := windows.CreateToolhelp32Snapshot(windows.TH32CS_SNAPPROCESS, 0)
	if err != nil {
		return nil, HostPressure{Level: PressureUnknown}, fmt.Errorf("CreateToolhelp32Snapshot: %w", err)
	}
	defer windows.CloseHandle(hSnap)

	var pe windows.ProcessEntry32
	pe.Size = uint32(unsafe.Sizeof(pe))
	if err := windows.Process32First(hSnap, &pe); err != nil {
		return nil, HostPressure{Level: PressureUnknown}, fmt.Errorf("Process32First: %w", err)
	}

	now := time.Now().UTC()
	out := []ProcessInfo{}
	for {
		pid := int(pe.ProcessID)
		p := ProcessInfo{
			PID:     pid,
			PPID:    int(pe.ParentProcessID),
			Name:    stripExeSuffix(windows.UTF16ToString(pe.ExeFile[:])),
			Threads: int(pe.Threads),
			Flags:   []string{},
		}
		if pid != 0 && pid != 4 {
			fillWinProcessMetrics(&p, now, opts.IncludeCmdline)
		}
		out = append(out, normalizeProcessInfo(p))

		if err := windows.Process32Next(hSnap, &pe); err != nil {
			break
		}
	}

	host := readWindowsHostPressure()
	return out, host, nil
}

func fillWinProcessMetrics(p *ProcessInfo, now time.Time, includeCmdline bool) {
	h, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(p.PID))
	if err != nil || h == 0 {
		return
	}
	defer windows.CloseHandle(h)

	var create, exit, kernel, user windows.Filetime
	if err := windows.GetProcessTimes(h, &create, &exit, &kernel, &user); err == nil {
		if create.HighDateTime != 0 || create.LowDateTime != 0 {
			start := time.Unix(0, create.Nanoseconds()).UTC()
			p.Start = start.Format(time.RFC3339Nano)
			if age := int(now.Sub(start).Seconds()); age >= 0 {
				p.AgeSec = age
			}
		}
		kTicks := uint64(kernel.HighDateTime)<<32 | uint64(kernel.LowDateTime)
		uTicks := uint64(user.HighDateTime)<<32 | uint64(user.LowDateTime)
		p.CPUSec = float64(kTicks+uTicks) * 1e-7
	}

	var pmc processMemoryCounters
	pmc.CB = uint32(unsafe.Sizeof(pmc))
	if r, _, _ := procGetProcessMemoryInfo.Call(uintptr(h), uintptr(unsafe.Pointer(&pmc)), uintptr(pmc.CB)); r != 0 {
		p.WSMB = int(pmc.WorkingSetSize / (1024 * 1024))
		p.CommitMB = int(pmc.PagefileUsage / (1024 * 1024))
	}

	var handles uint32
	if r, _, _ := procGetProcessHandleCount.Call(uintptr(h), uintptr(unsafe.Pointer(&handles))); r != 0 {
		p.Handles = int(handles)
	}

	if includeCmdline {
		p.Cmdline = TruncateCmdline(readWinCommandLine(p.PID))
	}
}

func readWinCommandLine(pid int) string {
	if pid <= 0 || pid == 4 {
		return ""
	}
	h, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION|windows.PROCESS_VM_READ, false, uint32(pid))
	if err != nil || h == 0 {
		return ""
	}
	defer windows.CloseHandle(h)

	var pbi processBasicInformation
	status, _, _ := procNtQueryInformationProcess.Call(
		uintptr(h),
		uintptr(ntProcessBasicInformationClass),
		uintptr(unsafe.Pointer(&pbi)),
		unsafe.Sizeof(pbi),
		0,
	)
	if status != 0 || pbi.PebBaseAddress == 0 {
		return ""
	}

	var params uintptr
	if !readRemoteBytes(h, pbi.PebBaseAddress+pebProcessParametersOffset(), unsafe.Pointer(&params), unsafe.Sizeof(params)) || params == 0 {
		return ""
	}

	var us unicodeString
	if !readRemoteBytes(h, params+rtlCommandLineOffset(), unsafe.Pointer(&us), unsafe.Sizeof(us)) {
		return ""
	}
	if us.Length == 0 || us.Buffer == 0 || int(us.Length) > maxRemoteCommandLineBytes {
		return ""
	}
	buf := make([]uint16, int(us.Length)/2)
	if len(buf) == 0 {
		return ""
	}
	if !readRemoteBytes(h, us.Buffer, unsafe.Pointer(&buf[0]), uintptr(us.Length)) {
		return ""
	}
	return syscall.UTF16ToString(buf)
}

func readRemoteBytes(h windows.Handle, addr uintptr, dst unsafe.Pointer, size uintptr) bool {
	if addr == 0 || dst == nil || size == 0 {
		return false
	}
	var read uintptr
	r, _, _ := procReadProcessMemory.Call(
		uintptr(h),
		addr,
		uintptr(dst),
		size,
		uintptr(unsafe.Pointer(&read)),
	)
	return r != 0 && read == size
}

func pebProcessParametersOffset() uintptr {
	if unsafe.Sizeof(uintptr(0)) == 8 {
		return 0x20
	}
	return 0x10
}

func rtlCommandLineOffset() uintptr {
	if unsafe.Sizeof(uintptr(0)) == 8 {
		return 0x70
	}
	return 0x40
}

func readWindowsHostPressure() HostPressure {
	var perf performanceInformation
	perf.CB = uint32(unsafe.Sizeof(perf))
	r, _, _ := procGetPerformanceInfo.Call(uintptr(unsafe.Pointer(&perf)), uintptr(perf.CB))
	if r == 0 || perf.PageSize == 0 {
		return HostPressure{Level: PressureUnknown}
	}
	pageSize := uint64(perf.PageSize)
	totalMB := int((uint64(perf.PhysicalTotal) * pageSize) / (1024 * 1024))
	availMB := int((uint64(perf.PhysicalAvailable) * pageSize) / (1024 * 1024))
	commitTotalMB := int((uint64(perf.CommitTotal) * pageSize) / (1024 * 1024))
	commitLimitMB := int((uint64(perf.CommitLimit) * pageSize) / (1024 * 1024))
	return EvaluateHostPressure(totalMB, availMB, commitTotalMB, commitLimitMB)
}
