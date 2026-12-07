//go:build !windows

package procctl

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

// Snapshot collects live POSIX process metrics and best-effort host memory pressure.
func Snapshot(opts SnapshotOptions) ([]ProcessInfo, HostPressure, error) {
	if runtime.GOOS == "linux" {
		if procs, err := snapshotLinuxProc(opts); err == nil && len(procs) > 0 {
			return procs, readLinuxHostPressure(), nil
		}
	}
	procs, err := snapshotPOSIXPS(opts)
	if err != nil {
		return nil, HostPressure{Level: PressureUnknown}, err
	}
	return procs, readPOSIXHostPressure(), nil
}

func snapshotLinuxProc(opts SnapshotOptions) ([]ProcessInfo, error) {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil, err
	}
	bootTime := readLinuxBootTime()
	now := time.Now().UTC()
	out := make([]ProcessInfo, 0, len(entries))
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		pid, err := strconv.Atoi(entry.Name())
		if err != nil || pid <= 0 {
			continue
		}
		p, ok := readLinuxProcPID(pid, bootTime, now, opts.IncludeCmdline)
		if !ok {
			continue
		}
		out = append(out, normalizeProcessInfo(p))
	}
	return out, nil
}

func readLinuxBootTime() int64 {
	raw, err := os.ReadFile("/proc/stat")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(raw), "\n") {
		if strings.HasPrefix(line, "btime ") {
			v, _ := strconv.ParseInt(strings.TrimSpace(strings.TrimPrefix(line, "btime ")), 10, 64)
			return v
		}
	}
	return 0
}

func readLinuxProcPID(pid int, bootTime int64, now time.Time, includeCmdline bool) (ProcessInfo, bool) {
	statRaw, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return ProcessInfo{}, false
	}
	s := string(statRaw)
	lParen := strings.IndexByte(s, '(')
	rParen := strings.LastIndexByte(s, ')')
	if lParen < 0 || rParen <= lParen {
		return ProcessInfo{}, false
	}
	name := s[lParen+1 : rParen]
	rest := strings.Fields(s[rParen+1:])
	if len(rest) < 20 {
		return ProcessInfo{}, false
	}
	ppid, _ := strconv.Atoi(rest[1])
	utime, _ := strconv.ParseFloat(rest[11], 64)
	stime, _ := strconv.ParseFloat(rest[12], 64)
	threads, _ := strconv.Atoi(rest[17])
	startTicks, _ := strconv.ParseFloat(rest[19], 64)

	const clkTck = 100.0
	p := ProcessInfo{
		PID:     pid,
		PPID:    ppid,
		Name:    name,
		Threads: threads,
		CPUSec:  (utime + stime) / clkTck,
		Flags:   []string{},
	}
	if bootTime > 0 && startTicks > 0 {
		startSec := float64(bootTime) + startTicks/clkTck
		startTime := time.Unix(0, int64(startSec*1e9)).UTC()
		p.Start = startTime.Format(time.RFC3339Nano)
		if age := int(now.Sub(startTime).Seconds()); age >= 0 {
			p.AgeSec = age
		}
	}

	if statusRaw, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid)); err == nil {
		for _, line := range strings.Split(string(statusRaw), "\n") {
			if strings.HasPrefix(line, "VmRSS:") {
				fields := strings.Fields(line)
				if len(fields) >= 2 {
					kb, _ := strconv.Atoi(fields[1])
					p.WSMB = kb / 1024
				}
			} else if strings.HasPrefix(line, "VmSize:") {
				fields := strings.Fields(line)
				if len(fields) >= 2 {
					kb, _ := strconv.Atoi(fields[1])
					p.CommitMB = kb / 1024
				}
			}
		}
	}

	if fds, err := os.ReadDir(fmt.Sprintf("/proc/%d/fd", pid)); err == nil {
		p.Handles = len(fds)
	}

	if includeCmdline {
		if cmdRaw, err := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid)); err == nil {
			cmd := strings.TrimSpace(string(bytes.ReplaceAll(cmdRaw, []byte{0}, []byte{' '})))
			p.Cmdline = TruncateCmdline(cmd)
		}
	}
	return p, true
}

func readLinuxHostPressure() HostPressure {
	raw, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return HostPressure{Level: PressureUnknown}
	}
	var totalKB, availKB, committedKB, commitLimitKB int
	for _, line := range strings.Split(string(raw), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		v, _ := strconv.Atoi(fields[1])
		switch fields[0] {
		case "MemTotal:":
			totalKB = v
		case "MemAvailable:":
			availKB = v
		case "Committed_AS:":
			committedKB = v
		case "CommitLimit:":
			commitLimitKB = v
		}
	}
	return EvaluateHostPressure(totalKB/1024, availKB/1024, committedKB/1024, commitLimitKB/1024)
}

func snapshotPOSIXPS(opts SnapshotOptions) ([]ProcessInfo, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	var args []string
	isBSD := runtime.GOOS == "darwin"
	if isBSD {
		args = []string{"-eo", "pid=,ppid=,rss=,time=,etime=,comm=,args="}
	} else {
		args = []string{"-eo", "pid=,ppid=,nlwp=,rss=,cputimes=,etimes=,comm=,args="}
	}
	outBytes, err := exec.CommandContext(ctx, "ps", args...).Output()
	lines := strings.Split(string(outBytes), "\n")
	now := time.Now().UTC()
	out := make([]ProcessInfo, 0, len(lines))
	nFields := 8
	if isBSD {
		nFields = 7
	}
	for _, line := range lines {
		parts := splitFieldsMax(line, nFields)
		if len(parts) < nFields-1 {
			continue
		}
		pid, perr := strconv.Atoi(parts[0])
		if perr != nil || pid <= 0 {
			continue
		}
		ppid, _ := strconv.Atoi(parts[1])
		p := ProcessInfo{
			PID:   pid,
			PPID:  ppid,
			Flags: []string{},
		}
		idx := 2
		if !isBSD {
			p.Threads, _ = strconv.Atoi(parts[idx])
			idx++
		}
		rssKB, _ := strconv.Atoi(parts[idx])
		p.WSMB = rssKB / 1024
		idx++
		p.CPUSec, _ = parsePOSIXDuration(parts[idx])
		idx++
		if ageSec, ok := parsePOSIXDuration(parts[idx]); ok {
			p.AgeSec = int(ageSec)
			p.Start = now.Add(-time.Duration(ageSec * float64(time.Second))).UTC().Format(time.RFC3339Nano)
		}
		idx++
		p.Name = filepath.Base(strings.TrimSpace(parts[idx]))
		idx++
		if opts.IncludeCmdline && idx < len(parts) {
			p.Cmdline = TruncateCmdline(parts[idx])
		}
		out = append(out, normalizeProcessInfo(p))
	}
	if len(out) == 0 && err != nil {
		return nil, fmt.Errorf("ps: %w", err)
	}
	return out, nil
}

func readPOSIXHostPressure() HostPressure {
	if runtime.GOOS != "darwin" {
		return HostPressure{Level: PressureUnknown}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "sysctl", "-n", "hw.memsize").Output()
	if err != nil {
		return HostPressure{Level: PressureUnknown}
	}
	totalBytes, err := strconv.ParseUint(strings.TrimSpace(string(out)), 10, 64)
	if err != nil || totalBytes == 0 {
		return HostPressure{Level: PressureUnknown}
	}
	totalMB := int(totalBytes / (1024 * 1024))
	vmOut, vmErr := exec.CommandContext(ctx, "vm_stat").Output()
	if vmErr != nil {
		return HostPressure{TotalPhysicalMB: totalMB, Level: PressureUnknown}
	}
	pageSize := uint64(4096)
	var freePages, inactivePages uint64
	for _, line := range strings.Split(string(vmOut), "\n") {
		if strings.Contains(line, "page size of") {
			for _, f := range strings.Fields(line) {
				if v, e := strconv.ParseUint(f, 10, 64); e == nil && v >= 4096 {
					pageSize = v
					break
				}
			}
			continue
		}
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		val, e := strconv.ParseUint(strings.TrimSuffix(strings.TrimSpace(v), "."), 10, 64)
		if e != nil {
			continue
		}
		switch strings.TrimSpace(k) {
		case "Pages free":
			freePages = val
		case "Pages inactive":
			inactivePages = val
		}
	}
	availMB := int(((freePages + inactivePages) * pageSize) / (1024 * 1024))
	return EvaluateHostPressure(totalMB, availMB, 0, 0)
}

func splitFieldsMax(line string, n int) []string {
	line = strings.TrimSpace(line)
	if line == "" {
		return nil
	}
	out := make([]string, 0, n)
	for len(out) < n-1 {
		i := strings.IndexAny(line, " \t\r\n\v\f")
		if i < 0 {
			break
		}
		out = append(out, line[:i])
		line = strings.TrimLeft(line[i:], " \t\r\n\v\f")
	}
	if line != "" {
		out = append(out, line)
	}
	return out
}

func parsePOSIXDuration(s string) (float64, bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, false
	}
	days := 0.0
	if i := strings.IndexByte(s, '-'); i >= 0 {
		d, err := strconv.ParseFloat(s[:i], 64)
		if err != nil || d < 0 {
			return 0, false
		}
		days, s = d, s[i+1:]
	}
	fields := strings.Split(s, ":")
	if len(fields) > 3 {
		return 0, false
	}
	total := 0.0
	for _, f := range fields {
		for _, r := range f {
			if (r < '0' || r > '9') && r != '.' {
				return 0, false
			}
		}
		v, err := strconv.ParseFloat(f, 64)
		if err != nil || v < 0 {
			return 0, false
		}
		total = total*60 + v
	}
	return days*86400 + total, true
}
