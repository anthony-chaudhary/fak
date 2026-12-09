//go:build !windows

package codetools

import (
	"errors"
	"os/exec"
	"syscall"
	"time"
)

type bashProcessTree struct {
	pgid int
}

func configureProcessTree(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	}
	cmd.WaitDelay = 2 * time.Second
}

func attachProcessTree(cmd *exec.Cmd) *bashProcessTree {
	if cmd == nil || cmd.Process == nil {
		return &bashProcessTree{}
	}
	return &bashProcessTree{pgid: cmd.Process.Pid}
}

func (pt *bashProcessTree) Cleanup() ([]int, []int) {
	if pt == nil || pt.pgid <= 0 {
		return nil, nil
	}
	if !processGroupAlive(pt.pgid) {
		return nil, nil
	}

	_ = syscall.Kill(-pt.pgid, syscall.SIGTERM)
	deadline := time.Now().Add(150 * time.Millisecond)
	for time.Now().Before(deadline) {
		if !processGroupAlive(pt.pgid) {
			return []int{pt.pgid}, nil
		}
		time.Sleep(15 * time.Millisecond)
	}

	_ = syscall.Kill(-pt.pgid, syscall.SIGKILL)
	killDeadline := time.Now().Add(50 * time.Millisecond)
	for time.Now().Before(killDeadline) {
		if !processGroupAlive(pt.pgid) {
			return []int{pt.pgid}, nil
		}
		time.Sleep(10 * time.Millisecond)
	}
	if processGroupAlive(pt.pgid) {
		return nil, []int{pt.pgid}
	}
	return []int{pt.pgid}, nil
}

func isPIDAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(pid, 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}

func processGroupAlive(pgid int) bool {
	err := syscall.Kill(-pgid, 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}
