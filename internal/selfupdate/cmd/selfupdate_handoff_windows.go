//go:build windows

package selfupdatecmd

import (
	"os/exec"
	"syscall"
)

func configureSelfUpdateSuccessor(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{
		HideWindow:    true,
		CreationFlags: syscall.CREATE_NEW_PROCESS_GROUP | 0x08000000,
	}
}
