//go:build windows

package fakpack

import (
	"fmt"
	"os/exec"
	"time"

	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

func configureBuildProcessTree(cmd *exec.Cmd) {
	windowgate.ConfigureWorkerCommand(cmd)
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		killCmd := exec.Command("taskkill.exe", "/T", "/F", "/PID", fmt.Sprint(cmd.Process.Pid))
		windowgate.ConfigureBackgroundCommand(killCmd)
		_ = killCmd.Run()
		return cmd.Process.Kill()
	}
	cmd.WaitDelay = 2 * time.Second
}
