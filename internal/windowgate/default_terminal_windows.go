//go:build windows

package windowgate

import (
	"fmt"
	"strings"

	"golang.org/x/sys/windows/registry"
)

const (
	// WindowsConhostDelegationCLSID is the Windows Inbox Console Host CLSID
	// ({B23D10C0-E52E-411E-9D5B-C09FDF709C7D}) that prevents background/handoff
	// console spawns from opening Windows Terminal tabs/windows.
	WindowsConhostDelegationCLSID = "{B23D10C0-E52E-411E-9D5B-C09FDF709C7D}"
	defaultTerminalRegistrySubkey = `Console\%%Startup`
)

// DefaultTerminalDriftReport summarizes whether HKCU\Console\%%Startup delegates
// consoles to Windows Terminal instead of Conhost.
type DefaultTerminalDriftReport struct {
	Checked            bool   `json:"checked"`
	Healthy            bool   `json:"healthy"`
	DelegationConsole  string `json:"delegation_console,omitempty"`
	DelegationTerminal string `json:"delegation_terminal,omitempty"`
	Reason             string `json:"reason,omitempty"`
	Remediation        string `json:"remediation,omitempty"`
}

// CheckDefaultTerminalDelegation inspects HKCU\Console\%%Startup and reports
// whether DelegationConsole or DelegationTerminal drifted away from Conhost.
func CheckDefaultTerminalDelegation() DefaultTerminalDriftReport {
	k, err := registry.OpenKey(registry.CURRENT_USER, defaultTerminalRegistrySubkey, registry.QUERY_VALUE)
	if err != nil {
		if err == registry.ErrNotExist {
			return DefaultTerminalDriftReport{Checked: true, Healthy: true}
		}
		return DefaultTerminalDriftReport{
			Checked: true,
			Healthy: true,
			Reason:  fmt.Sprintf("open registry key: %v", err),
		}
	}
	defer k.Close()

	dc, _, errC := k.GetStringValue("DelegationConsole")
	dt, _, errT := k.GetStringValue("DelegationTerminal")
	if errC != nil && errC != registry.ErrNotExist {
		dc = ""
	}
	if errT != nil && errT != registry.ErrNotExist {
		dt = ""
	}
	return EvaluateDefaultTerminalDelegation(dc, dt)
}

// EvaluateDefaultTerminalDelegation judges observed HKCU\Console\%%Startup CLSIDs.
// Empty/unset values mean legacy default (conhost) and stay healthy; explicit
// non-Conhost CLSIDs (such as Windows Terminal) flag drift.
func EvaluateDefaultTerminalDelegation(delegationConsole, delegationTerminal string) DefaultTerminalDriftReport {
	dc := strings.TrimSpace(delegationConsole)
	dt := strings.TrimSpace(delegationTerminal)
	rep := DefaultTerminalDriftReport{
		Checked:            true,
		Healthy:            true,
		DelegationConsole:  dc,
		DelegationTerminal: dt,
	}
	consoleDrifted := dc != "" && !strings.EqualFold(dc, WindowsConhostDelegationCLSID)
	terminalDrifted := dt != "" && !strings.EqualFold(dt, WindowsConhostDelegationCLSID)
	if consoleDrifted || terminalDrifted {
		rep.Healthy = false
		rep.Reason = fmt.Sprintf("HKCU\\Console\\%%%%Startup drifted from Windows Conhost (%s): DelegationConsole=%q DelegationTerminal=%q",
			WindowsConhostDelegationCLSID, dc, dt)
		rep.Remediation = fmt.Sprintf("Set DelegationConsole and DelegationTerminal under HKCU:\\Console\\%%%%Startup to %s", WindowsConhostDelegationCLSID)
	}
	return rep
}
