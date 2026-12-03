//go:build !windows

package windowgate

import "strings"

// WindowsConhostDelegationCLSID is the Windows Inbox Console Host CLSID
// ({B23D10C0-E52E-411E-9D5B-C09FDF709C7D}).
const WindowsConhostDelegationCLSID = "{B23D10C0-E52E-411E-9D5B-C09FDF709C7D}"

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

// CheckDefaultTerminalDelegation is a no-op off Windows.
func CheckDefaultTerminalDelegation() DefaultTerminalDriftReport {
	return DefaultTerminalDriftReport{Checked: false, Healthy: true}
}

// EvaluateDefaultTerminalDelegation judges observed HKCU\Console\%%Startup CLSIDs.
func EvaluateDefaultTerminalDelegation(delegationConsole, delegationTerminal string) DefaultTerminalDriftReport {
	dc := strings.TrimSpace(delegationConsole)
	dt := strings.TrimSpace(delegationTerminal)
	rep := DefaultTerminalDriftReport{
		Checked:            true,
		Healthy:            true,
		DelegationConsole:  dc,
		DelegationTerminal: dt,
	}
	if (dc != "" && !strings.EqualFold(dc, WindowsConhostDelegationCLSID)) ||
		(dt != "" && !strings.EqualFold(dt, WindowsConhostDelegationCLSID)) {
		rep.Healthy = false
		rep.Reason = "HKCU\\Console\\%%Startup drifted from Windows Conhost"
		rep.Remediation = "Set DelegationConsole and DelegationTerminal to " + WindowsConhostDelegationCLSID
	}
	return rep
}
