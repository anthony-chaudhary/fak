package windowgate

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func TestPSInstallerRules(t *testing.T) {
	cases := []struct {
		name string
		src  string
		bad  bool
	}{
		{"s4u-clean",
			"$p = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType S4U\n" +
				"Register-ScheduledTask -TaskName T -Action $a -Principal $p\n", false},
		{"system-principal-clean",
			"$p = New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount\n" +
				"Register-ScheduledTask -TaskName T -Action $a -Principal $p\n", false},
		{"headless-without-safe-principal-fails",
			"$a = New-ScheduledTaskAction -Execute conhost.exe -Argument '--headless powershell.exe -File w.ps1'\n" +
				"Register-ScheduledTask -TaskName T -Action $a\n", true},
		{"schtasks-without-IT-fails",
			"schtasks /Create /TN T /SC MINUTE /MO 5 /TR \"python x.py\" /RL LIMITED /F\n", true},
		{"schtasks-system-clean",
			"schtasks /Create /TN T /SC MINUTE /MO 5 /RU SYSTEM /TR \"python x.py\" /RL LIMITED /F\n", false},
		{"conhost-headless-does-not-excuse-interactive-principal",
			"$a = New-ScheduledTaskAction -Execute conhost.exe -Argument '--headless powershell.exe -File w.ps1'\n" +
				"$p = New-ScheduledTaskPrincipal -LogonType Interactive\n" +
				"Register-ScheduledTask -TaskName T -Action $a -Principal $p\n", true},
		{"explicit-interactive-without-headless-fails",
			"$a = New-ScheduledTaskAction -Execute python.exe -Argument x.py\n" +
				"$p = New-ScheduledTaskPrincipal -LogonType Interactive\n" +
				"Register-ScheduledTask -TaskName T -Action $a -Principal $p\n", true},
		{"schtasks-with-IT-fails",
			"schtasks /Create /TN T /SC MINUTE /MO 5 /TR \"python x.py\" /IT /F\n", true},
		{"register-without-principal-defaults-interactive-fails",
			"$a = New-ScheduledTaskAction -Execute python.exe -Argument x.py\n" +
				"Register-ScheduledTask -TaskName T -Action $a\n", true},
		{"non-task-ps1-ignored",
			"Write-Output 'helper'\nStart-Process notepad -WindowStyle Hidden\n", false},
		// A capture/export tool documents the restore command for a human; it
		// installs nothing. Reading its prose as an installer reds the tree on a
		// doc line (tools/capture_fleet_task_xml.ps1).
		{"register-in-block-comment-is-prose",
			"<#\nRestore:\n  Register-ScheduledTask -TaskName T -Xml (Get-Content -Raw t.xml)\n#>\n" +
				"$xml = Export-ScheduledTask -TaskName T\n", false},
		{"register-in-line-comment-is-prose",
			"# Register-ScheduledTask -TaskName T -Action $a\nExport-ScheduledTask -TaskName T\n", false},
		{"schtasks-create-in-comment-is-prose",
			"<# schtasks /Create /TN T /SC MINUTE /TR 'x.py' #>\nWrite-Output 'export only'\n", false},
		// The exemptions are code-only too: prose cannot excuse a live install.
		{"s4u-only-in-comment-does-not-excuse",
			"# the installer below should use -LogonType S4U one day\n" +
				"$a = New-ScheduledTaskAction -Execute python.exe -Argument x.py\n" +
				"Register-ScheduledTask -TaskName T -Action $a\n", true},
		{"headless-only-in-comment-does-not-excuse",
			"<# a conhost.exe --headless wrapper is the other fix #>\n" +
				"$p = New-ScheduledTaskPrincipal -LogonType Interactive\n" +
				"Register-ScheduledTask -TaskName T -Action $a -Principal $p\n", true},
		// A `#` that is not at a token boundary does not open a comment, so real
		// code after it still counts.
		{"hash-inside-a-word-is-not-a-comment",
			"$tag = 'run#1'; Register-ScheduledTask -TaskName T -Action $a\n", true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, bad := PSInstallerViolation(c.name+".ps1", c.src)
			if bad != c.bad {
				t.Fatalf("PSInstallerViolation bad=%v, want %v", bad, c.bad)
			}
		})
	}
}

func TestPSInstallerAllowsOnlyExactHostRelaunchDesktopAdapter(t *testing.T) {
	const exact = `$brokerSpool = Join-Path (Split-Path -Parent $Log) 'relaunch'
$brokerArgs = "host-relaunch-broker --dir ` + "`" + `"$brokerSpool` + "`" + `""
$brokerAction = New-ScheduledTaskAction -Execute $fak -Argument $brokerArgs
$brokerPrincipal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
$brokerTrigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$brokerSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 2)
New-Item -ItemType Directory -Force -Path $brokerSpool -ErrorAction Stop
Register-ScheduledTask -TaskName 'FakStallMonitor' -Action $action -Principal $principal
Register-ScheduledTask -TaskName 'FakHostRelaunchBroker' -Action $brokerAction -Principal $brokerPrincipal -Trigger $brokerTrigger -Settings $brokerSettings -Force -ErrorAction Stop
$broker = Get-ScheduledTask -TaskName 'FakHostRelaunchBroker' -ErrorAction Stop
if ($broker.Principal.LogonType -ne 'InteractiveToken') { throw 'wrong broker principal' }
if ($broker.Actions.Execute -ne $fak -or $broker.Actions.Arguments -ne $brokerArgs) { throw 'action mismatch' }
if (-not (Test-Path -LiteralPath $broker.Actions.Execute -PathType Leaf)) { throw 'missing executable' }
if (-not (Test-Path -LiteralPath $brokerSpool -PathType Container)) { throw 'missing spool' }
$brokerInfo = Get-ScheduledTaskInfo -TaskName 'FakHostRelaunchBroker' -ErrorAction Stop
if ([uint32]$brokerInfo.LastTaskResult -eq 0x80070002) { throw 'executable not found' }
`
	if v, bad := PSInstallerViolation("tools/fak_stall_monitor.ps1", exact); bad {
		t.Fatalf("exact desktop adapter contract rejected: %s", v)
	}

	for _, tc := range []struct {
		name string
		rel  string
		src  string
	}{
		{name: "ordinary interactive task", rel: "tools/ordinary.ps1", src: strings.Replace(exact, "FakHostRelaunchBroker", "OrdinaryTask", 1)},
		{name: "wrong task identity", rel: "tools/fak_stall_monitor.ps1", src: strings.ReplaceAll(exact, "FakHostRelaunchBroker", "OtherBroker")},
		{name: "wrong adapter verb", rel: "tools/fak_stall_monitor.ps1", src: strings.Replace(exact, "host-relaunch-broker", "serve", 1)},
		{name: "wrong action", rel: "tools/fak_stall_monitor.ps1", src: strings.Replace(exact, "-Execute $fak -Argument $brokerArgs", "-Execute powershell.exe -Argument $brokerArgs", 1)},
		{name: "wrong run-as user", rel: "tools/fak_stall_monitor.ps1", src: strings.Replace(exact, "$env:USERNAME -LogonType Interactive", "SYSTEM -LogonType Interactive", 1)},
		{name: "elevated broker", rel: "tools/fak_stall_monitor.ps1", src: strings.Replace(exact, "-RunLevel Limited", "-RunLevel Highest", 1)},
		{name: "wrong trigger", rel: "tools/fak_stall_monitor.ps1", src: strings.Replace(exact, "-AtLogOn -User $env:USERNAME", "-AtStartup", 1)},
		{name: "missing execution limit", rel: "tools/fak_stall_monitor.ps1", src: strings.Replace(exact, " -ExecutionTimeLimit (New-TimeSpan -Minutes 2)", "", 1)},
		{name: "missing principal read-back", rel: "tools/fak_stall_monitor.ps1", src: strings.Replace(exact, "if ($broker.Principal.LogonType -ne 'InteractiveToken')", "if ($broker.Principal.LogonType -ne 'S4U')", 1)},
		{name: "missing action read-back", rel: "tools/fak_stall_monitor.ps1", src: strings.Replace(exact, "if ($broker.Actions.Execute -ne $fak -or $broker.Actions.Arguments -ne $brokerArgs)", "if ($false)", 1)},
		{name: "second interactive task", rel: "tools/fak_stall_monitor.ps1", src: exact + "$other = New-ScheduledTaskPrincipal -LogonType Interactive\nRegister-ScheduledTask -TaskName Other -Principal $other\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, bad := PSInstallerViolation(tc.rel, tc.src); !bad {
				t.Fatal("interactive task escaped the general detector")
			}
		})
	}
}

func TestPSStartProcessRules(t *testing.T) {
	src := "Start-Process -FilePath powershell.exe -ArgumentList '-NoProfile'\n"
	if got := PSStartProcessViolations("tools/x.ps1", src); len(got) != 1 {
		t.Fatalf("PSStartProcessViolations = %d %v, want 1", len(got), got)
	}
	hidden := "Start-Process -FilePath powershell.exe `\n  -ArgumentList '-NoProfile' `\n  -WindowStyle Hidden\n"
	if got := PSStartProcessViolations("tools/x.ps1", hidden); len(got) != 0 {
		t.Fatalf("hidden Start-Process should be clean, got %v", got)
	}
	noNewWindow := "Start-Process -FilePath curl.exe -ArgumentList '-L' -NoNewWindow\n"
	if got := PSStartProcessViolations("tools/x.ps1", noNewWindow); len(got) != 0 {
		t.Fatalf("NoNewWindow Start-Process should be clean, got %v", got)
	}
	comment := "<# Start-Process in docs #>\n# Start-Process also ignored\n"
	if got := PSStartProcessViolations("tools/x.ps1", comment); len(got) != 0 {
		t.Fatalf("comments should not be executable Start-Process findings, got %v", got)
	}
}

func TestClassifyLiveScheduledTasks(t *testing.T) {
	rep := ClassifyLiveScheduledTasks([]LiveScheduledTask{
		{
			TaskPath: "\\", TaskName: "Visible", State: "Ready", LogonType: "InteractiveToken",
			Execute: "cmd.exe", Arguments: "/c C:\\work\\fak\\tools\\tick.bat",
		},
		{
			TaskPath: "\\", TaskName: "Headless", State: "Ready", LogonType: "3",
			Execute: "conhost.exe", Arguments: "--headless powershell.exe -WindowStyle Hidden -File C:\\work\\fak\\tools\\tick.ps1",
		},
		{
			TaskPath: "\\", TaskName: "PythonW", State: "Ready", LogonType: "3",
			Execute: "C:\\Python313\\pythonw.exe", Arguments: "C:\\work\\fak\\tools\\guard.py",
		},
		{
			TaskPath: "\\", TaskName: "DisabledVisible", State: "Disabled", LogonType: "3",
			Execute: "bash.exe", Arguments: "-lc C:\\work\\fak\\scripts\\tick.sh",
		},
		{
			TaskPath: "\\", TaskName: "OffDesktop", State: "Ready", LogonType: "S4U",
			Execute: "cmd.exe", Arguments: "/c C:\\work\\fak\\tools\\tick.bat",
		},
		{
			TaskPath: "\\", TaskName: "VisibleFak", State: "Ready", LogonType: "InteractiveToken",
			Execute: `C:\Users\example\bin\fak.exe`, Arguments: "dispatch auto --live",
		},
		{
			TaskPath: "\\GoogleUserPEH\\", TaskName: "ChromeHelper", State: "Ready", LogonType: "InteractiveToken",
			Execute:   `"C:\Program Files\Google\Chrome\Application\PlatformExperienceHelper\platform_experience_helper.exe"`,
			Arguments: "--chrome-upload-metrics",
		},
		{
			TaskPath: "\\", TaskName: "PwshHidden", State: "Ready", LogonType: "Interactive",
			Execute:   `C:\Users\example\AppData\Local\Microsoft\WindowsApps\pwsh.exe`,
			Arguments: `-NoProfile -NonInteractive -WindowStyle Hidden -Command "fak serve"`,
		},
		{
			TaskPath: "\\", TaskName: "FakRunDirect", State: "Ready", LogonType: "Interactive",
			Execute:   `C:\Users\example\go\bin\fak-run.exe`,
			Arguments: `fak-sync agentctl recover`,
		},
		{
			TaskPath: "\\", TaskName: "BatchScript", State: "Ready", LogonType: "Interactive",
			Execute:   `C:\Users\example\AppData\Local\Temp\huskdel.cmd`,
			Arguments: "",
		},
		{
			TaskPath: "\\", TaskName: "SSHTunnel", State: "Ready", LogonType: "Interactive",
			Execute:   `C:\Windows\System32\OpenSSH\ssh.exe`,
			Arguments: `-N -L 127.0.0.1:18094:127.0.0.1:8080 strix3`,
		},
	})
	joinedViolations := strings.Join(rep.Violations, "\n")
	for _, want := range []string{"VisibleFak", "PwshHidden", "FakRunDirect", "BatchScript", "SSHTunnel"} {
		if !strings.Contains(joinedViolations, want) {
			t.Fatalf("violations missing %s: %v", want, rep.Violations)
		}
	}
	if len(rep.Violations) != 6 { //boundarylint:ignore CHANGE_DETECTOR_TEST six visible interactive task fixtures each raise one violation
		t.Fatalf("violations = %d %v, want 6 visible interactive tasks", len(rep.Violations), rep.Violations)
	}
	if len(rep.Watchlist) != 3 {
		t.Fatalf("watchlist = %d %v, want hidden/headless/pythonw/disabled rows", len(rep.Watchlist), rep.Watchlist)
	}
}

func TestClassifyLiveScheduledTasksTestExe(t *testing.T) {
	rep := ClassifyLiveScheduledTasks([]LiveScheduledTask{
		{
			TaskPath:  "\\",
			TaskName:  "FleetStaleWorkGarden",
			State:     "Ready",
			LogonType: "InteractiveToken",
			Execute:   `C:\Users\example\AppData\Local\Temp\fak.test.exe`,
			Arguments: `-test.run TestStale`,
		},
	})
	if len(rep.Violations) != 1 || !strings.Contains(rep.Violations[0], "FleetStaleWorkGarden") {
		t.Fatalf("expected *.test.exe interactive task to be flagged as violation, got violations=%v watchlist=%v", rep.Violations, rep.Watchlist)
	}
}

func TestEvaluateDefaultTerminalDelegation(t *testing.T) {
	if got := EvaluateDefaultTerminalDelegation("", ""); !got.Healthy {
		t.Fatalf("empty CLSIDs should be healthy, got %+v", got)
	}
	if got := EvaluateDefaultTerminalDelegation(WindowsConhostDelegationCLSID, WindowsConhostDelegationCLSID); !got.Healthy {
		t.Fatalf("conhost CLSIDs should be healthy, got %+v", got)
	}
	wt := EvaluateDefaultTerminalDelegation("{2EACA947-7F5F-4CFA-BA87-8F7FBEEFBE69}", "{E12CFF52-A866-4C77-9A90-F570A7AA2C6B}")
	if wt.Healthy || wt.Reason == "" || wt.Remediation == "" {
		t.Fatalf("Windows Terminal CLSIDs should be reported unhealthy with reason and remediation, got %+v", wt)
	}
}

func TestClassifyVisibleWindows(t *testing.T) {
	rep := ClassifyVisibleWindows([]VisibleWindow{
		{
			PID: 1, Name: "powershell", Title: "worker", Path: `C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe`,
			CommandLine: `powershell.exe -File C:\work\fak\tools\tick.ps1`,
		},
		{
			PID: 2, Name: "WindowsTerminal", Title: "dev shell",
			CommandLine: `"C:\Program Files\WindowsTerminal.exe"`,
		},
		{
			PID: 3, Name: "chrome", Title: "Apply",
			CommandLine:       `chrome.exe --remote-debugging-port=9223 --window-position=-32000,-32000 --user-data-dir=C:\Users\example\AppData\Local\Chrome-CDP-Apply-anthony-1 --single-argument https://example.test/oauth?state=abc&code_challenge=def`,
			ParentPID:         26560,
			ParentName:        "python.exe",
			ParentCommandLine: `python.exe C:\work\job\scripts\run_apply_next_xco_tick.py --profile anthony --keep-going`,
		},
		{
			PID: 4, Name: "Slack", Title: "fleet-status",
		},
		{
			PID: 5, Name: "gh", Title: "gh issue create",
			CommandLine:       `gh issue create --title "T" --body-file -`,
			ParentPID:         41600,
			ParentName:        "python.exe",
			ParentCommandLine: `python.exe C:\Users\example\AppData\Local\Temp\claude\C--work-fak\scratchpad\file_issues.py`,
		},
	})
	if len(rep.Violations) != 2 {
		t.Fatalf("visible violations = %d %v, want repo-owned powershell and gh automation", len(rep.Violations), rep.Violations)
	}
	if len(rep.Watchlist) != 2 {
		t.Fatalf("visible watchlist = %d %v, want terminal + browser automation", len(rep.Watchlist), rep.Watchlist)
	}
	if len(rep.Findings) != 4 {
		t.Fatalf("visible findings = %d %+v, want structured rows for classified windows", len(rep.Findings), rep.Findings)
	}
	var gh *VisibleWindowFinding
	var browser *VisibleWindowFinding
	for i := range rep.Findings {
		if rep.Findings[i].Category == "repo_github_cli_window" {
			gh = &rep.Findings[i]
		}
		if rep.Findings[i].Category == "browser_automation" {
			browser = &rep.Findings[i]
		}
	}
	if gh == nil || gh.Level != "violation" || gh.ParentName != "python.exe" ||
		!strings.Contains(gh.ParentCommandLine, `Temp\claude`) {
		t.Fatalf("gh automation finding = %+v, want hard violation with parent attribution", gh)
	}
	if browser == nil {
		t.Fatalf("missing browser automation finding: %+v", rep.Findings)
	}
	if browser.Browser == nil || browser.Browser.RemoteDebuggingPort != "9223" ||
		browser.Browser.Profile != "Chrome-CDP-Apply-anthony-1" || !browser.Browser.Offscreen {
		t.Fatalf("browser details = %+v, want port/profile/offscreen attribution", browser.Browser)
	}
	if browser.ParentPID != 26560 || browser.ParentName != "python.exe" ||
		!strings.Contains(browser.ParentCommandLine, "run_apply_next_xco_tick.py") {
		t.Fatalf("parent attribution = pid %d name %q cmd %q", browser.ParentPID, browser.ParentName, browser.ParentCommandLine)
	}
	if !strings.Contains(browser.Message, "profile=Chrome-CDP-Apply-anthony-1") ||
		!strings.Contains(browser.Message, "parent=python.exe[26560]") {
		t.Fatalf("browser message lacks attribution hints: %s", browser.Message)
	}
	for _, row := range append(rep.Violations, rep.Watchlist...) {
		if strings.Contains(row, "state=abc") || strings.Contains(row, "code_challenge=def") || strings.Contains(row, "https://example.test") {
			t.Fatalf("visible window row leaked URL credentials: %s", row)
		}
	}
	for _, finding := range rep.Findings {
		if strings.Contains(finding.CommandLine, "state=abc") || strings.Contains(finding.CommandLine, "code_challenge=def") || strings.Contains(finding.CommandLine, "https://example.test") {
			t.Fatalf("visible window finding leaked URL credentials: %+v", finding)
		}
	}
}

func TestClassifyVisibleWindowsDeduplicatesAndIgnoresSelf(t *testing.T) {
	rep := ClassifyVisibleWindows([]VisibleWindow{
		// Two duplicate windows with identical attributes
		{
			PID: 101, Name: "pwsh", Title: "worker", Path: `C:\Program Files\PowerShell\7\pwsh.exe`,
			CommandLine: `pwsh.exe -File C:\work\fak\tools\tick.ps1`,
		},
		{
			PID: 101, Name: "pwsh", Title: "worker", Path: `C:\Program Files\PowerShell\7\pwsh.exe`,
			CommandLine: `pwsh.exe -File C:\work\fak\tools\tick.ps1`,
		},
		// Self-process running windowgate
		{
			PID: 102, Name: "powershell", Title: "scanner",
			CommandLine: `powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process"`,
		},
		{
			PID: 103, Name: "fak", Title: "windowgate run",
			CommandLine: `fak.exe windowgate --visible-windows`,
		},
		// WindowsTerminal launched in repo directory should be advisory watchlist, not a violation
		{
			PID: 104, Name: "WindowsTerminal", Title: "repo terminal",
			CommandLine: `"C:\Program Files\WindowsApps\Microsoft.WindowsTerminal_1.0\WindowsTerminal.exe" -d C:\work\fak`,
		},
	})
	if len(rep.Violations) != 1 {
		t.Fatalf("violations = %d %v, want exactly 1 deduplicated pwsh violation (self-processes ignored, WindowsTerminal on watchlist)", len(rep.Violations), rep.Violations)
	}
	if len(rep.Watchlist) != 1 {
		t.Fatalf("watchlist = %d %v, want exactly 1 WindowsTerminal entry", len(rep.Watchlist), rep.Watchlist)
	}
	if len(rep.Findings) != 2 {
		t.Fatalf("findings = %d %+v, want 2 findings (1 violation, 1 watchlist)", len(rep.Findings), rep.Findings)
	}
	hasRepoTool := false
	hasConsoleTool := false
	for _, f := range rep.Findings {
		if f.Category == "repo_console_tool" {
			hasRepoTool = true
		}
		if f.Category == "console_tool" {
			hasConsoleTool = true
		}
	}
	if !hasRepoTool || !hasConsoleTool {
		t.Fatalf("expected repo_console_tool and console_tool in findings: %+v", rep.Findings)
	}
}

func TestClassifyLiveProcesses(t *testing.T) {
	rep := ClassifyLiveProcesses([]LiveProcess{
		{
			PID: 10, Name: "gh.exe",
			CommandLine:       `gh issue create --title "T" --body-file -`,
			ParentPID:         9,
			ParentName:        "python.exe",
			ParentCommandLine: `python.exe C:\Users\example\AppData\Local\Temp\claude\C--work-fak\scratchpad\file_issues.py`,
		},
		{
			PID: 11, Name: "cmd.exe",
			CommandLine: "",
			ParentPID:   8,
			ParentName:  "python.exe",
		},
		{
			PID: 12, Name: "chrome.exe",
			CommandLine:       `chrome.exe --remote-debugging-port=9223 --window-position=-32000,-32000 --user-data-dir=C:\Users\example\AppData\Local\Chrome-CDP-Apply-anthony-1`,
			ParentPID:         7,
			ParentName:        "python.exe",
			ParentCommandLine: `python.exe C:\work\job\scripts\run_apply_next_xco_tick.py --profile anthony`,
		},
		{
			PID: 13, Name: "chrome.exe",
			CommandLine: `chrome.exe --type=renderer --remote-debugging-port=9223 --user-data-dir=C:\Users\example\AppData\Local\Chrome-CDP-Apply-anthony-1`,
		},
		{
			PID: 14, Name: "notepad.exe", CommandLine: "notepad.exe",
		},
		{
			PID: 15, Name: "pwsh.exe",
			CommandLine: `pwsh.exe -Command "go run ./cmd/fak windowgate --live-processes"`,
		},
	})
	if len(rep.Violations) != 1 {
		t.Fatalf("live process violations = %v, want gh automation to fail hard", rep.Violations)
	}
	if len(rep.Watchlist) != 2 {
		t.Fatalf("live process watchlist = %d %v, want unreadable cmd + browser", len(rep.Watchlist), rep.Watchlist)
	}
	if rep.Observed["gh.exe"] != 1 || rep.Observed["cmd.exe"] != 1 || rep.Observed["chrome.exe"] != 1 {
		t.Fatalf("observed counts = %+v, want gh/cmd/top-level-chrome counts", rep.Observed)
	}
	if rep.Unreadable["cmd.exe"] != 1 {
		t.Fatalf("unreadable counts = %+v, want cmd=1", rep.Unreadable)
	}
	cats := map[string]int{}
	for _, finding := range rep.Findings {
		cats[finding.Category]++
		if strings.Contains(finding.CommandLine, "https://example.test") {
			t.Fatalf("unexpected URL leak in live process finding: %+v", finding)
		}
	}
	if cats["repo_github_cli_process"] != 1 || cats["unattributed_console_process"] != 1 || cats["browser_automation_process"] != 1 {
		t.Fatalf("categories = %+v, want gh/process/browser live-process classes", cats)
	}
	var browser *LiveProcessFinding
	for i := range rep.Findings {
		if rep.Findings[i].Category == "browser_automation_process" {
			browser = &rep.Findings[i]
			break
		}
	}
	if browser == nil || browser.Browser == nil ||
		browser.Browser.RemoteDebuggingPort != "9223" ||
		browser.Browser.Profile != "Chrome-CDP-Apply-anthony-1" ||
		!browser.Browser.Offscreen {
		t.Fatalf("browser live-process finding = %+v, want CDP attribution", browser)
	}
}

func TestPySpawnRules(t *testing.T) {
	cases := []struct {
		name string
		src  string
		want int
	}{
		{"non-optin-ignored",
			"import subprocess\nsubprocess.run(['git', 'status'])\n", 0},
		{"optin-missing-flag-flagged",
			"no_window_creationflags = 1\nimport subprocess\nsubprocess.run(['taskkill', '/PID', '1'])\n", 1},
		{"optin-with-flag-clean",
			"from x import no_window_creationflags\nimport subprocess\n" +
				"subprocess.run(['git', 'log'], creationflags=no_window_creationflags())\n", 0},
		{"kwargs-splat-counts",
			"no_window_creationflags = 1\nimport subprocess\nkw = {}\nsubprocess.Popen(['claude'], **kw)\n", 0},
		{"posix-only-exempt",
			"no_window_creationflags = 1\nimport subprocess\nsubprocess.run(['pgrep', '-fa', 'w'])\n", 0},
		{"nested-join-paren-balanced",
			"no_window_creationflags = 1\nimport subprocess\n" +
				"subprocess.run(['pgrep', '-fa', '|'.join(M)])\n", 0},
		{"string-with-paren-does-not-confuse",
			"no_window_creationflags = 1\nimport subprocess\n" +
				"subprocess.run(['echo', 'a)b'], creationflags=cf)\n", 0},
		{"multiline-call-with-flag-clean",
			"no_window_creationflags = 1\nimport subprocess\n" +
				"subprocess.run(\n  ['git', 'log'],\n  capture_output=True,\n  creationflags=cf,\n)\n", 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := PySpawnViolations(c.name+".py", c.src)
			if len(got) != c.want {
				t.Fatalf("PySpawnViolations = %d %v, want %d", len(got), got, c.want)
			}
		})
	}
}

func TestEverySpawnConstructorChecked(t *testing.T) {
	for _, ctor := range []string{"run", "Popen", "call", "check_call", "check_output"} {
		src := "no_window_creationflags = 1\nimport subprocess\nsubprocess." + ctor + "(['git', 'x'])\n"
		if got := PySpawnViolations("m.py", src); len(got) != 1 {
			t.Errorf("ctor %s: got %d violations, want 1", ctor, len(got))
		}
	}
}

func TestPySpawnCandidatesSurfaceNonOptInConsoleTools(t *testing.T) {
	src := "import subprocess\nsubprocess.run(['gh', 'issue', 'list'])\n"
	if got := PySpawnCandidates("m.py", src); len(got) != 1 {
		t.Fatalf("PySpawnCandidates = %d %v, want 1 advisory row", len(got), got)
	}
	clean := "import subprocess\nsubprocess.run(['gh', 'issue', 'list'], creationflags=no_window_creationflags())\n"
	if got := PySpawnCandidates("m.py", clean); len(got) != 0 {
		t.Fatalf("suppressed candidate should be clean, got %v", got)
	}
	optIn := "no_window_creationflags = 1\nimport subprocess\nsubprocess.run(['gh', 'issue', 'list'])\n"
	if got := PySpawnCandidates("m.py", optIn); len(got) != 0 {
		t.Fatalf("opt-in module belongs to hard violation path, got advisory %v", got)
	}
	if got := PySpawnCandidates("tools/m_test.py", src); len(got) != 0 {
		t.Fatalf("test fixtures should not enter the operator watchlist, got %v", got)
	}
	if got := PySpawnCandidates("examples/demo.py", src); len(got) != 0 {
		t.Fatalf("manual examples should not enter the operator watchlist, got %v", got)
	}
	installed := "import subprocess\nfrom dispatch_worker import install_no_window_subprocess_defaults\ninstall_no_window_subprocess_defaults(subprocess)\nsubprocess.run(['gh'])\n"
	if got := PySpawnCandidates("tools/m.py", installed); len(got) != 0 {
		t.Fatalf("installer-covered module should be clean, got %v", got)
	}
	spacedInstalled := "import subprocess\ninstall_no_window_subprocess_defaults( subprocess )\nsubprocess.run(['gh'])\n"
	if got := PySpawnCandidates("tools/m.py", spacedInstalled); len(got) != 0 {
		t.Fatalf("spaced installer call should be clean, got %v", got)
	}
}

func TestPyHardBackgroundPathFlagsVariableSpawns(t *testing.T) {
	src := "import subprocess\n\ndef run_text(cmd):\n    return subprocess.run(cmd, capture_output=True)\n\ndef fetch():\n    return run_text(['gh', 'issue', 'list'])\n"
	got := PySpawnViolations("tools/issue_lane_router.py", src)
	if len(got) != 1 {
		t.Fatalf("PySpawnViolations = %d %v, want hard-path variable spawn violation", len(got), got)
	}
	if !strings.Contains(got[0], ReasonUnsuppressedSpawn) {
		t.Fatalf("violation lacks reason token: %v", got)
	}
}

func TestPyHardBackgroundPathAllowsDefaultSuppressor(t *testing.T) {
	src := "import subprocess\nfrom dispatch_worker import install_no_window_subprocess_defaults\ninstall_no_window_subprocess_defaults(subprocess)\n\ndef run_text(cmd):\n    return subprocess.run(cmd, capture_output=True)\n"
	if got := PySpawnViolations("tools/issue_closure_audit.py", src); len(got) != 0 {
		t.Fatalf("default suppressor should satisfy hard background path, got %v", got)
	}
}

func TestPySpawnCandidatesIgnoreStringLiterals(t *testing.T) {
	src := "cell = '''\nsubprocess.run([\"git\", \"status\"])\n'''\n# subprocess.run(['gh'])\n"
	if got := PySpawnCandidates("tools/gen.py", src); len(got) != 0 {
		t.Fatalf("string/comment subprocess text should not be executable watchlist, got %v", got)
	}
}

func TestGoDispatchExecRules(t *testing.T) {
	cases := []struct {
		name string
		rel  string
		src  string
		want int
	}{
		{"non-dispatch-go-ignored",
			"cmd/fak/serve.go",
			"package main\nimport \"os/exec\"\nfunc f(){ cmd := exec.Command(\"git\"); _, _ = cmd.Output() }\n",
			0},
		{"go-toolchain-missing-hook-flagged-everywhere",
			"internal/example/build.go",
			"package example\nimport \"os/exec\"\nfunc f(){\n cmd := exec.Command(\"go\", \"mod\", \"download\")\n _, _ = cmd.Output()\n}\n",
			1},
		{"go-toolchain-constructor-clean-everywhere",
			"internal/example/build.go",
			"package example\nimport \"github.com/anthony-chaudhary/fak/internal/windowgate\"\nfunc f(){\n cmd := windowgate.Command(\"go\", \"tool\", \"compile\")\n _, _ = cmd.Output()\n}\n",
			0},
		{"dispatch-helper-missing-hook-flagged",
			"cmd/fak/dispatch_tick.go",
			"package main\nimport \"os/exec\"\nfunc f(){\n cmd := exec.Command(\"git\", \"status\")\n cmd.Dir = \".\"\n _, _ = cmd.Output()\n}\n",
			1},
		{"dispatch-helper-hook-clean",
			"cmd/fak/dispatch_tick.go",
			"package main\nimport \"os/exec\"\nfunc f(){\n cmd := exec.CommandContext(ctx, \"git\", \"status\")\n cmd.Dir = \".\"\n configureDispatchHelperCommand(cmd)\n _, _ = cmd.CombinedOutput()\n}\n",
			0},
		{"dispatch-worker-spawn-clean",
			"cmd/fak/dispatch_tick.go",
			"package main\nimport \"os/exec\"\nfunc f(){\n cmd := exec.Command(exe, args...)\n configureDispatchSpawn(cmd)\n _ = cmd.Start()\n}\n",
			0},
		{"gardenbundle-background-helper-missing-hook-flagged",
			"internal/gardenbundle/gardenbundle.go",
			"package gardenbundle\nimport \"os/exec\"\nfunc f(){\n cmd := exec.Command(\"git\", \"rev-parse\", \"HEAD\")\n _, _ = cmd.Output()\n}\n",
			1},
		{"generic-background-hook-clean",
			"internal/gardenbundle/gardenbundle.go",
			"package gardenbundle\nimport (\n \"os/exec\"\n \"github.com/anthony-chaudhary/fak/internal/windowgate\"\n)\nfunc f(){\n cmd := exec.Command(\"git\", \"rev-parse\", \"HEAD\")\n windowgate.ConfigureBackgroundCommand(cmd)\n _, _ = cmd.Output()\n}\n",
			0},
		{"sysproc-background-hook-clean",
			"internal/gardenbundle/gardenbundle.go",
			"package gardenbundle\nimport (\n \"os/exec\"\n \"github.com/anthony-chaudhary/fak/pkg/sysproc\"\n)\nfunc f(){\n cmd := exec.Command(\"git\", \"rev-parse\", \"HEAD\")\n sysproc.ConfigureBackground(cmd)\n _, _ = cmd.Output()\n}\n",
			0},
		{"sysproc-detached-hook-clean",
			"internal/gardenbundle/gardenbundle.go",
			"package gardenbundle\nimport (\n \"os/exec\"\n \"github.com/anthony-chaudhary/fak/pkg/sysproc\"\n)\nfunc f(){\n cmd := exec.Command(\"git\", \"rev-parse\", \"HEAD\")\n sysproc.ConfigureDetached(cmd)\n _, _ = cmd.Output()\n}\n",
			0},
		{"sysproc-processgroup-hook-clean",
			"internal/gardenbundle/gardenbundle.go",
			"package gardenbundle\nimport (\n \"os/exec\"\n \"github.com/anthony-chaudhary/fak/pkg/sysproc\"\n)\nfunc f(){\n cmd := exec.Command(\"git\", \"rev-parse\", \"HEAD\")\n sysproc.ConfigureProcessGroup(cmd)\n _, _ = cmd.Output()\n}\n",
			0},
		{"sysproc-command-constructor-clean",
			"internal/example/build.go",
			"package example\nimport \"github.com/anthony-chaudhary/fak/pkg/sysproc\"\nfunc f(){\n cmd := sysproc.Command(\"go\", \"tool\", \"compile\")\n _, _ = cmd.Output()\n}\n",
			0},
		{"sysproc-commandcontext-constructor-clean",
			"internal/example/build.go",
			"package example\nimport (\n \"context\"\n \"github.com/anthony-chaudhary/fak/pkg/sysproc\"\n)\nfunc f(){\n cmd := sysproc.CommandContext(context.Background(), \"go\", \"tool\", \"compile\")\n _, _ = cmd.Output()\n}\n",
			0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := GoExecViolations(c.rel, c.src)
			if len(got) != c.want {
				t.Fatalf("GoExecViolations = %d %v, want %d", len(got), got, c.want)
			}
		})
	}
}

func TestFakTestRunnerSuppressesGoToolchainWindow(t *testing.T) {
	root := repoRoot(t)
	src, err := os.ReadFile(filepath.Join(root, "cmd", "fak", "testrepair.go"))
	if err != nil {
		t.Fatal(err)
	}
	text := string(src)
	if !strings.Contains(text, "windowgate.Command(argv[0], argv[1:]...)") {
		t.Fatal("fak test runner must construct variable Go toolchain commands through windowgate.Command")
	}
}

func TestGoExecViolationsAcceptWindowgateCommandConstructor(t *testing.T) {
	src := `package main
import "github.com/anthony-chaudhary/fak/internal/windowgate"
func f() {
	cmd := windowgate.Command("go", "list", "./...")
	_, _ = cmd.Output()
}`
	if got := GoExecViolations("internal/devcmd/index_graph.go", src); len(got) != 0 {
		t.Fatalf("windowgate.Command must satisfy the no-window launch contract, got %v", got)
	}
}

func TestGoExecViolationsAcceptSysprocCommandConstructor(t *testing.T) {
	src := `package main
import (
	"context"
	"github.com/anthony-chaudhary/fak/pkg/sysproc"
)
func f() {
	cmd := sysproc.Command("go", "list", "./...")
	_, _ = cmd.Output()
	cmd2 := sysproc.CommandContext(context.Background(), "go", "list", "./...")
	_, _ = cmd2.Output()
}`
	if got := GoExecViolations("internal/devcmd/index_graph.go", src); len(got) != 0 {
		t.Fatalf("sysproc.Command must satisfy the no-window launch contract, got %v", got)
	}
}

func TestGoExecViolationsAcceptsWorkerCommandAndFlagsHardBackgroundPaths(t *testing.T) {
	cleanWorker := `package main
import "os/exec"
import "github.com/anthony-chaudhary/fak/internal/windowgate"
func f() {
	cmd := exec.Command("cmd.exe", "/c", "echo ok")
	windowgate.ConfigureWorkerCommand(cmd)
	_ = cmd.Run()
}`
	if got := GoExecViolations("internal/codetools/bash_windows.go", cleanWorker); len(got) != 0 {
		t.Fatalf("ConfigureWorkerCommand must satisfy window suppression, got %v", got)
	}

	unsuppressed := `package main
import "os/exec"
func f() {
	cmd := exec.Command("powershell.exe", "-File", "audit.ps1")
	_ = cmd.Run()
}`
	for _, rel := range []string{
		"cmd/fak/watchdog_audit_run.go",
		"cmd/fak/progress.go",
		"cmd/fak/resume_watchdog_candidates.go",
		"cmd/fak/superloop_liveness.go",
		"cmd/fak/superloop_drive_exec.go",
		"cmd/fak/cron_chain.go",
		"cmd/fak/cron_run.go",
		"cmd/fak/loop.go",
		"cmd/fak/benchloop_fleet.go",
		"cmd/fak/benchpost.go",
		"cmd/fak/codequalityscore.go",
		"cmd/fak/guard_codex.go",
		"cmd/fak/guard_operator_question.go",
		"cmd/fak/guard_plan_oracles.go",
		"internal/agentqueue/actuator.go",
		"internal/appversion/binarydoctor.go",
		"internal/codelint/packs.go",
		"cmd/rsiloop/dosobserve.go",
	} {
		if got := GoExecViolations(rel, unsuppressed); len(got) == 0 {
			t.Fatalf("GoExecViolations(%q) should flag unsuppressed console tool, got none", rel)
		}
	}
}

func TestGoExecCandidatesSurfaceLiteralConsoleTools(t *testing.T) {
	src := "package main\nimport \"os/exec\"\nfunc f(){\n cmd := exec.Command(\"gh\", \"issue\", \"list\")\n _, _ = cmd.Output()\n}\n"
	got := GoExecCandidates("cmd/fak/feature.go", src)
	if len(got) != 1 {
		t.Fatalf("GoExecCandidates = %d %v, want 1 advisory row", len(got), got)
	}
	clean := "package main\nimport \"os/exec\"\nfunc f(){\n cmd := exec.Command(\"gh\", \"issue\", \"list\")\n windowgate.ConfigureBackgroundCommand(cmd)\n _, _ = cmd.Output()\n}\n"
	if got := GoExecCandidates("cmd/fak/feature.go", clean); len(got) != 0 {
		t.Fatalf("configured candidate should be clean, got %v", got)
	}
}

func TestGoExecCandidatesSurfaceInlineConsoleTools(t *testing.T) {
	src := "package main\nimport \"os/exec\"\nfunc f(){\n _, _ = exec.Command(\"git\", \"rev-parse\", \"HEAD\").Output()\n}\n"
	got := GoExecCandidates("internal/x/x.go", src)
	if len(got) != 1 {
		t.Fatalf("GoExecCandidates inline = %d %v, want 1 advisory row", len(got), got)
	}
}

func TestScanTreeIncludesUntrackedGoFiles(t *testing.T) {
	root := t.TempDir()
	runGit(t, root, "init", "-q")
	if err := os.MkdirAll(filepath.Join(root, "cmd", "fak"), 0o755); err != nil {
		t.Fatal(err)
	}
	src := "package main\nimport \"os/exec\"\nfunc f(){\n cmd := exec.Command(\"gh\", \"issue\", \"list\")\n _, _ = cmd.Output()\n}\n"
	if err := os.WriteFile(filepath.Join(root, "cmd", "fak", "untracked.go"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	rep, err := ScanTree(root)
	if err != nil {
		t.Fatalf("scan: %v", err)
	}
	if len(rep.GoCandidates) != 1 {
		t.Fatalf("GoCandidates = %d %v, want the untracked cmd/fak helper observed", len(rep.GoCandidates), rep.GoCandidates)
	}
}

// TestScanFilesScopesToSuppliedSetNotWholeTree is the #5145 unit: ScanFiles audits
// ONLY the caller-supplied paths, so an untracked peer sibling with a real hard popup
// on disk is invisible to it (it is not in the set) while ScanTree over the same tree
// still flags it. This is exactly the push-range vs whole-worktree distinction the
// pre-push gate relies on.
func TestScanFilesScopesToSuppliedSetNotWholeTree(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "cmd", "fak"), 0o755); err != nil {
		t.Fatal(err)
	}
	// A hard UNSUPPRESSED_GO_EXEC under the dispatch* hard path.
	peer := "package main\nimport \"os/exec\"\nfunc f(){\n cmd := exec.Command(\"gh\", \"issue\", \"list\")\n _, _ = cmd.Output()\n}\n"
	if err := os.WriteFile(filepath.Join(root, "cmd", "fak", "dispatch_peer.go"), []byte(peer), 0o644); err != nil {
		t.Fatal(err)
	}
	// A clean file that IS in the supplied set (the "push range").
	if err := os.WriteFile(filepath.Join(root, "cmd", "fak", "clean.go"), []byte("package main\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// ScanFiles over only the clean file: no findings.
	rep, err := ScanFiles(root, []string{"cmd/fak/clean.go"})
	if err != nil {
		t.Fatalf("ScanFiles: %v", err)
	}
	if !rep.OK() || len(rep.GoExecs) != 0 {
		t.Fatalf("ScanFiles over a clean set must be clean, got GoExecs=%v", rep.GoExecs)
	}

	// ScanFiles that DOES include the peer file flags it (detection logic unchanged).
	rep2, err := ScanFiles(root, []string{"cmd/fak/dispatch_peer.go"})
	if err != nil {
		t.Fatalf("ScanFiles: %v", err)
	}
	if len(rep2.GoExecs) != 1 {
		t.Fatalf("ScanFiles including the peer helper should flag it, got GoExecs=%v", rep2.GoExecs)
	}
}

// TestScoreAndObserverHelpersSuppressConsoleChildren is the focused #13602
// contract: these background helpers must apply the existing no-console policy
// before starting a child. ScanFiles uses the same policy as the whole-tree
// guard without making this cheap regression depend on unrelated helper files.
func TestScoreAndObserverHelpersSuppressConsoleChildren(t *testing.T) {
	root := repoRoot(t)
	for _, rel := range []string{
		"cmd/fak/codequalityscore.go",
		"cmd/fak/watchdog_audit_run.go",
		"cmd/rsiloop/dosobserve.go",
	} {
		t.Run(rel, func(t *testing.T) {
			// ScanFiles intentionally ignores unreadable paths. A missing input
			// must fail this regression rather than silently produce a clean report.
			src, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
			if err != nil {
				t.Fatalf("read background helper: %v", err)
			}
			if len(src) == 0 {
				t.Fatal("background helper source is empty")
			}
			rep, err := ScanFiles(root, []string{rel})
			if err != nil {
				t.Fatalf("scan background helper: %v", err)
			}
			if len(rep.GoExecs) != 0 || !rep.OK() {
				t.Fatalf("background helper reaches child execution without console suppression: %+v", rep)
			}
		})
	}
}

// TestTrackedTreeHasNoPopups is the live trunk guard: the real repo's tracked
// and untracked worktree .ps1 task installers, window-suppressing .py modules,
// and hard-ratcheted Go helpers must be clean.
func TestTrackedTreeHasNoPopups(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping whole-tree scan in short mode")
	}
	rep, err := ScanTree(repoRoot(t))
	if err != nil {
		t.Fatalf("scan: %v", err)
	}
	for _, v := range rep.PSInstallers {
		t.Errorf("task-installer popup: %s", v)
	}
	for _, v := range rep.PSStartProcesses {
		t.Errorf("Start-Process popup: %s", v)
	}
	for _, v := range rep.PySpawns {
		t.Errorf("unsuppressed spawn: %s", v)
	}
	for _, v := range rep.PyCandidates {
		t.Errorf("python spawn watchlist: %s", v)
	}
	for _, v := range rep.GoExecs {
		t.Errorf("go exec popup: %s", v)
	}
	// Candidate rows are advisory here: untracked peer WIP is intentionally visible
	// to ScanTree but cannot red an unrelated package test. The staged hook upgrades
	// candidates in newly-added files at the actual admission boundary.
	if !rep.OK() {
		t.Errorf("fix: give every task installer an off-desktop principal (S4U/SYSTEM); " +
			"flag Python spawns with creationflags=no_window_creationflags(); configure Go helper execs")
	}
}

// TestWindowgateTestsHaveNoUnsuppressedStartProcess ensures all Start-Process invocations
// in internal/windowgate test suites include -NoNewWindow to prevent Windows Terminal
// ConPTY launch error 0x800700e8 (2147942632).
func TestWindowgateTestsHaveNoUnsuppressedStartProcess(t *testing.T) {
	gateDir := filepath.Join(repoRoot(t), "internal", "windowgate")
	entries, err := os.ReadDir(gateDir)
	if err != nil {
		t.Fatalf("ReadDir(%s): %v", gateDir, err)
	}

	reNoNewWindow := regexp.MustCompile(`(?i)-NoNewWindow\b`)
	for _, entry := range entries {
		name := entry.Name()
		if !strings.HasSuffix(name, "_test.go") || name == "windowgate_test.go" {
			continue
		}
		path := filepath.Join(gateDir, name)
		content, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("ReadFile(%s): %v", path, err)
		}
		src := string(content)
		rel := filepath.ToSlash(filepath.Join("internal", "windowgate", name))

		violations := PSStartProcessViolations(rel, src)
		for _, v := range violations {
			t.Errorf("unsuppressed Start-Process in %s: %s", name, v)
		}

		lines := strings.Split(src, "\n")
		for i, line := range lines {
			trimmed := strings.TrimSpace(line)
			if !reStartProcess.MatchString(trimmed) || strings.HasPrefix(trimmed, "//") {
				continue
			}
			call := line
			for j := i + 1; j < len(lines) && j <= i+12; j++ {
				next := strings.TrimSpace(lines[j])
				if next == "" {
					break
				}
				call += "\n" + next
			}
			if !reNoNewWindow.MatchString(call) {
				t.Errorf("%s:%d: Start-Process missing -NoNewWindow flag (required to prevent Windows Terminal ConPTY 0x800700e8)", rel, i+1)
			}
		}
	}
}

func TestScanContentAndScript(t *testing.T) {
	safePS := "$p = New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount\n" +
		"Register-ScheduledTask -TaskName T -Action $a -Principal $p\n"
	unsafePSInstaller := "Register-ScheduledTask -TaskName T -Action $a\n"
	unsafePSStartProc := "Start-Process -FilePath notepad.exe\n"

	safePy := "from tools.window_suppression import no_window_creationflags\n" +
		"subprocess.run(['git', 'status'], creationflags=no_window_creationflags())\n"
	unsafePy := "from tools.window_suppression import no_window_creationflags\n" +
		"subprocess.run(['git', 'status'])\n"

	// ScanContent 2-arg calls
	if v := ScanContent("task.ps1", safePS); len(v) != 0 {
		t.Fatalf("expected 0 violations for safe PS1, got %v", v)
	}
	if v := ScanContent("task.ps1", unsafePSInstaller); len(v) != 1 {
		t.Fatalf("expected 1 violation for unsafe PS1 installer, got %v", v)
	}
	if v := ScanContent("task.ps1", unsafePSStartProc); len(v) != 1 {
		t.Fatalf("expected 1 violation for unsafe PS1 start-process, got %v", v)
	}
	if v := ScanContent("run.py", safePy); len(v) != 0 {
		t.Fatalf("expected 0 violations for safe Py, got %v", v)
	}
	if v := ScanContent("run.py", unsafePy); len(v) != 1 {
		t.Fatalf("expected 1 violation for unsafe Py, got %v", v)
	}

	// ScanContent 1-arg calls
	if v := ScanContent(safePS); len(v) != 0 {
		t.Fatalf("expected 0 violations for safe PS1 content, got %v", v)
	}
	if v := ScanContent(unsafePSInstaller); len(v) < 1 {
		t.Fatalf("expected violation for unsafe PS1 installer content, got %v", v)
	}

	// ScanScript calls
	if v := ScanScript("task.ps1", safePS); len(v) != 0 {
		t.Fatalf("expected 0 violations for safe PS script, got %v", v)
	}
	if v := ScanScript("task.ps1", unsafePSStartProc); len(v) != 1 {
		t.Fatalf("expected 1 violation for unsafe PS script, got %v", v)
	}
	if v := ScanScript("run.py", unsafePy); len(v) != 1 {
		t.Fatalf("expected 1 violation for unsafe Py script, got %v", v)
	}
	if v := ScanScript(safePS); len(v) != 0 {
		t.Fatalf("expected 0 violations for 1-arg ScanScript, got %v", v)
	}
}

func TestScanGoFileForExec(t *testing.T) {
	safeGo := `package fak
import "os/exec"
import "github.com/anthony-chaudhary/fak/internal/windowgate"
func run() {
	cmd := exec.Command("git", "status")
	windowgate.ConfigureBackgroundCommand(cmd)
	_ = cmd.Run()
}`

	unsafeGo := `package fak
import "os/exec"
func run() {
	cmd := exec.Command("git", "status")
	_ = cmd.Run()
}`

	// 2-arg calls
	if v := ScanGoFileForExec("cmd/fak/dispatch_worker.go", safeGo); len(v) != 0 {
		t.Fatalf("expected 0 violations for safe Go helper, got %v", v)
	}
	if v := ScanGoFileForExec("cmd/fak/dispatch_worker.go", unsafeGo); len(v) != 1 {
		t.Fatalf("expected 1 violation for unsafe Go helper, got %v", v)
	}

	// 1-arg call (defaults to hard background helper path)
	if v := ScanGoFileForExec(safeGo); len(v) != 0 {
		t.Fatalf("expected 0 violations for 1-arg safe Go, got %v", v)
	}
	if v := ScanGoFileForExec(unsafeGo); len(v) != 1 {
		t.Fatalf("expected 1 violation for 1-arg unsafe Go, got %v", v)
	}
}

func runGit(t *testing.T, root string, args ...string) {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = root
	ConfigureBackgroundCommand(cmd)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("git %v: %v\n%s", args, err, out)
	}
}

func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("no go.mod found above %s", dir)
		}
		dir = parent
	}
}
