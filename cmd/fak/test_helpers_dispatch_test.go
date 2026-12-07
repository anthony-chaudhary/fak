package main

import "os"

// dispatchWindowlessHelperEnv gates the windowless spawn helper. It lives in this untagged
// file because dispatchTestSubprocessHelpers references it on every GOOS.
const dispatchWindowlessHelperEnv = "FAK_DISPATCH_WINDOWLESS_HELPER"

func dispatchTestSubprocessHelpers() {
	switch {
	case os.Getenv("GO_WANT_ACCOUNTS_REG_HELPER") == "1":
		runAccountsRegistrationHelper()
	case os.Getenv("FAK_AGENT_BASH_TIMEOUT_CLI_HELPER") == "1":
		runAgentBashTimeoutCLIHelper()
	case os.Getenv("FAK_AGENTS_SUBPROCESS") == "1":
		runAgentsSubprocessHelper()
	case os.Getenv("GO_WANT_SSH_HELPER_PROCESS") == "1":
		runClaudeMacFakSSHHelperProcess()
	case os.Getenv("FAK_CRON_FAILURE_TAIL_HELPER") == "1":
		runCronOpenCodeFailureTailHelper()
	case os.Getenv("FAK_CRON_IND_HELPER") == "1":
		runCronOpenCodeIndCrashHelper()
	case os.Getenv("FAK_CRON_RECOVERED_HELPER") == "1":
		runCronOpenCodeRecoveredExitHelper()
	case os.Getenv("FAK_CRON_SESSION_HELPER") == "1":
		runCronOpenCodeSessionHelper()
	case os.Getenv("FAK_CRON_CRASH_HELPER") == "1":
		runCronOpenCodeCrashHelper()
	case os.Getenv("FAK_DISPATCH_SPAWN_HELPER") == "1":
		runDispatchSpawnHelper()
	case os.Getenv(dispatchWindowlessHelperEnv) == "1":
		runDispatchWindowlessSpawnHelper()
	case os.Getenv(gardenWatchdogHelperEnv) != "":
		runGardenWatchdogHangingChildHelper()
	case os.Getenv("FAK_GITD_HELPER") == "1":
		runGitdHelperClientProcess()
	case os.Getenv("GO_WANT_GUARD_REG_HELPER") == "1":
		runGuardRegistrationHelper()
	case os.Getenv("GO_WANT_GUARD_DISABLE_CHILD") == "1":
		runGuardDisableChildProcess()
	case os.Getenv(fakeDosHookEnv) == "1":
		runAgentHookFakeDosHelperProcess()
	case os.Getenv("FAK_IDEMPOTENCY_HELPER") == "1":
		runIdempotencyCommandHelper()
	case os.Getenv("GO_WANT_MACBENCH_SSH_HELPER") == "1":
		runMacBenchSSHHelperProcess()
	case os.Getenv(ledgerPathHelperEnv) != "":
		runNightrunLedgerPathHelper()
	case os.Getenv("FAK_WORKFLOW_HOOK_HELPER") == "1":
		runPrepushWorkflowHookHelper()
	case os.Getenv("GO_WANT_WATCHDOG_CODEX_HELPER") == "1":
		runWatchdogCodexHelper()
	case os.Getenv("FAK_SERVE_NATIVE_GRANT_CLI_HELPER") == "1":
		runServeNativeBashCommandGrantCLIHelper()
	case os.Getenv("FAK_SERVE_FIT_AUTO_CLI_HELPER") == "1":
		runServeFitAutoCLIHelper()
	case os.Getenv("FAK_REAP_COMMAND_HELPER") == "1":
		runWorktreeWorkerReapCommandHelper()
	default:
		return
	}
	os.Exit(0)
}
