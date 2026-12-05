//go:build linux

package oci

const apparmorUsernsSysctlPath = "/proc/sys/kernel/apparmor_restrict_unprivileged_userns"

func checkUsernsRestriction() error {
	return checkUsernsRestrictionFromPath(apparmorUsernsSysctlPath)
}
