//go:build linux

package sandbox

import (
	"os"
	"os/exec"
	"strings"
	"syscall"
)

const (
	sysLandlockCreateRuleset     = 444
	landlockCreateRulesetVersion = 1 << 0
)

func probeUserNS() UserNSProbe {
	if raw, err := os.ReadFile("/proc/sys/kernel/apparmor_restrict_unprivileged_userns"); err == nil {
		if strings.TrimSpace(string(raw)) == "1" {
			return UserNSProbe{Available: false, Reason: "userns-restricted"}
		}
	}
	if raw, err := os.ReadFile("/proc/sys/kernel/unprivileged_userns_clone"); err == nil {
		if strings.TrimSpace(string(raw)) == "0" {
			return UserNSProbe{Available: false, Reason: "unprivileged_userns_clone=0"}
		}
	}
	if raw, err := os.ReadFile("/proc/sys/user/max_user_namespaces"); err == nil {
		if strings.TrimSpace(string(raw)) == "0" {
			return UserNSProbe{Available: false, Reason: "max_user_namespaces=0"}
		}
	}
	if _, err := os.Stat("/proc/self/ns/user"); err != nil {
		return UserNSProbe{Available: false, Reason: err.Error()}
	}
	return UserNSProbe{Available: true}
}

func probeLandlock() LandlockProbe {
	r1, _, errno := syscall.Syscall(sysLandlockCreateRuleset, 0, 0, landlockCreateRulesetVersion)
	if errno == 0 && int(r1) > 0 {
		return LandlockProbe{
			Available:  true,
			ABIVersion: int(r1),
		}
	}
	switch errno {
	case syscall.ENOSYS:
		return LandlockProbe{Available: false, Reason: "kernel-nosys"}
	case syscall.EOPNOTSUPP:
		return LandlockProbe{Available: false, Reason: "landlock-disabled"}
	default:
		if errno != 0 {
			return LandlockProbe{Available: false, Reason: errno.Error()}
		}
		return LandlockProbe{Available: false, Reason: "landlock-unavailable"}
	}
}

func probeKVM() KVMProbe {
	const dev = "/dev/kvm"
	f, err := os.OpenFile(dev, os.O_RDWR, 0)
	if err == nil {
		_ = f.Close()
		return KVMProbe{Available: true, Device: dev}
	}
	if os.IsNotExist(err) {
		return KVMProbe{Available: false, Device: dev, Reason: "no-dev-kvm"}
	}
	if os.IsPermission(err) {
		return KVMProbe{Available: false, Device: dev, Reason: "permission-denied"}
	}
	return KVMProbe{Available: false, Device: dev, Reason: err.Error()}
}

func probeBwrap() BwrapProbe {
	path, err := exec.LookPath("bwrap")
	if err != nil {
		return BwrapProbe{Available: false, Reason: "not-on-PATH"}
	}
	return BwrapProbe{Available: true, Path: path}
}
