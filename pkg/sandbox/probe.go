package sandbox

import (
	"context"
	"os/exec"
	"runtime"
	"strings"
	"time"

	isandbox "github.com/anthony-chaudhary/fak/internal/sandbox"
)

type RunscProbe struct {
	Available bool   `json:"available"`
	Path      string `json:"path,omitempty"`
	Version   string `json:"version,omitempty"`
	Reason    string `json:"reason,omitempty"`
}

type UserNSProbe struct {
	Available bool   `json:"available"`
	Reason    string `json:"reason,omitempty"`
}

type LandlockProbe struct {
	Available  bool   `json:"available"`
	ABIVersion int    `json:"abi_version,omitempty"`
	Reason     string `json:"reason,omitempty"`
}

type KVMProbe struct {
	Available bool   `json:"available"`
	Device    string `json:"device,omitempty"`
	Reason    string `json:"reason,omitempty"`
}

type BwrapProbe struct {
	Available bool   `json:"available"`
	Path      string `json:"path,omitempty"`
	Reason    string `json:"reason,omitempty"`
}

type L1Probe struct {
	Available bool   `json:"available"`
	Backend   string `json:"backend,omitempty"`
	Reason    string `json:"reason,omitempty"`
}

type WazeroProbe struct {
	Available bool   `json:"available"`
	Reason    string `json:"reason,omitempty"`
}

type ProbeReport struct {
	GOOS            string           `json:"goos"`
	GOARCH          string           `json:"goarch"`
	Runsc           RunscProbe       `json:"runsc"`
	UserNS          UserNSProbe      `json:"userns"`
	Landlock        LandlockProbe    `json:"landlock"`
	KVM             KVMProbe         `json:"kvm"`
	Bwrap           BwrapProbe       `json:"bwrap"`
	L1              L1Probe          `json:"l1"`
	Wazero          WazeroProbe      `json:"wazero"`
	Providers       []ProviderStatus `json:"providers"`
	RecommendedTier Tier             `json:"recommended_tier,omitempty"`
}

func Probe() ProbeReport {
	RegisterBuiltins()

	reg := isandbox.DefaultRegistry()
	rawProviders := reg.ListProviders()
	providers := make([]ProviderStatus, 0, len(rawProviders))
	for _, p := range rawProviders {
		providers = append(providers, ProviderStatus{
			Name:      p.Name(),
			Tier:      p.Tier(),
			Available: p.Available(),
		})
	}

	report := ProbeReport{
		GOOS:      runtime.GOOS,
		GOARCH:    runtime.GOARCH,
		Runsc:     probeRunsc(),
		UserNS:    probeUserNS(),
		Landlock:  probeLandlock(),
		KVM:       probeKVM(),
		Bwrap:     probeBwrap(),
		L1:        probeL1(reg),
		Wazero:    probeWazero(reg),
		Providers: providers,
	}

	if tier, ok, err := ResolveTierStrict("auto"); err == nil && ok {
		report.RecommendedTier = tier
	}

	return report
}

func probeRunsc() RunscProbe {
	path, err := exec.LookPath("runsc")
	if err != nil {
		return RunscProbe{
			Available: false,
			Reason:    "not-on-PATH",
		}
	}
	version := readCommandLineVersion(path, "--version")
	return RunscProbe{
		Available: true,
		Path:      path,
		Version:   version,
	}
}

func readCommandLineVersion(bin string, arg string) string {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, arg).Output()
	if err != nil {
		return ""
	}
	line := strings.TrimSpace(string(out))
	if idx := strings.IndexByte(line, '\n'); idx >= 0 {
		line = strings.TrimSpace(line[:idx])
	}
	return line
}

func probeL1(reg *isandbox.Registry) L1Probe {
	p, ok := reg.GetProvider("l1_native_os")
	if !ok {
		return L1Probe{Available: false, Reason: "provider-not-registered"}
	}
	if !p.Available() {
		return L1Probe{Available: false, Reason: "provider-unavailable"}
	}
	return L1Probe{
		Available: true,
		Backend:   l1BackendName(),
	}
}

func l1BackendName() string {
	switch runtime.GOOS {
	case "linux":
		return "linux-landlock"
	case "darwin":
		return "darwin-seatbelt"
	case "windows":
		return "windows-jobobject"
	default:
		return runtime.GOOS
	}
}

func probeWazero(reg *isandbox.Registry) WazeroProbe {
	p, ok := reg.GetProvider("wazero_wasi")
	if !ok {
		return WazeroProbe{Available: false, Reason: "provider-not-registered"}
	}
	if !p.Available() {
		return WazeroProbe{Available: false, Reason: "provider-unavailable"}
	}
	return WazeroProbe{Available: true}
}
