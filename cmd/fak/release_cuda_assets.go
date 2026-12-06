package main

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

type cudaReleaseTarget struct {
	Target      string
	GOOS        string
	GOARCH      string
	CUDAArch    string
	AssetSuffix string
}

var cudaReleaseTargets = []cudaReleaseTarget{
	{
		Target:      "linux-amd64-cuda-sm120",
		GOOS:        "linux",
		GOARCH:      "amd64",
		CUDAArch:    "sm_120f",
		AssetSuffix: "linux_amd64_cuda_sm120",
	},
	{
		Target:      "linux-amd64-cuda-sm89",
		GOOS:        "linux",
		GOARCH:      "amd64",
		CUDAArch:    "sm_89",
		AssetSuffix: "linux_amd64_cuda_sm89",
	},
}

func lookupCUDAReleaseTarget(target string) (cudaReleaseTarget, bool) {
	norm := strings.TrimSpace(target)
	for _, spec := range cudaReleaseTargets {
		if spec.Target == norm {
			return spec, true
		}
	}
	return cudaReleaseTarget{}, false
}

func cudaReleaseArchiveName(version, target string) (string, error) {
	v := strings.TrimSpace(strings.TrimPrefix(version, "v"))
	if v == "" || strings.ContainsAny(v, " \t\r\n/\\") {
		return "", fmt.Errorf("invalid release version %q", version)
	}
	spec, ok := lookupCUDAReleaseTarget(target)
	if !ok {
		return "", fmt.Errorf("unsupported CUDA release target %q", target)
	}
	return fmt.Sprintf("fak_%s_%s.tar.gz", v, spec.AssetSuffix), nil
}

func cudaReleaseChecksumName(archive string) (string, error) {
	name := strings.TrimSpace(archive)
	if name == "" || strings.ContainsAny(name, " \t\r\n/\\") || !strings.HasSuffix(name, ".tar.gz") {
		return "", fmt.Errorf("invalid release archive name %q", archive)
	}
	return name + ".sha256", nil
}

func parseReleaseChecksumSidecar(line, expectedArchive string) (string, error) {
	trimmed := strings.TrimRight(line, "\r\n")
	if len(trimmed) < 67 || trimmed[64] != ' ' || (trimmed[65] != ' ' && trimmed[65] != '*') {
		return "", fmt.Errorf("malformed checksum sidecar line %q", line)
	}
	digest := trimmed[:64]
	for i := 0; i < len(digest); i++ {
		c := digest[i]
		isHex := (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')
		if !isHex {
			return "", fmt.Errorf("invalid sha256 digest %q", digest)
		}
	}
	file := trimmed[66:]
	if strings.Contains(file, "/") || strings.Contains(file, "\\") {
		return "", fmt.Errorf("checksum sidecar must use bare filename, got %q", file)
	}
	if file != expectedArchive {
		return "", fmt.Errorf("checksum sidecar targets %q, want %q", file, expectedArchive)
	}
	return strings.ToLower(digest), nil
}

func validateCUDAReleaseVersionJSON(raw []byte, expectedVersion string) error {
	var id binaryIdentity
	if err := json.Unmarshal(raw, &id); err != nil {
		return fmt.Errorf("decode version json: %w", err)
	}
	want := strings.TrimSpace(strings.TrimPrefix(expectedVersion, "v"))
	if id.AppVersion != want {
		return fmt.Errorf("version mismatch: got %q, want %q", id.AppVersion, want)
	}
	if id.OS != "linux" || id.Arch != "amd64" {
		return fmt.Errorf("platform mismatch: got %s/%s, want linux/amd64", id.OS, id.Arch)
	}
	return nil
}

func validateCUDARuntimeCapabilitiesJSON(raw []byte) error {
	var payload struct {
		BinaryRunnable bool     `json:"binary_runnable"`
		BuildTags      []string `json:"build_tags"`
	}
	if err := json.Unmarshal(raw, &payload); err != nil {
		return fmt.Errorf("decode runtime-capabilities json: %w", err)
	}
	if !payload.BinaryRunnable {
		return fmt.Errorf("runtime-capabilities reported binary_runnable=false")
	}
	if !slices.Contains(payload.BuildTags, "cuda") {
		return fmt.Errorf("runtime-capabilities build_tags %v missing cuda", payload.BuildTags)
	}
	return nil
}

func validateCUDAPreflightSmoke(allowOut, denyOut string) error {
	if !strings.Contains(allowOut, "verdict=ALLOW") {
		return fmt.Errorf("preflight allow smoke failed: %q", strings.TrimSpace(allowOut))
	}
	if !strings.Contains(denyOut, "verdict=DENY") || !strings.Contains(denyOut, "reason=POLICY_BLOCK") {
		return fmt.Errorf("preflight deny smoke failed: %q", strings.TrimSpace(denyOut))
	}
	return nil
}
