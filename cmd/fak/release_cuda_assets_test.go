package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReleaseCUDAAssetNaming(t *testing.T) {
	cases := []struct {
		version string
		target  string
		want    string
	}{
		{version: "0.63.0", target: "linux-amd64-cuda-sm120", want: "fak_0.63.0_linux_amd64_cuda_sm120.tar.gz"},
		{version: "v0.63.0", target: "linux-amd64-cuda-sm89", want: "fak_0.63.0_linux_amd64_cuda_sm89.tar.gz"},
		{version: "ci", target: "linux-amd64-cuda-sm120", want: "fak_ci_linux_amd64_cuda_sm120.tar.gz"},
	}
	for _, tc := range cases {
		got, err := cudaReleaseArchiveName(tc.version, tc.target)
		if err != nil {
			t.Fatalf("cudaReleaseArchiveName(%q, %q) unexpected error: %v", tc.version, tc.target, err)
		}
		if got != tc.want {
			t.Fatalf("cudaReleaseArchiveName(%q, %q) = %q, want %q", tc.version, tc.target, got, tc.want)
		}
		sum, err := cudaReleaseChecksumName(got)
		if err != nil {
			t.Fatalf("cudaReleaseChecksumName(%q) unexpected error: %v", got, err)
		}
		if sum != tc.want+".sha256" {
			t.Fatalf("cudaReleaseChecksumName(%q) = %q, want %q", got, sum, tc.want+".sha256")
		}
	}

	if _, err := cudaReleaseArchiveName("", "linux-amd64-cuda-sm120"); err == nil {
		t.Fatal("expected error for empty version")
	}
	if _, err := cudaReleaseArchiveName("0.63.0", "linux-amd64-cuda-sm70"); err == nil {
		t.Fatal("expected error for unsupported target")
	}
	if _, err := cudaReleaseChecksumName("dist/fak_0.63.0_linux_amd64_cuda_sm120.tar.gz"); err == nil {
		t.Fatal("expected error for path-prefixed archive name")
	}
}

func TestReleaseCUDAChecksumSidecarValidation(t *testing.T) {
	archive := "fak_0.63.0_linux_amd64_cuda_sm120.tar.gz"
	digest := strings.Repeat("a", 64)

	got, err := parseReleaseChecksumSidecar(digest+"  "+archive+"\n", archive)
	if err != nil {
		t.Fatalf("valid sidecar failed: %v", err)
	}
	if got != digest {
		t.Fatalf("digest = %q, want %q", got, digest)
	}

	if _, err := parseReleaseChecksumSidecar(digest+"  dist/"+archive, archive); err == nil {
		t.Fatal("expected error for dist/-prefixed checksum sidecar")
	}
	if _, err := parseReleaseChecksumSidecar("xyz  "+archive, archive); err == nil {
		t.Fatal("expected error for malformed digest")
	}
	if _, err := parseReleaseChecksumSidecar(digest+"  other.tar.gz", archive); err == nil {
		t.Fatal("expected error for mismatched archive filename")
	}
}

func TestReleaseCUDAExtractedVerificationValidators(t *testing.T) {
	versionJSON := []byte(`{"app_version":"0.63.0","os":"linux","arch":"amd64"}`)
	if err := validateCUDAReleaseVersionJSON(versionJSON, "v0.63.0"); err != nil {
		t.Fatalf("validateCUDAReleaseVersionJSON failed: %v", err)
	}
	if err := validateCUDAReleaseVersionJSON([]byte(`{"app_version":"0.62.0","os":"linux","arch":"amd64"}`), "0.63.0"); err == nil {
		t.Fatal("expected version mismatch error")
	}

	capsJSON := []byte(`{"binary_runnable":true,"build_tags":["cuda"]}`)
	if err := validateCUDARuntimeCapabilitiesJSON(capsJSON); err != nil {
		t.Fatalf("validateCUDARuntimeCapabilitiesJSON failed: %v", err)
	}
	if err := validateCUDARuntimeCapabilitiesJSON([]byte(`{"binary_runnable":true,"build_tags":[]}`)); err == nil {
		t.Fatal("expected missing cuda build_tag error")
	}

	if err := validateCUDAPreflightSmoke("verdict=ALLOW reason=POLICY_ALLOW by=default", "verdict=DENY reason=POLICY_BLOCK by=deny_rule"); err != nil {
		t.Fatalf("validateCUDAPreflightSmoke failed: %v", err)
	}
	if err := validateCUDAPreflightSmoke("verdict=DENY reason=POLICY_BLOCK by=deny_rule", "verdict=DENY reason=POLICY_BLOCK by=deny_rule"); err == nil {
		t.Fatal("expected preflight allow failure")
	}
}

func TestReleaseCUDAWorkflowContract(t *testing.T) {
	wfPath := filepath.Join("..", "..", ".github", "workflows", "release-cuda.yml")
	raw, err := os.ReadFile(wfPath)
	if err != nil {
		t.Fatalf("read %s: %v", wfPath, err)
	}
	text := string(raw)
	required := []string{
		"name: release-cuda",
		"linux-amd64-cuda-sm120",
		"linux-amd64-cuda-sm89",
		"linux_amd64_cuda_sm120",
		"linux_amd64_cuda_sm89",
		"libfakcuda.a",
		"scripts/build.sh",
		"sha256sum",
		"fak version --json",
		"fak runtime-capabilities",
		"fak preflight",
		"./.release-tooling/.github/actions/release-upload",
	}
	for _, token := range required {
		if !strings.Contains(text, token) {
			t.Fatalf("release-cuda.yml missing %q", token)
		}
	}
}
