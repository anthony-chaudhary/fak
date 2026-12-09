package compute

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

const vulkanKernelSpecDriver = `#include "vulkan_kernel_spec.h"
#include <cstdio>

namespace ks = fak::vulkan::kernelspec;

static int failures = 0;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); ++failures; } } while (0)

int main() {
    const ks::Module all[] = {
        ks::Module::Generic, ks::Module::BoundedOnly, ks::Module::Q3TokenPanel, ks::Module::Q2TokenPanel,
        ks::Module::RoutedSwiGLUPanelRow, ks::Module::RoutedDownPanelRow, ks::Module::IndexScaleBF16,
        ks::Module::RoutedSwiGLUPanelChunk, ks::Module::RoutedDownPanelChunk, ks::Module::Q2KTokenPair,
        ks::Module::F32Finite, ks::Module::BF16Boundary, ks::Module::BF16Checked, ks::Module::LogitScale,
        ks::Module::ScaleExact, ks::Module::SwiGLU, ks::Module::TailRoPEQK, ks::Module::TailRoPEExact,
        ks::Module::SharedAttention, ks::Module::IndexerScore};
    const int rows = sizeof(all) / sizeof(all[0]);

    const ks::Spec first = ks::specFor(ks::Module::F32Finite);
    const ks::Spec second = ks::specFor(ks::Module::F32Finite);
    const ks::Admission a = ks::admit(first, 2, 8, false, 1);
    const ks::Admission b = ks::admit(second, 2, 8, false, 1);
    CHECK(a.admitted && b.admitted && a.publishGrid == b.publishGrid);
    CHECK(!ks::admit(first, 3, 8, false, 1).admitted);
    CHECK(!ks::admit(first, 2, 4, false, 1).admitted);
    CHECK(!ks::admit(first, 2, 8, false, 0).admitted);
    CHECK(!ks::admit(first, 2, 8, false, -1).admitted);
    CHECK(!ks::admit(ks::specFor(ks::Module::ScaleExact), 2, 8, false, 1).admitted);
    CHECK(ks::admit(ks::specFor(ks::Module::ScaleExact), 2, 8, true, 1).admitted);
    CHECK(!ks::admit(ks::specFor(ks::Module::TailRoPEExact), 5, 12, false, 1).admitted);
    CHECK(!ks::admit(ks::specFor(ks::Module::SwiGLU), 0, 0, true, 0).admitted);
    CHECK(ks::admit(ks::specFor(ks::Module::SwiGLU), 0, 0, false, 1).admitted);
    CHECK(ks::admit(ks::specFor(ks::Module::Generic), 9, 99, false, 0).admitted);
    CHECK(ks::admit(ks::specFor(ks::Module::BoundedOnly), 9, 99, false, 0).admitted);

    const ks::Module grids[] = {ks::Module::Q3TokenPanel, ks::Module::Q2TokenPanel};
    for (ks::Module m : grids) {
        const ks::Spec s = ks::specFor(m);
        CHECK(!ks::admit(s, 0, 0, false, -1).admitted);
        CHECK(ks::admit(s, 0, 0, false, 0).admitted);
        CHECK(!ks::publishesGrid(ks::admit(s, 0, 0, false, 0), true));
        CHECK(ks::publishesGrid(ks::admit(s, 0, 0, false, 1), true));
        CHECK(!ks::publishesGrid(ks::admit(s, 0, 0, false, 1), false));
    }

    for (ks::Module m : all) {
        const ks::Spec s = ks::specFor(m);
        if (s.hasShape) {
            CHECK(ks::admit(s, s.nbuf, s.pcsize, true, 1).admitted);
            CHECK(!ks::admit(s, s.nbuf + 1, s.pcsize, true, 1).admitted);
            CHECK(!ks::admit(s, s.nbuf, s.pcsize + 1, true, 1).admitted);
        }
        if (s.needsABI) CHECK(!ks::admit(s, s.nbuf, s.pcsize, true, 0).admitted);
        if (s.needsFloatControls) CHECK(!ks::admit(s, s.nbuf, s.pcsize, false, 1).admitted);
        if (!s.gridABI) CHECK(!ks::publishesGrid(ks::admit(s, s.nbuf, s.pcsize, true, 1), true));
    }

    CHECK(ks::specFor(ks::Module::Generic).refusal == nullptr);
    CHECK(ks::specFor(ks::Module::SwiGLU).refusal != nullptr);
    CHECK(ks::specFor(ks::Module::IndexerScore).refusal != nullptr);

    if (failures == 0) {
        std::printf("PASS vulkan kernel spec admission rows=%d\n", rows);
        return 0;
    }
    std::printf("FAIL vulkan kernel spec admission failures=%d\n", failures);
    return 1;
}
`

func TestVulkanKernelSpecAdmission(t *testing.T) {
	compiler, err := exec.LookPath("g++")
	if err != nil {
		t.Fatalf("g++ is required to compile the kernel spec fixture: %v", err)
	}
	pkgDir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	shim, err := os.ReadFile(filepath.Join(pkgDir, "vulkan_shim.cpp"))
	if err != nil {
		t.Fatal(err)
	}
	const include = `#include "vulkan_kernel_spec.h"`
	if strings.Count(string(shim), include) != 1 {
		t.Fatal("vulkan_shim.cpp must include vulkan_kernel_spec.h exactly once")
	}
	dir := t.TempDir()
	driver := filepath.Join(dir, "kernel_spec_driver.cpp")
	if err := os.WriteFile(driver, []byte(vulkanKernelSpecDriver), 0o600); err != nil {
		t.Fatal(err)
	}
	binary := filepath.Join(dir, "kernel_spec_driver")
	if runtime.GOOS == "windows" {
		binary += ".exe"
	}
	build := exec.Command(compiler, "-std=c++17", "-I"+pkgDir, driver, "-o", binary)
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("compile kernel spec fixture: %v\n%s", err, out)
	}
	out, err := exec.Command(binary).CombinedOutput()
	if err != nil {
		t.Fatalf("kernel spec fixture failed: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "PASS vulkan kernel spec admission") {
		t.Fatalf("kernel spec fixture did not pass:\n%s", out)
	}
	t.Logf("%s", out)
}
