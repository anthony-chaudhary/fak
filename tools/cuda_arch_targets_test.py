import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _minor(version: str) -> tuple[int, int]:
    major, minor, *_ = version.split(".")
    return int(major), int(minor)


def test_blackwell_arches_are_first_class_single_arch_targets():
    arches = (ROOT / "internal/compute/cuda_arch.txt").read_text().split()
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "\nCUDA_BUILD ?= $(GO) run ./cmd/fak-dev build-cuda\n" in makefile
    # Native dispatch must bind each explicit architecture to its own target;
    # matching an option elsewhere in the Makefile would hide a wrong-arch build.
    # sm_120 dispatches its family-suffixed image: plain sm_120 compiles the FP4 kernels
    # empty. sm_100/sm_103 stay plain (sm_100f needs the CUDA 13.0 floor; the 12.9 images lack it).
    dispatch = {"sm_100": "sm_100", "sm_103": "sm_103", "sm_120": "sm_120f"}
    for arch, built in dispatch.items():
        assert arch in arches, f"{arch} missing from declared CUDA architectures"
        target = f"cuda-build-{arch.replace('_', '')}"
        recipe = f"\n{target}:\n\t$(CUDA_BUILD) build --arch={built} $(CUDA_BUILD_FLAGS)\n"
        assert recipe in makefile, f"{target} must dispatch --arch={built} through CUDA_BUILD"


def test_build_entry_points_validate_the_declared_arch_set():
    build = (ROOT / "internal/computebuild/cuda.go").read_text(encoding="utf-8")
    driver = (ROOT / "internal/devcmd/build_cuda_legacy.go").read_text(encoding="utf-8")
    windows = (ROOT / "tools/build_cuda_windows.ps1").read_text(encoding="utf-8-sig")
    docker = (ROOT / "Dockerfile.cuda").read_text(encoding="utf-8")
    assert '"internal", "compute", "cuda_arch.txt"' in build
    assert "unsupported CUDA arch" in driver
    assert "internal\\compute\\cuda_arch.txt" in windows
    assert "internal/compute/cuda_arch.txt" in docker


def test_declared_arches_use_blackwell_capable_cuda_toolchains():
    arches = (ROOT / "internal/compute/cuda_arch.txt").read_text().split()
    docker = (ROOT / "Dockerfile.cuda").read_text(encoding="utf-8")
    setup = (ROOT / "internal/compute/setup_cuda_wsl.sh").read_text(encoding="utf-8")

    docker_versions = re.findall(r"^FROM nvidia/cuda:([0-9.]+)-(?:devel|runtime)-", docker, re.MULTILINE)
    setup_versions = re.findall(
        r"(?:cuda-nvcc|cuda-cudart-dev|cuda-nvrtc-dev|libcublas-dev|cuda-cccl)=([0-9.]+)",
        setup,
    )
    assert docker_versions == ["12.9.1", "12.9.1"]
    assert setup_versions == ["12.9"] * 5

    minimum_by_arch = {"sm_100": (12, 8), "sm_103": (12, 9), "sm_120": (12, 8)}
    for arch in arches:
        minimum = minimum_by_arch.get(arch, (0, 0))
        assert all(_minor(version) >= minimum for version in docker_versions)
        assert all(_minor(version) >= minimum for version in setup_versions)


def test_default_build_is_fatbin_with_highest_arch_ptx_floor():
    arches = (ROOT / "internal/compute/cuda_arch.txt").read_text().split()
    build = (ROOT / "internal/computebuild/cuda.go").read_text(encoding="utf-8")
    driver = (ROOT / "internal/devcmd/build_cuda_legacy.go").read_text(encoding="utf-8")
    windows = (ROOT / "tools/build_cuda_windows.ps1").read_text(encoding="utf-8-sig")
    docker = (ROOT / "Dockerfile.cuda").read_text(encoding="utf-8")
    for arch in arches:
        cc = arch.removeprefix("sm_")
        # Each entry point derives one SASS gencode from every declared arch.
        assert "arch=compute_%s,code=%s" in build
        assert "code=${item}" in windows
        assert "code=${arch}" in docker
        assert cc
    highest = arches[-1].removeprefix("sm_")
    assert "arch=compute_%s,code=compute_%s" in build
    assert 'code=compute_${cc}' in windows
    assert 'code=compute_${cc}' in docker
    assert highest == "120"
    assert 'os.Getenv("FAK_CUDA_ARCH")' in driver


# The dry-run gate runs this file as a bare script (`python3 tools/…`), not under
# pytest; without a self-runner that invocation is a vacuous green (zero tests run),
# so a perversion of any contract above would gate nothing (#12488).
def _run_all() -> int:
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
