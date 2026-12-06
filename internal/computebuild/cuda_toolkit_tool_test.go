package computebuild

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestCUDAToolkitToolResolutionAndRunner(t *testing.T) {
	dir := t.TempDir()
	binDir := filepath.Join(dir, "bin")
	if err := os.MkdirAll(binDir, 0755); err != nil {
		t.Fatal(err)
	}
	src := filepath.Join(dir, "fake_tool.go")
	writeFixtureFile(t, src, `package main
import (
	"fmt"
	"os"
	"strings"
)
func main() {
	fmt.Printf("args=%s env=%s\n", strings.Join(os.Args[1:], ","), os.Getenv("FAK_TEST_VSDEV"))
}
`)
	exeSuffix := ""
	if runtime.GOOS == "windows" {
		exeSuffix = ".exe"
	}
	built := filepath.Join(binDir, "nvdisasm"+exeSuffix)
	if out, err := exec.Command("go", "build", "-o", built, src).CombinedOutput(); err != nil {
		t.Fatalf("build fixture: %v\n%s", err, out)
	}
	binBytes, err := os.ReadFile(built)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"nvcc", "cuobjdump", "ptxas"} {
		if err := os.WriteFile(filepath.Join(binDir, name+exeSuffix), binBytes, 0755); err != nil {
			t.Fatal(err)
		}
	}

	tc := &Toolchain{
		NVCC:     filepath.Join(binDir, "nvcc"+exeSuffix),
		VsDevEnv: map[string]string{"FAK_TEST_VSDEV": "merged-ok"},
	}

	for _, name := range []string{"cuobjdump", "nvdisasm", "ptxas"} {
		t.Run("resolve-"+name, func(t *testing.T) {
			got, err := CUDAToolkitTool(tc, name)
			if err != nil {
				t.Fatalf("CUDAToolkitTool(%q): %v", name, err)
			}
			want := filepath.Join(binDir, name+exeSuffix)
			if got != want {
				t.Fatalf("got %q, want %q", got, want)
			}
		})
	}

	t.Run("resolve-via-cuda-home", func(t *testing.T) {
		homeTC := &Toolchain{CUDAHome: dir}
		got, err := CUDAToolkitTool(homeTC, "ptxas")
		if err != nil {
			t.Fatalf("CUDAToolkitTool via CUDAHome: %v", err)
		}
		want := filepath.Join(binDir, "ptxas"+exeSuffix)
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})

	t.Run("unsupported-tool", func(t *testing.T) {
		if _, err := CUDAToolkitTool(tc, "ncu"); !errors.Is(err, ErrCUDAToolkitToolMissing) {
			t.Fatalf("err = %v, want ErrCUDAToolkitToolMissing", err)
		}
	})

	t.Run("missing-toolchain", func(t *testing.T) {
		if _, err := CUDAToolkitTool(&Toolchain{}, "nvdisasm"); !errors.Is(err, ErrCUDAToolkitToolMissing) {
			t.Fatalf("err = %v, want ErrCUDAToolkitToolMissing", err)
		}
	})

	t.Run("run-nvdisasm-merges-vsdevenv", func(t *testing.T) {
		out, err := RunNVDISASM(context.Background(), tc, "-g", "-c", "kernel.cubin")
		if err != nil {
			t.Fatalf("RunNVDISASM: %v", err)
		}
		got := strings.TrimSpace(string(out))
		want := "args=-g,-c,kernel.cubin env=merged-ok"
		if got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	})
}
