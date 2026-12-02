package cudaarch

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// plainBlackwellArch matches a Blackwell SM12x arch token with NO family suffix
// (sm_120, sm_121 ...). A plain -arch=sm_120 compiles the sm_120a/sm_120f-only FP4
// and NVFP4 tensor-core kernels as empty bodies, so such a token in a build recipe
// ships an image without native FP4 code.
var plainBlackwellArch = regexp.MustCompile(`sm_12[0-9](\s|$|"|'|\))`)

// fak-test:runtime fast est=5ms lane=default
func TestBlackwellRecipesKeepFamilySuffix(t *testing.T) {
	root := filepath.Join("..", "..")

	makefile := readRepoFile(t, root, "Makefile")
	recipe := regexp.MustCompile(`(?m)^cuda-build-sm120:\n\t\$\(CUDA_BUILD\) build --arch=(\S+)`)
	m := recipe.FindStringSubmatch(makefile)
	if m == nil {
		t.Fatal("Makefile cuda-build-sm120 recipe not found or no longer dispatches --arch")
	}
	if got := m[1]; got != "sm_120f" && got != "sm_120a" {
		t.Errorf("Makefile cuda-build-sm120 dispatches --arch=%s; the Blackwell recipe must carry the sm_120f (or sm_120a) suffix so NVFP4/FP4 kernels are compiled in", got)
	}
	for _, line := range strings.Split(makefile, "\n") {
		if strings.Contains(line, "--arch=") && plainBlackwellArch.MatchString(line[strings.Index(line, "--arch="):]) {
			t.Errorf("Makefile recipe drops the family suffix: %q", strings.TrimSpace(line))
		}
	}

	workflow := readRepoFile(t, root, ".github/workflows/cuda-build.yml")
	plainMatrixArch := regexp.MustCompile(`(?m)^\s*-\s*arch:\s*sm_12[0-9]\s*$`)
	if plainMatrixArch.MatchString(workflow) {
		t.Error(".github/workflows/cuda-build.yml nvcc matrix builds a plain sm_12x arch; use sm_120f so the Blackwell leg compiles the FP4 kernels")
	}
	if !regexp.MustCompile(`(?m)^\s*-\s*arch:\s*sm_120f\s*$`).MatchString(workflow) {
		t.Error(".github/workflows/cuda-build.yml nvcc matrix has no sm_120f Blackwell leg")
	}

	docker := readRepoFile(t, root, "Dockerfile.cuda")
	if !strings.Contains(docker, "arch=compute_120f,code=sm_120f") {
		t.Error("Dockerfile.cuda fat build no longer emits the compute_120f/sm_120f Blackwell gencode")
	}
}

func readRepoFile(t *testing.T, root, rel string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}
