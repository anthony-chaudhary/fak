package hooks

import (
	"context"
	"os"
	"path"
	"path/filepath"
	"strings"
	"testing"
)

func attrHalogenPrefix() string { return "HALO" + "GEN_" }
func attrAiperfPrefix() string  { return "AIP" + "ERF_" }
func attrPeonistPrefix() string { return "PEO" + "NIST_" }
func attrXHalogen() string      { return "X-Halo" + "gen-" }
func attrEnvHalogen() string    { return "EnvHalo" + "gen" }
func attrHdrHalogen() string    { return "HeaderHalo" + "gen" }
func attrOssPort() string       { return "oss-" + "port-" }
func attrPeonistBrand() string  { return "peo" + "nist" }
func attrHalogenBrand() string  { return "halo" + "gen" }
func attrAiperfFile() string    { return "ai" + "perf_" }

// fak-test:runtime fast est=50ms lane=default
func TestPublicAttributionDiff_CodeAndFilenames(t *testing.T) {
	t.Parallel()

	badFiles := []string{
		"internal/perfledger/" + attrAiperfFile() + "metrics.go",
		"internal/model/" + attrHalogenBrand() + "_server.go",
		"cmd/fak/" + attrPeonistBrand() + "_shim.go",
		"pkg/fakclient/" + attrOssPort() + "cache.go",
	}
	for _, f := range badFiles {
		t.Run("banned_filename_"+f, func(t *testing.T) {
			d := diffOf("/r", map[string][]string{f: {"package x"}})
			findings, err := gatePublicLeak(d)
			if err != nil {
				t.Fatal(err)
			}
			if !hasFindingFor(findings, "PUBLIC_LEAK", "public-attribution banned filename") {
				t.Fatalf("expected banned filename finding for %q, got %+v", f, findings)
			}
		})
	}

	dDoc := diffOf("/r", map[string][]string{"docs/" + attrAiperfFile() + "note.md": {"clean text"}})
	if fs, err := gatePublicLeak(dDoc); err != nil {
		t.Fatal(err)
	} else if hasFindingFor(fs, "PUBLIC_LEAK", "public-attribution banned filename") {
		t.Fatalf("docs/ file unexpectedly flagged for filename: %+v", fs)
	}

	codeBadLines := []string{
		`const env = "` + attrHalogenPrefix() + `DEVICE"`,
		`const env = "` + attrAiperfPrefix() + `MODE"`,
		`const env = "` + attrPeonistPrefix() + `FLAG"`,
		`const hdr = "` + attrXHalogen() + `Priority"`,
		`var ` + attrEnvHalogen() + `Device = "FAK_DEVICE"`,
		`var ` + attrHdrHalogen() + `Keep = "X-Fak-Keep"`,
		`const tag = "` + attrOssPort() + `kv"`,
		`const srv = "` + attrPeonistBrand() + `-ai"`,
		`const srv = "` + attrHalogenBrand() + `-flash-server"`,
	}
	for i, line := range codeBadLines {
		d := diffOf("/r", map[string][]string{"internal/engine/sample.go": {line}})
		findings, err := gatePublicLeak(d)
		if err != nil {
			t.Fatal(err)
		}
		if len(findings) == 0 {
			t.Fatalf("code line case %d (%q) produced 0 findings", i, line)
		}
	}

	cleanCode := diffOf("/r", map[string][]string{
		"internal/engine/sample.go": {
			`const EnvGPUDevice = "FAK_GPU_DEVICE"`,
			`const HeaderAdmissionPriority = "X-Fak-Priority"`,
			`// normal comment explaining scheduler invariants`,
		},
	})
	if fs, err := gatePublicLeak(cleanCode); err != nil {
		t.Fatal(err)
	} else if len(fs) != 0 {
		t.Fatalf("clean code flagged: %+v", fs)
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestPublicAttributionDiff_CommentsAndExemptions(t *testing.T) {
	t.Parallel()

	badComments := []string{
		"// " + "INSPIRE" + "-ONLY: internal study",
		"# " + "inspire" + " only reference",
		"// " + "clean" + "-room adaptation of scheduler",
		"/* " + "clean" + " room design reference */",
		" * " + "clean" + "-room seam for kv cache",
		"// " + "ADAPT" + " of upstream batcher",
		"// " + "DIRECT" + "-PORT from upstream",
		"// " + "PORT" + " from external module",
		"// " + "Ported" + " from vllm-project/vllm",
		" * " + "Derived" + " from NVIDIA/TensorRT-LLM",
		"// " + "Upstream" + " provenance: external repo",
		"// re-expressed in this package; " + "no upstream" + " code was copied.",
		"// " + "conceptually" + " informed by external design",
		"// " + "implemented" + " independently from scratch",
		"// " + "Adapted" + " from wandb/senpai",
		"// " + "Inspired" + " by ashhart/TensorFold",
		"// pinned @0123456789abcdef",
		"// (@0123456789abcdef0123456789abcdef01234567)",
		"// ref,@abcdef012345",
	}
	for i, line := range badComments {
		d := diffOf("/r", map[string][]string{"internal/engine/comments.go": {line}})
		findings := publicAttributionDiffFindings(d)
		if len(findings) == 0 {
			t.Fatalf("comment case %d (%q) produced 0 findings", i, line)
		}
	}

	okLines := []string{
		`// ` + `Ported` + ` from tools/scrub_public_copy.py`,
		`// ` + `Ported` + ` from shaders/matmul.metal`,
		`// ` + `Adapted` + ` from internal/compute/cuda/kernel.cuh`,
		`// ` + `Inspired` + ` by tools/check_links.py`,
		`// contact user@0123456789ab.example.com`,
		`// short tag @abc1234`,
		`const note = "` + `INSPIRE` + `-ONLY string literal is not a comment"`,
		`const note2 = "` + `clean` + `-room adaptation in string literal"`,
		`const note3 = "` + `PORT` + ` from string literal"`,
		`const note4 = "` + `no upstream` + ` code in string literal"`,
	}
	dClean := diffOf("/r", map[string][]string{"internal/engine/comments.go": okLines})
	if fs := publicAttributionDiffFindings(dClean); len(fs) != 0 {
		t.Fatalf("allowed comment/code lines flagged: %+v", fs)
	}

	exemptFiles := []string{
		"internal/hooks/public_attribution.go",
		"internal/hooks/public_attribution_test.go",
		"internal/hooks/gate_publicleak.go",
		"internal/hooks/gate_fileadmission.go",
		"internal/hooks/gate_fileadmission_test.go",
		"internal/noticeguard/granularity_test.go",
		"internal/architest/work_id_filename_test.go",
		"internal/model/v41_dspark_residency.go",
	}
	for _, ef := range exemptFiles {
		d := diffOf("/r", map[string][]string{
			ef: {`// ` + attrHalogenPrefix() + `TEST ` + "INSPIRE" + `-ONLY`},
		})
		if fs := publicAttributionDiffFindings(d); len(fs) != 0 {
			t.Fatalf("exempt file %q produced findings: %+v", ef, fs)
		}
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestPublicAttributionDiff_NoticeFiles(t *testing.T) {
	t.Parallel()

	badNoticeLines := []string{
		"Portions are a clean" + "-room adaptation.",
		"Conceptually" + " informed by upstream.",
		"No upstream" + " code was copied.",
		"Implemented" + " independently without copying.",
		"Marked inspire" + "-only.",
		"See " + attrOssPort() + "kv for details.",
		"Built for " + attrHalogenBrand() + " server.",
		"Adapted from " + attrPeonistBrand() + " project.",
		"Portions of internal/sandbox/oci are adapted.",
		"Adapted from `kimi_k3.py` and `helper.go`.",
	}
	for _, target := range []string{"THIRD_PARTY_NOTICES.md", "NOTICE.md"} {
		for i, line := range badNoticeLines {
			d := diffOf("/r", map[string][]string{target: {line}})
			if fs := publicAttributionDiffFindings(d); len(fs) == 0 {
				t.Fatalf("%s case %d (%q) produced 0 findings", target, i, line)
			}
		}
		clean := diffOf("/r", map[string][]string{
			target: {
				"Portions of this product are adapted from ggml-org/llama.cpp: https://github.com/ggml-org/llama.cpp (pinned at revision 83078fec0db82d6b5a00d9599062c38c39145755). Changes were made.",
			},
		})
		if fs := publicAttributionDiffFindings(clean); len(fs) != 0 {
			t.Fatalf("%s clean license line flagged: %+v", target, fs)
		}
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestPublicAttributionMessageFindings(t *testing.T) {
	t.Parallel()

	badMsgs := []string{
		"feat: land " + attrOssPort() + "worker",
		"feat: clean" + "-room from contract implementation",
		"fix: honor " + attrHalogenPrefix() + "MODE",
		"fix: honor " + attrAiperfPrefix() + "MODE",
		"fix: honor " + attrPeonistPrefix() + "MODE",
		"fix: read " + attrXHalogen() + "Priority header",
		"chore: drop " + attrPeonistBrand() + "-ai ref",
		"chore: drop " + attrHalogenBrand() + "-flash-server ref",
		"docs: " + "INSPIRE" + "-ONLY note",
		"feat: " + "ADAPT" + " of upstream queue",
		"feat: " + "DIRECT" + "-PORT of upstream queue",
	}
	for _, msg := range badMsgs {
		if fs := ScanMessageNeedles(msg, ""); len(fs) == 0 {
			t.Fatalf("ScanMessageNeedles missed %q", msg)
		}
		if fs := publicAttributionMessageFindings(msg); len(fs) == 0 {
			t.Fatalf("publicAttributionMessageFindings missed %q", msg)
		}
	}

	okMsgs := []string{
		"feat(hooks): add public attribution gate",
		"fix: clean\n\n# " + "INSPIRE" + "-ONLY comment ignored",
		"fix: clean\n# ------------------------ >8 ------------------------\n" + attrOssPort() + "ignored-after-scissors",
		"fix: clean\n\nSigned-off-by: Dev <dev@" + attrHalogenBrand() + "-flash-server.example>",
	}
	for _, msg := range okMsgs {
		if fs := publicAttributionMessageFindings(msg); len(fs) != 0 {
			t.Fatalf("allowed commit message %q flagged: %+v", msg, fs)
		}
	}
}

// fak-test:runtime fast est=10s lane=default
func TestTrackedTreeHasNoPrivateAttributionMarkers(t *testing.T) {
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	root := ""
	dir := wd
	for i := 0; i < 8; i++ {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			root = dir
			break
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	if root == "" {
		t.Fatalf("could not find go.mod from %s", wd)
	}

	out, code, err := realRunner(context.Background(), root, "ls-files", "-z", "--", "cmd/", "internal/", "pkg/")
	if err != nil || code != 0 {
		t.Skipf("git ls-files unavailable (code=%d err=%v)", code, err)
	}
	for _, rel := range strings.Split(out, "\x00") {
		if rel == "" {
			continue
		}
		norm := normalizeAttrPath(rel)
		if publicAttributionExempt[norm] {
			continue
		}
		base := strings.ToLower(path.Base(norm))
		if !strings.HasPrefix(base, attrAiperfFile()) && !strings.Contains(base, attrOssPort()) {
			continue
		}
		if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(norm))); err == nil {
			t.Errorf("%s: banned private-attribution filename remains in tracked tree", norm)
		}
	}

	pattern := `\b` + attrHalogenPrefix() + `[A-Z0-9_]+\b` +
		`|\b` + attrXHalogen() + `[A-Za-z0-9-]+\b` +
		`|\b` + attrEnvHalogen() + `[A-Za-z0-9_]*\b` +
		`|\b` + attrHdrHalogen() + `[A-Za-z0-9_]*\b` +
		`|\b[oO][sS][sS]-[pP][oO][rR][tT]-[A-Za-z0-9-]+` +
		`|\b[nN][oO] [uU][pP][sS][tT][rR][eE][aA][mM] [cC][oO][dD][eE] [wW][aA][sS] [cC][oO][pP][iI][eE][dD]\b`
	grepOut, grepCode, grepErr := realRunner(context.Background(), root, "grep", "-I", "-n", "-E", pattern, "--", "cmd/", "internal/", "pkg/")
	if grepErr != nil || (grepCode != 0 && grepCode != 1) {
		t.Skipf("git grep unavailable (code=%d err=%v)", grepCode, grepErr)
	}
	for _, line := range strings.Split(grepOut, "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		file, _, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		norm := normalizeAttrPath(file)
		if publicAttributionExempt[norm] {
			continue
		}
		if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(norm))); os.IsNotExist(err) {
			continue
		}
		t.Errorf("tracked tree private attribution match: %s", line)
	}
}
