package adjudicator

import (
	"bytes"
	"compress/zlib"
	"context"
	"crypto/sha1"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func initTestGitRepo(t *testing.T, root string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(root, ".git", "objects"), 0o755); err != nil {
		t.Fatalf("mkdir .git/objects: %v", err)
	}
	if err := os.WriteFile(filepath.Join(root, ".git", "HEAD"), []byte("ref: refs/heads/main\n"), 0o644); err != nil {
		t.Fatalf("write .git/HEAD: %v", err)
	}
}

func writeTestGitLooseBlob(t *testing.T, root string, content []byte) [sha1.Size]byte {
	t.Helper()
	raw := append([]byte(fmt.Sprintf("blob %d\x00", len(content))), content...)
	sum := sha1.Sum(raw)
	hexID := hex.EncodeToString(sum[:])
	objPath := filepath.Join(root, ".git", "objects", hexID[:2], hexID[2:])
	if _, err := os.Stat(objPath); err == nil {
		return sum
	}
	if err := os.MkdirAll(filepath.Dir(objPath), 0o755); err != nil {
		t.Fatalf("mkdir object dir: %v", err)
	}
	var zb bytes.Buffer
	zw := zlib.NewWriter(&zb)
	if _, err := zw.Write(raw); err != nil {
		t.Fatalf("zlib write: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zlib close: %v", err)
	}
	if err := os.WriteFile(objPath, zb.Bytes(), 0o644); err != nil {
		t.Fatalf("write loose blob: %v", err)
	}
	return sum
}

type testGitIndexEntry struct {
	path string
	blob [sha1.Size]byte
	size uint32
}

func writeTestGitIndex(t *testing.T, root string, entries []testGitIndexEntry) {
	t.Helper()
	sorted := append([]testGitIndexEntry(nil), entries...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].path < sorted[j].path })
	var buf bytes.Buffer
	buf.WriteString("DIRC")
	_ = binary.Write(&buf, binary.BigEndian, uint32(2))
	_ = binary.Write(&buf, binary.BigEndian, uint32(len(sorted)))
	for _, e := range sorted {
		start := buf.Len()
		var fixed [60]byte
		binary.BigEndian.PutUint32(fixed[24:28], 0o100644)
		binary.BigEndian.PutUint32(fixed[36:40], e.size)
		copy(fixed[40:60], e.blob[:])
		buf.Write(fixed[:])
		nameLen := len(e.path)
		if nameLen > 0x0fff {
			nameLen = 0x0fff
		}
		_ = binary.Write(&buf, binary.BigEndian, uint16(nameLen))
		buf.WriteString(e.path)
		buf.WriteByte(0)
		for (buf.Len()-start)%8 != 0 {
			buf.WriteByte(0)
		}
	}
	sum := sha1.Sum(buf.Bytes())
	buf.Write(sum[:])
	if err := os.WriteFile(filepath.Join(root, ".git", "index"), buf.Bytes(), 0o644); err != nil {
		t.Fatalf("write .git/index: %v", err)
	}
}

func selfDisposalRepo(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	initTestGitRepo(t, root)
	return root
}

func selfDisposalWrite(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("scratch"), 0644); err != nil {
		t.Fatal(err)
	}
}

func writeSelfDisposalText(t *testing.T, path, contents string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(contents), 0644); err != nil {
		t.Fatal(err)
	}
}

func selfDisposalReceipt(a *Adjudicator, trace, path string, seq uint64) {
	call := receiptCall(trace, "write_file", fmt.Sprintf(`{"path":%q}`, path), seq)
	a.ObserveResult(context.Background(), call, &abi.Result{Call: call, Status: abi.StatusOK, Outcome: abi.OutcomeCommitted})
}

func selfDisposalVerdict(a *Adjudicator, trace, command string, seq uint64) abi.Verdict {
	call := receiptCall(trace, "Bash", fmt.Sprintf(`{"command":%q}`, command), seq)
	return a.Adjudicate(context.Background(), call)
}

func TestSelfAuthoredUntrackedRemovalAllowsUnrelatedGlobalInclude(t *testing.T) {
	base := t.TempDir()
	home := filepath.Join(base, "home")
	included := filepath.Join(home, "included.gitconfig")
	writeSelfDisposalText(t, included, "[user]\n\tname = CI Runner\n")
	writeSelfDisposalText(t, filepath.Join(home, ".gitconfig"), fmt.Sprintf("[include]\n\tpath = %q\n", filepath.ToSlash(included)))
	t.Setenv("HOME", home)
	if runtime.GOOS == "windows" {
		t.Setenv("USERPROFILE", home)
	}

	root := filepath.Join(base, "repo")
	initTestGitRepo(t, root)
	target := filepath.Join(root, "scratch.txt")
	selfDisposalWrite(t, target)
	if ignored, err := repositoryIgnores(root, target); err != nil || ignored {
		t.Fatalf("repositoryIgnores = %v,%v", ignored, err)
	}
	a := New(Policy{Allow: map[string]bool{"Bash": true}})
	a.receiptRoot = root
	selfDisposalReceipt(a, "trace-include", target, 1)
	if operation, ok := a.AuthoredPath("trace-include", target); !ok {
		t.Fatalf("receipt = %d,%v; root=%q target=%q", operation, ok, root, target)
	}
	call := receiptCall("trace-include", "Bash", `{"command":"rm scratch.txt"}`, 2)
	if !a.selfAuthoredUntrackedRemoval(call, decodeArgs(context.Background(), call)) {
		t.Fatal("unrelated global include suppressed eligible self-disposal")
	}
}

func TestSelfAuthoredUntrackedRemovalAllowsUnrelatedConditionalInclude(t *testing.T) {
	base := t.TempDir()
	home := filepath.Join(base, "home")
	included := filepath.Join(home, "runner.gitconfig")
	writeSelfDisposalText(t, included, "[safe]\n\tdirectory = *\n")
	writeSelfDisposalText(t, filepath.Join(home, ".gitconfig"), fmt.Sprintf("[includeIf %q]\n\tpath = %q\n", "gitdir:~/work/", filepath.ToSlash(included)))
	t.Setenv("HOME", home)
	if runtime.GOOS == "windows" {
		t.Setenv("USERPROFILE", home)
	}

	root := filepath.Join(base, "repo")
	initTestGitRepo(t, root)
	target := filepath.Join(root, "scratch.txt")
	selfDisposalWrite(t, target)
	if ignored, err := repositoryIgnores(root, target); err != nil || ignored {
		t.Fatalf("repositoryIgnores = %v,%v", ignored, err)
	}
	a := New(Policy{Allow: map[string]bool{"Bash": true}})
	a.receiptRoot = root
	selfDisposalReceipt(a, "trace-conditional", target, 1)
	if operation, ok := a.AuthoredPath("trace-conditional", target); !ok {
		t.Fatalf("receipt = %d,%v; root=%q target=%q", operation, ok, root, target)
	}
	call := receiptCall("trace-conditional", "Bash", `{"command":"rm scratch.txt"}`, 2)
	if !a.selfAuthoredUntrackedRemoval(call, decodeArgs(context.Background(), call)) {
		t.Fatal("unrelated conditional include suppressed eligible self-disposal")
	}
}

func TestSelfAuthoredUntrackedRemovalRejectsIncludedExternalExcludes(t *testing.T) {
	base := t.TempDir()
	home := filepath.Join(base, "home")
	included := filepath.Join(home, "included.gitconfig")
	writeSelfDisposalText(t, included, "[core]\n\texcludesFile = ~/.global-ignore\n")
	writeSelfDisposalText(t, filepath.Join(home, ".gitconfig"), fmt.Sprintf("[include]\n\tpath = %q\n", filepath.ToSlash(included)))
	t.Setenv("HOME", home)
	if runtime.GOOS == "windows" {
		t.Setenv("USERPROFILE", home)
	}

	root := filepath.Join(base, "repo")
	initTestGitRepo(t, root)
	target := filepath.Join(root, "scratch.txt")
	selfDisposalWrite(t, target)
	a := New(Policy{Allow: map[string]bool{"Bash": true}})
	a.receiptRoot = root
	selfDisposalReceipt(a, "trace-excludes", target, 1)
	call := receiptCall("trace-excludes", "Bash", `{"command":"rm scratch.txt"}`, 2)
	if a.selfAuthoredUntrackedRemoval(call, decodeArgs(context.Background(), call)) {
		t.Fatal("included external excludes did not fail closed")
	}
}

func TestSelfAuthoredUntrackedRemovalAllowsOnlyPriorSameTraceReceipt(t *testing.T) {
	t.Parallel()
	root := selfDisposalRepo(t)
	target := filepath.Join(root, "scratch.txt")
	selfDisposalWrite(t, target)
	a := New(Policy{Allow: map[string]bool{"Bash": true}})
	a.receiptRoot = root

	if v := selfDisposalVerdict(a, "trace-a", "rm scratch.txt", 2); v.Kind != abi.VerdictRequireWitness {
		t.Fatalf("intent without receipt = %v, want RequireWitness", v.Kind)
	}
	selfDisposalReceipt(a, "trace-a", target, 1)
	if op, ok := a.AuthoredPath("trace-a", target); !ok || op != 1 {
		t.Fatalf("receipt = %d,%v", op, ok)
	}
	direct := receiptCall("trace-a", "Bash", `{"command":"rm scratch.txt"}`, 2)
	if !a.selfAuthoredUntrackedRemoval(direct, decodeArgs(context.Background(), direct)) {
		parsed, parseOK := plainSingleRMTarget("rm scratch.txt")
		canonical, canonOK := canonicalLocalReceiptPath(root, filepath.Join(root, parsed))
		info, statErr := os.Lstat(canonical)
		prior := a.hasPriorWriteReceipt("trace-a", canonical, 2)
		tracked, indexErr := gitIndexTracks(root, canonical)
		t.Fatalf("direct failed: parsed=%q/%v canonical=%q/%v stat=%v/%v prior=%v tracked=%v/%v root=%q", parsed, parseOK, canonical, canonOK, info, statErr, prior, tracked, indexErr, root)
	}
	if v := selfDisposalVerdict(a, "trace-b", "rm scratch.txt", 2); v.Kind != abi.VerdictRequireWitness {
		t.Fatalf("cross trace = %v, want RequireWitness", v.Kind)
	}
	v := selfDisposalVerdict(a, "trace-a", "rm scratch.txt", 2)
	if v.Kind != abi.VerdictAllow || v.By != "monitor/reversibility" || v.Meta["witness"] != "trace-authored-git-untracked" {
		t.Fatalf("same trace prior receipt = %+v, want witnessed Allow", v)
	}
	if v := selfDisposalVerdict(a, "trace-a", "rm scratch.txt", 1); v.Kind != abi.VerdictRequireWitness {
		t.Fatalf("same/later operation = %v, want RequireWitness", v.Kind)
	}
	if v := selfDisposalVerdict(a, "trace-a", "rm scratch.txt", 0); v.Kind != abi.VerdictRequireWitness {
		t.Fatalf("missing sequence = %v, want RequireWitness", v.Kind)
	}
	a.ResetRun()
	if v := selfDisposalVerdict(a, "trace-a", "rm scratch.txt", 2); v.Kind != abi.VerdictRequireWitness {
		t.Fatalf("after reset = %v, want RequireWitness", v.Kind)
	}
}

func selfDisposalStageFile(t *testing.T, root, relPath string) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(relPath)))
	if err != nil {
		t.Fatalf("read %s: %v", relPath, err)
	}
	blob := writeTestGitLooseBlob(t, root, data)
	writeTestGitIndex(t, root, []testGitIndexEntry{{path: relPath, blob: blob, size: uint32(len(data))}})
}

func TestSelfAuthoredRemovalKeepsGitIndexedFilesWitnessed(t *testing.T) {
	t.Parallel()
	base := t.TempDir()
	for _, tc := range []struct {
		name   string
		commit bool
	}{
		{name: "staged-new"},
		{name: "committed", commit: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := filepath.Join(base, tc.name)
			initTestGitRepo(t, root)
			target := filepath.Join(root, "owned.txt")
			selfDisposalWrite(t, target)
			selfDisposalStageFile(t, root, "owned.txt")
			_ = tc.commit
			tracked, err := gitIndexTracks(root, target)
			if err != nil || !tracked {
				t.Fatalf("gitIndexTracks = %v,%v, want true,nil", tracked, err)
			}
			a := New(Policy{Allow: map[string]bool{"Bash": true}})
			a.receiptRoot = root
			selfDisposalReceipt(a, "trace-a", target, 1)
			if v := selfDisposalVerdict(a, "trace-a", "rm owned.txt", 2); v.Kind != abi.VerdictRequireWitness {
				t.Fatalf("indexed removal = %v, want RequireWitness", v.Kind)
			}
		})
	}
}

func TestGitIndexTracksUntrackedAndRejectsCorruption(t *testing.T) {
	t.Parallel()
	root := selfDisposalRepo(t)
	trackedPath := filepath.Join(root, "tracked.txt")
	selfDisposalWrite(t, trackedPath)
	selfDisposalStageFile(t, root, "tracked.txt")
	target := filepath.Join(root, "loose.txt")
	selfDisposalWrite(t, target)
	tracked, err := gitIndexTracks(root, target)
	if err != nil || tracked {
		t.Fatalf("untracked = %v,%v, want false,nil", tracked, err)
	}
	index := filepath.Join(root, ".git", "index")
	data, err := os.ReadFile(index)
	if err != nil {
		t.Fatal(err)
	}
	data[len(data)-1] ^= 0xff
	if err := os.WriteFile(index, data, 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := gitIndexTracks(root, target); err == nil {
		t.Fatal("corrupt index did not fail closed")
	}
}

func selfDisposalCall(trace, tool, command, workdir string, seq uint64) *abi.ToolCall {
	args := fmt.Sprintf(`{"command":%q}`, command)
	if workdir != "" {
		args = fmt.Sprintf(`{"command":%q,"workdir":%q}`, command, workdir)
	}
	return receiptCall(trace, tool, args, seq)
}

func TestSelfAuthoredUntrackedRemovalAliasesAndWorkdir(t *testing.T) {
	t.Parallel()
	root := selfDisposalRepo(t)
	target := filepath.Join(root, "sub", "scratch.txt")
	selfDisposalWrite(t, target)
	a := New(Policy{Allow: map[string]bool{"Bash": true}})
	a.receiptRoot = root
	selfDisposalReceipt(a, "trace-a", target, 1)
	cases := []struct{ name, command, workdir string }{
		{"relative", "rm sub/scratch.txt", ""},
		{"end-of-options", "rm -- sub/scratch.txt", ""},
		{"absolute", `rm "` + filepath.ToSlash(target) + `"`, ""},
		{"workdir", "rm scratch.txt", filepath.Join(root, "sub")},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			call := selfDisposalCall("trace-a", "Bash", tc.command, tc.workdir, 2)
			if !a.selfAuthoredUntrackedRemoval(call, decodeArgs(context.Background(), call)) {
				t.Fatal("helper rejected eligible alias")
			}
			v := a.Adjudicate(context.Background(), call)
			if v.Kind != abi.VerdictAllow || v.Meta["witness"] != "trace-authored-git-untracked" {
				t.Fatalf("verdict = %+v", v)
			}
		})
	}
}

func TestSelfAuthoredUntrackedRemovalProtectsIgnoredReceipt(t *testing.T) {
	t.Parallel()
	root := selfDisposalRepo(t)
	if err := os.WriteFile(filepath.Join(root, ".gitignore"), []byte("*.log\n"), 0644); err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(root, "scratch.log")
	selfDisposalWrite(t, target)
	a := New(Policy{Allow: map[string]bool{"Bash": true}})
	a.receiptRoot = root
	selfDisposalReceipt(a, "trace-a", target, 1)
	if v := selfDisposalVerdict(a, "trace-a", "rm scratch.log", 2); v.Kind != abi.VerdictRequireWitness {
		t.Fatalf("ignored receipt-authored file = %+v, want RequireWitness", v)
	}
}

func TestGitIndexTracksRejectsUnsupportedVersion(t *testing.T) {
	t.Parallel()
	root := selfDisposalRepo(t)
	target := filepath.Join(root, "loose.txt")
	selfDisposalWrite(t, target)
	tracked := filepath.Join(root, "tracked.txt")
	selfDisposalWrite(t, tracked)
	selfDisposalStageFile(t, root, "tracked.txt")
	index := filepath.Join(root, ".git", "index")
	data, err := os.ReadFile(index)
	if err != nil {
		t.Fatal(err)
	}
	binary.BigEndian.PutUint32(data[4:8], 4)
	sum := sha1.Sum(data[:len(data)-sha1.Size])
	copy(data[len(data)-sha1.Size:], sum[:])
	if err := os.WriteFile(index, data, 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := gitIndexTracks(root, target); err == nil {
		t.Fatal("unsupported index version did not fail closed")
	}
}

func TestSelfAuthoredUntrackedRemovalRejectsNonPlainCommands(t *testing.T) {
	t.Parallel()
	root := selfDisposalRepo(t)
	target := filepath.Join(root, "scratch.txt")
	selfDisposalWrite(t, target)
	a := New(Policy{Allow: map[string]bool{"Bash": true, "shell": true, "shell_command": true, "Exec": true}})
	a.receiptRoot = root
	selfDisposalReceipt(a, "trace-a", target, 1)

	cases := []struct {
		name    string
		tool    string
		command string
	}{
		{"force", "Bash", "rm -f scratch.txt"},
		{"recursive", "Bash", "rm -r scratch.txt"},
		{"multiple", "Bash", "rm scratch.txt other.txt"},
		{"glob", "Bash", "rm *.txt"},
		{"variable", "Bash", "rm $x"},
		{"substitution", "Bash", "rm $(echo scratch.txt)"},
		{"backticks", "Bash", "rm `echo scratch.txt`"},
		{"chain", "Bash", "rm scratch.txt && echo x"},
		{"env-wrapper", "Bash", "env rm scratch.txt"},
		{"assignment", "Bash", "X=1 rm scratch.txt"},
		{"absolute-program", "Bash", "/bin/rm scratch.txt"},
		{"other-absolute-program", "Bash", "/tmp/rm scratch.txt"},
		{"unsupported-tool", "Exec", "rm scratch.txt"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			call := selfDisposalCall("trace-a", tc.tool, tc.command, "", 2)
			if a.selfAuthoredUntrackedRemoval(call, decodeArgs(context.Background(), call)) {
				t.Fatal("non-plain command admitted by helper")
			}
			if v := a.Adjudicate(context.Background(), call); v.Kind != abi.VerdictRequireWitness {
				t.Fatalf("verdict = %+v, want RequireWitness", v)
			}
		})
	}
}

func TestSelfAuthoredUntrackedRemovalRejectsFailedWriteAndNonRegularTargets(t *testing.T) {
	t.Parallel()
	root := selfDisposalRepo(t)
	a := New(Policy{Allow: map[string]bool{"Bash": true}})
	a.receiptRoot = root

	failed := filepath.Join(root, "failed.txt")
	selfDisposalWrite(t, failed)
	failedCall := receiptCall("trace-a", "write_file", fmt.Sprintf(`{"path":%q}`, failed), 1)
	a.ObserveResult(context.Background(), failedCall, &abi.Result{Call: failedCall, Status: abi.StatusError, Outcome: abi.OutcomeCommitted})
	if v := selfDisposalVerdict(a, "trace-a", "rm failed.txt", 2); v.Kind != abi.VerdictRequireWitness {
		t.Fatalf("failed write = %+v, want RequireWitness", v)
	}

	dir := filepath.Join(root, "scratch-dir")
	if err := os.Mkdir(dir, 0755); err != nil {
		t.Fatal(err)
	}
	selfDisposalReceipt(a, "trace-a", dir, 1)
	if v := selfDisposalVerdict(a, "trace-a", "rm scratch-dir", 2); v.Kind != abi.VerdictRequireWitness {
		t.Fatalf("directory = %+v, want RequireWitness", v)
	}

	missing := filepath.Join(root, "missing.txt")
	selfDisposalReceipt(a, "trace-a", missing, 1)
	if v := selfDisposalVerdict(a, "trace-a", "rm missing.txt", 2); v.Kind != abi.VerdictRequireWitness {
		t.Fatalf("missing = %+v, want RequireWitness", v)
	}

	realTarget := filepath.Join(root, "real.txt")
	selfDisposalWrite(t, realTarget)
	link := filepath.Join(root, "link.txt")
	if err := os.Symlink(realTarget, link); err != nil {
		t.Logf("symlink unavailable: %v", err)
		return
	}
	selfDisposalReceipt(a, "trace-a", link, 1)
	if v := selfDisposalVerdict(a, "trace-a", "rm link.txt", 2); v.Kind != abi.VerdictRequireWitness {
		t.Fatalf("symlink = %+v, want RequireWitness", v)
	}
}

func TestGitIndexTracksSkipHashConfigOnly(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name    string
		config  string
		wantErr bool
	}{
		{name: "without_skiphash_fails_closed", config: "[core]\n\tbare = false\n", wantErr: true},
		{name: "with_index_skiphash", config: "[index]\n\tskipHash = true\n", wantErr: false},
		{name: "with_feature_manyfiles", config: "[feature]\n\tmanyFiles = true\n", wantErr: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := selfDisposalRepo(t)
			writeSelfDisposalText(t, filepath.Join(root, ".git", "config"), tc.config)
			trackedPath := filepath.Join(root, "tracked.txt")
			selfDisposalWrite(t, trackedPath)
			selfDisposalStageFile(t, root, "tracked.txt")
			indexPath := filepath.Join(root, ".git", "index")
			data, err := os.ReadFile(indexPath)
			if err != nil {
				t.Fatal(err)
			}
			for i := len(data) - sha1.Size; i < len(data); i++ {
				data[i] = 0
			}
			if err := os.WriteFile(indexPath, data, 0o644); err != nil {
				t.Fatal(err)
			}
			loose := filepath.Join(root, "loose.txt")
			selfDisposalWrite(t, loose)

			trackedLoose, err := gitIndexTracks(root, loose)
			if (err != nil) != tc.wantErr {
				t.Fatalf("loose err = %v, wantErr=%v", err, tc.wantErr)
			}
			if !tc.wantErr && trackedLoose {
				t.Fatal("loose file reported tracked under skipHash")
			}
			if !tc.wantErr {
				tracked, err := gitIndexTracks(root, trackedPath)
				if err != nil || !tracked {
					t.Fatalf("tracked = %v,%v, want true,nil", tracked, err)
				}
			}
		})
	}
}
