// Package testgit makes a test process's git children hermetic, so fixture
// identities (fak-test <test@fak.local>, t <t@t>, ...) never reach a real
// checkout's config or its commits.
package testgit

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/sysproc"
)

// Fixture helpers run `git init` and `git config user.name fak-test` inside a
// temp repository. Two leaks turn those writes into the REAL checkout's
// identity, after which every commit made there carries a fixture author:
//
//   - a git hook (pre-commit running the test ratchet, pre-push running the Go
//     gate) exports GIT_DIR/GIT_INDEX_FILE/..., and an inherited GIT_DIR sends a
//     fixture `git config` or `git commit` to the hook's repository instead of
//     the child's cmd.Dir;
//   - `git config --global` (or an absent repository) writes the operator's
//     global config.
//
// IsolateGit removes both paths for every git child the test binary spawns,
// including children of the production code under test.

// RepoLocatingGitEnv names the variables a git hook exports to point git at the
// repository under commit. A fixture git child inherits none of them after
// IsolateGit clears the list.
var RepoLocatingGitEnv = []string{
	"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR",
	"GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_PREFIX",
	"GIT_NAMESPACE",
}

// IsolateGit makes this process's git children hermetic: it unsets
// RepoLocatingGitEnv, sets GIT_CONFIG_NOSYSTEM=1, asks Git to resolve its
// effective global configuration sources (replacing the former direct
// GIT_CONFIG_GLOBAL / HOME / XDG_CONFIG_HOME file probe), materializes a
// private 0600 snapshot (including any include and includeIf target files), and
// points GIT_CONFIG_GLOBAL at that snapshot. Child reads preserve effective
// settings, repeated values, and conditional includes while `git config --global`
// writes stay inside the private directory. Missing global or included config
// files produce an empty snapshot; errors omit configuration values. HOME stays
// untouched for Go's module and build caches. The returned func removes the
// snapshot directory. Call it from TestMain before m.Run; RunGitIsolated wraps
// that lifecycle.
func IsolateGit() (func(), error) {
	for _, name := range RepoLocatingGitEnv {
		if err := os.Unsetenv(name); err != nil {
			return func() {}, fmt.Errorf("unset %s: %w", name, err)
		}
	}
	dir, err := os.MkdirTemp("", "fak-test-gitconfig-")
	if err != nil {
		return func() {}, fmt.Errorf("create isolated git config dir: %w", err)
	}
	cleanup := func() { _ = os.RemoveAll(dir) }
	global, err := snapshotGlobalGitConfig(dir)
	if err != nil {
		cleanup()
		return func() {}, err
	}
	for _, kv := range [][2]string{{"GIT_CONFIG_GLOBAL", global}, {"GIT_CONFIG_NOSYSTEM", "1"}} {
		if err := os.Setenv(kv[0], kv[1]); err != nil {
			cleanup()
			return func() {}, fmt.Errorf("set %s: %w", kv[0], err)
		}
	}
	return cleanup, nil
}

type gitConfigEntry struct {
	originFile    string
	section       string
	subsection    string
	name          string
	value         string
	hasSubsection bool
	hasValue      bool
}

type gitConfigSnapshotter struct {
	ctx       context.Context
	dir       string
	emptyFile string
	seen      map[string]string
	nextID    int
}

// snapshotGlobalGitConfig queries Git for its global-scope configuration entries
// and writes a self-contained private snapshot tree rooted at dir/gitconfig.
func snapshotGlobalGitConfig(dir string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	snap := &gitConfigSnapshotter{
		ctx:  ctx,
		dir:  dir,
		seen: make(map[string]string),
	}
	defer func() {
		if snap.emptyFile != "" {
			_ = os.Remove(snap.emptyFile)
		}
	}()
	entries, err := snap.listGlobalEntries()
	if err != nil {
		return "", err
	}
	rewritten, err := snap.rewriteEntries(entries)
	if err != nil {
		return "", err
	}
	global := filepath.Join(dir, "gitconfig")
	if err := os.WriteFile(global, formatGitConfig(rewritten), 0o600); err != nil {
		return "", fmt.Errorf("write isolated git config: %w", err)
	}
	return global, nil
}

func (s *gitConfigSnapshotter) runGitConfig(args ...string) ([]byte, error) {
	cmd := sysproc.CommandContext(s.ctx, "git", append([]string{"config"}, args...)...)
	cmd.Dir = s.dir
	cmd.Env = append(os.Environ(),
		"GIT_CONFIG_NOSYSTEM=1",
		"GIT_CEILING_DIRECTORIES="+filepath.Dir(s.dir),
	)
	var out bytes.Buffer
	cmd.Stdout = &out
	if err := cmd.Run(); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}

func (s *gitConfigSnapshotter) listGlobalEntries() ([]gitConfigEntry, error) {
	raw, err := s.runGitConfig("--show-scope", "--show-origin", "--no-includes", "--list", "--null")
	if err != nil {
		return nil, fmt.Errorf("resolve global git config: %w", err)
	}
	if len(raw) == 0 {
		return nil, nil
	}
	fields := bytes.Split(raw, []byte{0})
	if len(fields[len(fields)-1]) != 0 {
		return nil, errors.New("parse global git config output: missing trailing NUL")
	}
	fields = fields[:len(fields)-1]
	if len(fields)%3 != 0 {
		return nil, fmt.Errorf("parse global git config output: unexpected field count %d", len(fields))
	}
	var entries []gitConfigEntry
	for i := 0; i < len(fields); i += 3 {
		if string(fields[i]) != "global" {
			continue
		}
		var originFile string
		if p, ok := strings.CutPrefix(string(fields[i+1]), "file:"); ok {
			originFile = p
		}
		entry, err := parseGitConfigRecord(string(fields[i+2]), originFile)
		if err != nil {
			return nil, err
		}
		entries = append(entries, entry)
	}
	return entries, nil
}

func (s *gitConfigSnapshotter) listFileEntries(file string) ([]gitConfigEntry, error) {
	raw, err := s.runGitConfig("--file", file, "--no-includes", "--list", "--null")
	if err != nil {
		return nil, fmt.Errorf("read included git config: %w", err)
	}
	if len(raw) == 0 {
		return nil, nil
	}
	fields := bytes.Split(raw, []byte{0})
	if len(fields[len(fields)-1]) != 0 {
		return nil, errors.New("parse included git config output: missing trailing NUL")
	}
	fields = fields[:len(fields)-1]
	entries := make([]gitConfigEntry, 0, len(fields))
	for _, f := range fields {
		entry, err := parseGitConfigRecord(string(f), file)
		if err != nil {
			return nil, err
		}
		entries = append(entries, entry)
	}
	return entries, nil
}

func (s *gitConfigSnapshotter) rewriteEntries(entries []gitConfigEntry) ([]gitConfigEntry, error) {
	out := make([]gitConfigEntry, 0, len(entries))
	for _, e := range entries {
		if e.section == "includeif" && e.hasSubsection && e.originFile != "" {
			e.subsection = rewriteRelativeGitDirCond(e.subsection, e.originFile)
		}
		if isIncludePathEntry(e) && e.hasValue && e.value != "" {
			target, err := s.resolveIncludePath(e.value, e.originFile)
			if err != nil {
				return nil, err
			}
			privateTarget, err := s.snapshotIncludeFile(target)
			if err != nil {
				return nil, err
			}
			e.value = filepath.ToSlash(privateTarget)
		}
		out = append(out, e)
	}
	return out, nil
}

func (s *gitConfigSnapshotter) resolveIncludePath(rawPath, originFile string) (string, error) {
	if rawPath == "~" || strings.HasPrefix(rawPath, "~/") || strings.HasPrefix(rawPath, `~\`) {
		return s.expandGitHomePath(rawPath)
	}
	if filepath.IsAbs(rawPath) || strings.HasPrefix(rawPath, "/") || strings.HasPrefix(rawPath, `\`) {
		return rawPath, nil
	}
	if originFile != "" {
		return filepath.Join(filepath.Dir(originFile), rawPath), nil
	}
	return rawPath, nil
}

func (s *gitConfigSnapshotter) expandGitHomePath(rawPath string) (string, error) {
	if s.emptyFile == "" {
		p := filepath.Join(s.dir, "empty.gitconfig")
		if err := os.WriteFile(p, nil, 0o600); err != nil {
			return "", fmt.Errorf("create git path probe file: %w", err)
		}
		s.emptyFile = p
	}
	out, err := s.runGitConfig("--file", s.emptyFile, "--type=path", "--default", rawPath, "--get", "testgit.pathprobe")
	if err != nil {
		return "", fmt.Errorf("expand git include path: %w", err)
	}
	expanded := strings.TrimSuffix(string(out), "\n")
	return strings.TrimSuffix(expanded, "\r"), nil
}

func (s *gitConfigSnapshotter) snapshotIncludeFile(target string) (string, error) {
	missingDst := filepath.Join(s.dir, "missing.gitconfig")
	if target == os.DevNull || target == "/dev/null" {
		return missingDst, nil
	}
	if _, err := os.Stat(target); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return missingDst, nil
		}
		return "", fmt.Errorf("stat included git config: %w", err)
	}
	key := filepath.Clean(target)
	if existing, ok := s.seen[key]; ok {
		return existing, nil
	}
	s.nextID++
	dst := filepath.Join(s.dir, fmt.Sprintf("include-%d.gitconfig", s.nextID))
	s.seen[key] = dst
	entries, err := s.listFileEntries(target)
	if err != nil {
		return "", err
	}
	rewritten, err := s.rewriteEntries(entries)
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(dst, formatGitConfig(rewritten), 0o600); err != nil {
		return "", fmt.Errorf("write isolated included git config: %w", err)
	}
	return dst, nil
}

func parseGitConfigRecord(rec, originFile string) (gitConfigEntry, error) {
	key, val, hasVal := strings.Cut(rec, "\n")
	section, subsection, name, hasSubsection, ok := splitGitConfigKey(key)
	if !ok {
		return gitConfigEntry{}, errors.New("parse git config entry: malformed key")
	}
	return gitConfigEntry{
		originFile:    originFile,
		section:       section,
		subsection:    subsection,
		name:          name,
		value:         val,
		hasSubsection: hasSubsection,
		hasValue:      hasVal,
	}, nil
}

func splitGitConfigKey(key string) (section, subsection, name string, hasSubsection, ok bool) {
	firstDot := strings.IndexByte(key, '.')
	lastDot := strings.LastIndexByte(key, '.')
	if firstDot <= 0 || lastDot >= len(key)-1 {
		return "", "", "", false, false
	}
	if firstDot == lastDot {
		return key[:firstDot], "", key[firstDot+1:], false, true
	}
	return key[:firstDot], key[firstDot+1 : lastDot], key[lastDot+1:], true, true
}

func isIncludePathEntry(e gitConfigEntry) bool {
	if e.name != "path" {
		return false
	}
	if e.section == "include" && !e.hasSubsection {
		return true
	}
	return e.section == "includeif" && e.hasSubsection && e.subsection != ""
}

func rewriteRelativeGitDirCond(cond, originFile string) string {
	for _, prefix := range []string{"gitdir:./", "gitdir/i:./"} {
		if rest, ok := strings.CutPrefix(cond, prefix); ok {
			kind := strings.TrimSuffix(prefix, "./")
			base := strings.TrimRight(filepath.ToSlash(filepath.Dir(originFile)), "/")
			return kind + base + "/" + rest
		}
	}
	return cond
}

func formatGitConfig(entries []gitConfigEntry) []byte {
	var b strings.Builder
	var curSection, curSub string
	var curHasSub, haveHeader bool
	for _, e := range entries {
		if !haveHeader || e.section != curSection || e.subsection != curSub || e.hasSubsection != curHasSub {
			if e.hasSubsection {
				b.WriteByte('[')
				b.WriteString(e.section)
				b.WriteByte(' ')
				b.WriteString(quoteGitConfigSubsection(e.subsection))
				b.WriteString("]\n")
			} else {
				b.WriteByte('[')
				b.WriteString(e.section)
				b.WriteString("]\n")
			}
			curSection, curSub, curHasSub, haveHeader = e.section, e.subsection, e.hasSubsection, true
		}
		b.WriteByte('\t')
		b.WriteString(e.name)
		if e.hasValue {
			b.WriteString(" = ")
			b.WriteString(quoteGitConfigValue(e.value))
		}
		b.WriteByte('\n')
	}
	return []byte(b.String())
}

func quoteGitConfigSubsection(s string) string {
	var b strings.Builder
	b.Grow(len(s) + 2)
	b.WriteByte('"')
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\\':
			b.WriteString(`\\`)
		case '"':
			b.WriteString(`\"`)
		default:
			b.WriteByte(s[i])
		}
	}
	b.WriteByte('"')
	return b.String()
}

func quoteGitConfigValue(s string) string {
	var b strings.Builder
	b.Grow(len(s) + 2)
	b.WriteByte('"')
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\\':
			b.WriteString(`\\`)
		case '"':
			b.WriteString(`\"`)
		case '\n':
			b.WriteString(`\n`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		default:
			b.WriteByte(s[i])
		}
	}
	b.WriteByte('"')
	return b.String()
}

// RunGitIsolated is a TestMain body: IsolateGit, run the tests, then fail the
// run if the repo-local identity (user.* in the local or worktree scope) of the
// checkout enclosing the package directory changed while they ran. That
// tripwire names a fixture write that escaped isolation some other way (a
// helper whose cmd.Dir was empty, so git acted on the package's own checkout).
// Use it as os.Exit(testgit.RunGitIsolated(m)).
func RunGitIsolated(m *testing.M) int {
	cleanup, err := IsolateGit()
	if err != nil {
		fmt.Fprintf(os.Stderr, "testgit: isolate git: %v\n", err)
		return 1
	}
	defer cleanup()
	before, probed := CheckoutIdentity(".")
	code := m.Run()
	if after, ok := CheckoutIdentity("."); probed && ok && after != before {
		fmt.Fprintf(os.Stderr, "testgit: the enclosing checkout's repo-local git identity changed while these tests ran (this or a concurrent test binary wrote it):\n--- before\n%s--- after\n%s", before, after)
		if code == 0 {
			code = 1
		}
	}
	return code
}

// CheckoutIdentity returns the user.* entries of the local and worktree config
// scopes of the repository enclosing dir, one "scope key value" per line, and
// whether the probe ran. Outside a repository it reports false.
func CheckoutIdentity(dir string) (string, bool) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd := sysproc.CommandContext(ctx, "git", "config", "--show-scope", "--get-regexp", `^user\.`)
	cmd.Dir = dir
	var out bytes.Buffer
	cmd.Stdout = &out
	if err := cmd.Run(); err != nil {
		// Exit 1 is "no matching key": an empty identity is a valid snapshot.
		if ee, ok := err.(*exec.ExitError); !ok || ee.ExitCode() != 1 {
			return "", false
		}
	}
	var b strings.Builder
	for _, line := range strings.Split(strings.ReplaceAll(out.String(), "\r\n", "\n"), "\n") {
		scope, _, _ := strings.Cut(line, "\t")
		if scope == "local" || scope == "worktree" {
			b.WriteString(line)
			b.WriteByte('\n')
		}
	}
	return b.String(), true
}
