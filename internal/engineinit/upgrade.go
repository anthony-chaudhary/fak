package engineinit

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/pathutil"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

const upgradeBackupDir = ".fak-upgrade-backup"

type UpgradeOptions struct {
	Dir       string
	ToVersion string
	DryRun    bool
	VerifyCmd string
	Rollback  bool
}

type UpgradeResult struct {
	Directory   string   `json:"directory"`
	FromVersion string   `json:"from_version,omitempty"`
	ToVersion   string   `json:"to_version,omitempty"`
	DryRun      bool     `json:"dry_run,omitempty"`
	RolledBack  bool     `json:"rolled_back,omitempty"`
	Updated     []string `json:"updated,omitempty"`
	Preserved   []string `json:"preserved,omitempty"`
	PinnedHeld  []string `json:"pinned_held,omitempty"`
	SpecDigest  string   `json:"spec_digest,omitempty"`
	DiffSummary string   `json:"diff_summary,omitempty"`
}

func Upgrade(ctx context.Context, opts UpgradeOptions) (UpgradeResult, error) {
	if opts.Dir == "" {
		return UpgradeResult{}, errors.New("--dir is required")
	}
	root, err := filepath.Abs(opts.Dir)
	if err != nil {
		return UpgradeResult{}, err
	}

	if opts.Rollback {
		return rollbackUpgrade(root, opts.DryRun)
	}

	if opts.ToVersion == "" {
		opts.ToVersion = DefaultFAKVersion
	}

	lock, err := readLockfile(root)
	if err != nil {
		return UpgradeResult{}, fmt.Errorf("read engine.lock.json: %w", err)
	}
	if lock.Generator != generatorID {
		return UpgradeResult{}, fmt.Errorf("unrecognized engine.lock.json generator %q", lock.Generator)
	}

	fromVersion := lock.FAKVersion
	module := moduleFromDirOrLock(root, lock)
	if module == "" {
		return UpgradeResult{}, errors.New("could not determine engine module path from go.mod or engine.lock.json")
	}

	pinnedHeld := collectPinnedIDs(lock.Components)
	lock.ResolveComponents(opts.ToVersion)
	lock.Upgrade = buildUpgradeCommand(module, opts.ToVersion, lock.Preset)
	if err := updateLockSpecDigest(&lock); err != nil {
		return UpgradeResult{}, fmt.Errorf("compute spec digest: %w", err)
	}

	lockBytes, err := json.MarshalIndent(lock, "", "  ")
	if err != nil {
		return UpgradeResult{}, err
	}
	lockBytes = append(lockBytes, '\n')

	goModPath := filepath.Join(root, "go.mod")
	oldGoMod, err := os.ReadFile(goModPath)
	if err != nil {
		return UpgradeResult{}, fmt.Errorf("read go.mod: %w", err)
	}
	newGoMod := updateGoModVersion(oldGoMod, opts.ToVersion)

	planned := []fileSpec{
		{path: "go.mod", generated: true, body: string(newGoMod)},
		{path: "engine.lock.json", generated: true, body: string(lockBytes)},
		{path: "generated/runtime.go", generated: true, body: renderRuntimeGo(module, opts.ToVersion)},
		{path: "cmd/engine/main.go", generated: true, body: renderMainGo(module, opts.ToVersion)},
	}

	result := UpgradeResult{
		Directory:   root,
		FromVersion: fromVersion,
		ToVersion:   opts.ToVersion,
		DryRun:      opts.DryRun,
		PinnedHeld:  pinnedHeld,
		SpecDigest:  lock.SpecDigest,
	}

	for _, userRel := range []string{"engine/spec.go", "engine/hooks.go", "README.md"} {
		if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(userRel))); err == nil {
			result.Preserved = append(result.Preserved, userRel)
		}
	}

	var toWrite []fileSpec
	for _, f := range planned {
		diskPath := filepath.Join(root, filepath.FromSlash(f.path))
		old, readErr := os.ReadFile(diskPath)
		if readErr != nil && !errors.Is(readErr, os.ErrNotExist) {
			return UpgradeResult{}, readErr
		}
		if readErr == nil && bytes.Equal(old, []byte(f.body)) {
			result.Preserved = append(result.Preserved, f.path)
			continue
		}
		result.Updated = append(result.Updated, f.path)
		toWrite = append(toWrite, f)
	}

	sort.Strings(result.Updated)
	sort.Strings(result.Preserved)
	sort.Strings(result.PinnedHeld)
	result.DiffSummary = formatDiffSummary(result)

	if opts.DryRun {
		return result, nil
	}

	if err := saveUpgradeBackup(root); err != nil {
		return UpgradeResult{}, fmt.Errorf("save upgrade backup: %w", err)
	}

	for _, f := range toWrite {
		if err := writeAtomic(filepath.Join(root, filepath.FromSlash(f.path)), []byte(f.body)); err != nil {
			return UpgradeResult{}, err
		}
	}

	if opts.VerifyCmd != "" {
		if out, err := runVerifyCommand(ctx, root, opts.VerifyCmd); err != nil {
			rbRes, rbErr := rollbackUpgrade(root, false)
			if rbErr != nil {
				return result, fmt.Errorf("verify failed (%w: %s) and rollback failed: %v", err, strings.TrimSpace(string(out)), rbErr)
			}
			rbRes.FromVersion = fromVersion
			rbRes.DiffSummary = fmt.Sprintf("rolled back %s -> %s after verify failure", opts.ToVersion, fromVersion)
			return rbRes, fmt.Errorf("verify command failed (rolled back): %w\n%s", err, strings.TrimSpace(string(out)))
		}
	}

	return result, nil
}

func RunUpgrade(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("engine upgrade", flag.ContinueOnError)
	fs.SetOutput(stderr)
	dir := fs.String("dir", ".", "engine module directory")
	to := fs.String("to", DefaultFAKVersion, "target fak module version")
	dryRun := fs.Bool("dry-run", false, "preview upgrade without writing files")
	verify := fs.String("verify", "", "verification command to run after upgrade")
	rollback := fs.Bool("rollback", false, "restore files from the previous upgrade backup")
	jsonOut := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}

	res, err := Upgrade(context.Background(), UpgradeOptions{
		Dir:       pathutil.ExpandTilde(*dir),
		ToVersion: *to,
		DryRun:    *dryRun,
		VerifyCmd: *verify,
		Rollback:  *rollback,
	})
	if err != nil {
		if *jsonOut && res.RolledBack {
			_ = encodeJSON(stdout, stderr, res)
		}
		fmt.Fprintf(stderr, "fak engine upgrade: %v\n", err)
		return 1
	}
	if *jsonOut {
		return encodeJSON(stdout, stderr, res)
	}
	fmt.Fprintln(stdout, res.DiffSummary)
	return 0
}

func saveUpgradeBackup(root string) error {
	backupRoot := filepath.Join(root, upgradeBackupDir)
	if err := os.RemoveAll(backupRoot); err != nil {
		return err
	}
	if err := os.MkdirAll(backupRoot, 0o755); err != nil {
		return err
	}

	candidates := []string{"go.mod", "engine.lock.json", "cmd/engine/main.go"}
	genDir := filepath.Join(root, "generated")
	if entries, err := os.ReadDir(genDir); err == nil {
		for _, e := range entries {
			if !e.IsDir() {
				candidates = append(candidates, filepath.ToSlash(filepath.Join("generated", e.Name())))
			}
		}
	}

	for _, rel := range candidates {
		src := filepath.Join(root, filepath.FromSlash(rel))
		data, err := os.ReadFile(src)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			return err
		}
		dst := filepath.Join(backupRoot, filepath.FromSlash(rel))
		if err := writeAtomic(dst, data); err != nil {
			return err
		}
	}
	return nil
}

func rollbackUpgrade(root string, dryRun bool) (UpgradeResult, error) {
	backupRoot := filepath.Join(root, upgradeBackupDir)
	if _, err := os.Stat(backupRoot); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return UpgradeResult{}, fmt.Errorf("no upgrade backup found at %s", backupRoot)
		}
		return UpgradeResult{}, err
	}

	var restored []string
	err := filepath.WalkDir(backupRoot, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(backupRoot, path)
		if err != nil {
			return err
		}
		relSlash := filepath.ToSlash(rel)
		if !dryRun {
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			if err := writeAtomic(filepath.Join(root, rel), data); err != nil {
				return err
			}
		}
		restored = append(restored, relSlash)
		return nil
	})
	if err != nil {
		return UpgradeResult{}, err
	}
	if len(restored) == 0 {
		return UpgradeResult{}, fmt.Errorf("upgrade backup at %s is empty", backupRoot)
	}
	sort.Strings(restored)

	res := UpgradeResult{
		Directory:  root,
		DryRun:     dryRun,
		RolledBack: true,
		Updated:    restored,
	}
	if lock, err := readLockfile(root); err == nil {
		res.ToVersion = lock.FAKVersion
		res.SpecDigest = lock.SpecDigest
		res.PinnedHeld = collectPinnedIDs(lock.Components)
	}
	res.DiffSummary = fmt.Sprintf("rolled back %d file(s) from %s (version=%s)", len(restored), upgradeBackupDir, res.ToVersion)
	return res, nil
}

func runVerifyCommand(ctx context.Context, dir, command string) ([]byte, error) {
	var cmd *exec.Cmd
	if runtime.GOOS == "windows" {
		cmd = exec.CommandContext(ctx, "cmd", "/C", command)
	} else {
		cmd = exec.CommandContext(ctx, "sh", "-c", command)
	}
	cmd.Dir = dir
	windowgate.ConfigureBackgroundCommand(cmd)
	return cmd.CombinedOutput()
}

func moduleFromDirOrLock(root string, lock enginekit.Lockfile) string {
	if raw, err := os.ReadFile(filepath.Join(root, "go.mod")); err == nil {
		for _, line := range strings.Split(string(raw), "\n") {
			fields := strings.Fields(strings.TrimSpace(line))
			if len(fields) >= 2 && fields[0] == "module" {
				return fields[1]
			}
		}
	}
	return moduleFromUpgrade(lock.Upgrade)
}

func updateGoModVersion(raw []byte, toVersion string) []byte {
	const fakMod = "github.com/anthony-chaudhary/fak"
	lines := strings.Split(string(raw), "\n")
	replaced := false
	for i, line := range lines {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "replace ") {
			continue
		}
		if strings.Contains(trimmed, fakMod+" ") {
			idx := strings.Index(line, fakMod)
			prefix := line[:idx+len(fakMod)]
			rest := strings.TrimSpace(line[idx+len(fakMod):])
			fields := strings.Fields(rest)
			if len(fields) >= 1 {
				fields[0] = toVersion
				lines[i] = prefix + " " + strings.Join(fields, " ")
				replaced = true
			}
		}
	}
	if !replaced {
		return raw
	}
	return []byte(strings.Join(lines, "\n"))
}

func collectPinnedIDs(components []enginekit.ComponentLock) []string {
	var pinned []string
	for _, c := range components {
		if (c.PinMode != "" && c.PinMode != enginekit.PinFollowRoot) || c.Override != "" {
			pinned = append(pinned, c.ID)
		}
	}
	sort.Strings(pinned)
	return pinned
}

func buildUpgradeCommand(module, version, preset string) []string {
	cmd := []string{"fak", "engine", "upgrade", "--dir", ".", "--module", module, "--to", version}
	if preset != "" {
		return append(cmd, "--preset", preset)
	}
	return cmd
}

func formatDiffSummary(res UpgradeResult) string {
	prefix := "upgraded"
	if res.DryRun {
		prefix = "dry-run upgrade"
	}
	return fmt.Sprintf("%s %s -> %s (updated=%d, preserved=%d, pinned=%d)", prefix, res.FromVersion, res.ToVersion, len(res.Updated), len(res.Preserved), len(res.PinnedHeld))
}
