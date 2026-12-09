package worktreesparse

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

type Runner func(dir string, args []string) (rc int, out string)

type Options struct {
	Sparse     bool
	NoSparse   bool
	SparseCone []string
}

func (o Options) SparseEnabled() bool {
	return o.Sparse || len(o.SparseCone) > 0
}

func (o Options) Mode() string {
	if len(o.SparseCone) > 0 {
		return "cone"
	}
	if o.Sparse {
		return "no-cone"
	}
	return "full"
}

func HasWorktreeInclude(root string) bool {
	if strings.TrimSpace(root) == "" {
		return false
	}
	fi, err := os.Stat(filepath.Join(root, ".worktreeinclude"))
	return err == nil && !fi.IsDir()
}

func Resolve(root string, opts Options) Options {
	if !opts.NoSparse && len(opts.SparseCone) == 0 && !opts.Sparse && HasWorktreeInclude(root) {
		opts.Sparse = true
	}
	if !opts.NoSparse && len(opts.SparseCone) == 0 && opts.Sparse {
		if patterns := ReadIncludePatterns(root); len(patterns) > 0 {
			if dirs, ok := ExtractConeDirs(patterns); ok {
				opts.SparseCone = dirs
			}
		}
	}
	return opts
}

func CheckoutWorkers() int {
	if raw := strings.TrimSpace(os.Getenv("FAK_WORKTREE_CHECKOUT_WORKERS")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n >= 1 {
			return n
		}
	}
	n := runtime.NumCPU()
	if n > 8 {
		n = 8
	}
	if n < 1 {
		n = 1
	}
	return n
}

func ReadIncludePatterns(candidates ...string) []string {
	for _, dir := range candidates {
		dir = strings.TrimSpace(dir)
		if dir == "" {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, ".worktreeinclude"))
		if err != nil {
			continue
		}
		var patterns []string
		for _, raw := range strings.Split(string(data), "\n") {
			line := strings.TrimSpace(raw)
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			patterns = append(patterns, line)
		}
		return patterns
	}
	return nil
}

func ExtractConeDirs(patterns []string) ([]string, bool) {
	if len(patterns) == 0 {
		return nil, false
	}
	var dirs []string
	seen := make(map[string]bool)
	for _, raw := range patterns {
		p := strings.TrimSpace(raw)
		if p == "" {
			continue
		}
		if strings.HasPrefix(p, "!") {
			return nil, false
		}
		if strings.HasPrefix(p, "/") && strings.HasSuffix(p, "/**") {
			dir := strings.TrimSuffix(strings.TrimPrefix(p, "/"), "/**")
			dir = strings.Trim(dir, "/")
			if dir == "" || strings.ContainsAny(dir, "*?[") {
				return nil, false
			}
			if !seen[dir] {
				seen[dir] = true
				dirs = append(dirs, dir)
			}
			continue
		}
		if strings.HasPrefix(p, "/") && !strings.Contains(p[1:], "/") && !strings.HasSuffix(p, "**") {
			continue
		}
		return nil, false
	}
	if len(dirs) == 0 {
		return nil, false
	}
	return dirs, true
}

func ConfigureWorktreeDefaults(wt, root string, run Runner) {
	if run == nil {
		return
	}
	if strings.TrimSpace(root) != "" {
		_, _ = run(root, []string{"config", "extensions.worktreeConfig", "true"})
	} else if strings.TrimSpace(wt) != "" {
		_, _ = run(wt, []string{"config", "extensions.worktreeConfig", "true"})
	}
	if strings.TrimSpace(wt) != "" {
		_, _ = run(wt, []string{"config", "--worktree", "core.fsmonitor", "false"})
		_, _ = run(wt, []string{"config", "--worktree", "core.untrackedCache", "true"})
		_, _ = run(wt, []string{"config", "--worktree", "core.longpaths", "true"})
	}
}

func Apply(wt, root, base string, run Runner, opts Options) bool {
	if run == nil {
		return false
	}
	var coneDirs []string
	var patterns []string

	if len(opts.SparseCone) > 0 {
		for _, dir := range opts.SparseCone {
			d := strings.Trim(strings.TrimSpace(dir), "/")
			if d != "" {
				coneDirs = append(coneDirs, d)
			}
		}
	} else if opts.Sparse {
		patterns = ReadIncludePatterns(wt, root)
		if dirs, ok := ExtractConeDirs(patterns); ok {
			coneDirs = dirs
			patterns = nil
		}
	}

	if len(coneDirs) == 0 && len(patterns) == 0 {
		return false
	}

	ConfigureWorktreeDefaults(wt, root, run)

	if len(coneDirs) > 0 {
		if rc, _ := run(wt, []string{"sparse-checkout", "init", "--cone", "--sparse-index"}); rc != 0 {
			if rc2, _ := run(wt, []string{"sparse-checkout", "init", "--cone"}); rc2 != 0 {
				_, _ = run(wt, []string{"sparse-checkout", "disable"})
				return false
			}
		}
		setArgs := append([]string{"sparse-checkout", "set", "--cone"}, coneDirs...)
		if rc, _ := run(wt, setArgs); rc != 0 {
			_, _ = run(wt, []string{"sparse-checkout", "disable"})
			return false
		}
		_, _ = run(wt, []string{"config", "--worktree", "index.sparse", "true"})
	} else {
		if rc, _ := run(wt, []string{"sparse-checkout", "init", "--no-cone"}); rc != 0 {
			_, _ = run(wt, []string{"sparse-checkout", "disable"})
			return false
		}
		setArgs := append([]string{"sparse-checkout", "set", "--no-cone"}, patterns...)
		if rc, _ := run(wt, setArgs); rc != 0 {
			_, _ = run(wt, []string{"sparse-checkout", "disable"})
			return false
		}
	}

	if strings.TrimSpace(base) != "" {
		workers := strconv.Itoa(CheckoutWorkers())
		if rc, _ := run(wt, []string{"-c", "core.longpaths=true", "-c", "core.fsmonitor=false", "-c", "checkout.workers=" + workers, "checkout", "--force", base}); rc != 0 {
			_, _ = run(wt, []string{"sparse-checkout", "disable"})
			return false
		}
	}
	return true
}

func Disable(wt string, run Runner) bool {
	if run == nil {
		return false
	}
	rc, _ := run(wt, []string{"sparse-checkout", "disable"})
	return rc == 0
}

func ApplyIncludePatterns(wt, root string, patterns []string, run Runner) error {
	if run == nil {
		return fmt.Errorf("worktreesparse: nil runner")
	}
	var effective []string
	for _, p := range patterns {
		p = strings.TrimSpace(p)
		if p == "" || strings.HasPrefix(p, "#") {
			continue
		}
		effective = append(effective, p)
	}
	if len(effective) == 0 {
		effective = ReadIncludePatterns(wt, root)
	}
	if len(effective) == 0 {
		return nil
	}
	ConfigureWorktreeDefaults(wt, root, run)
	if coneDirs, ok := ExtractConeDirs(effective); ok {
		if rc, out := run(wt, []string{"sparse-checkout", "init", "--cone", "--sparse-index"}); rc != 0 {
			if rc2, out2 := run(wt, []string{"sparse-checkout", "init", "--cone"}); rc2 != 0 {
				return fmt.Errorf("git sparse-checkout init --cone: rc=%d: %s", rc2, strings.TrimSpace(out2+out))
			}
		}
		setArgs := append([]string{"sparse-checkout", "set", "--cone"}, coneDirs...)
		if rc, out := run(wt, setArgs); rc != 0 {
			return fmt.Errorf("git sparse-checkout set --cone: rc=%d: %s", rc, strings.TrimSpace(out))
		}
		_, _ = run(wt, []string{"config", "--worktree", "index.sparse", "true"})
		return nil
	}
	if rc, out := run(wt, []string{"sparse-checkout", "init", "--no-cone"}); rc != 0 {
		return fmt.Errorf("git sparse-checkout init --no-cone: rc=%d: %s", rc, strings.TrimSpace(out))
	}
	setArgs := append([]string{"sparse-checkout", "set", "--no-cone"}, effective...)
	if rc, out := run(wt, setArgs); rc != 0 {
		return fmt.Errorf("git sparse-checkout set --no-cone: rc=%d: %s", rc, strings.TrimSpace(out))
	}
	return nil
}

func MaterializeDetached(wt, root, ref string, run Runner, opts Options) (sparseApplied bool, err error) {
	if run == nil {
		return false, fmt.Errorf("worktreesparse: nil runner")
	}
	opts = Resolve(root, opts)
	workers := strconv.Itoa(CheckoutWorkers())
	if opts.SparseEnabled() {
		if rc, out := run(root, []string{"-c", "core.longpaths=true", "-c", "core.fsmonitor=false", "worktree", "add", "--detach", "--no-checkout", wt, ref}); rc == 0 {
			if Apply(wt, root, ref, run, opts) {
				return true, nil
			}
			if rc2, out2 := run(wt, []string{"-c", "core.longpaths=true", "-c", "core.fsmonitor=false", "-c", "checkout.workers=" + workers, "checkout", "--force", ref}); rc2 == 0 {
				if rc3, out3 := run(wt, []string{"-c", "core.longpaths=true", "-c", "core.fsmonitor=false", "reset", "--hard", ref}); rc3 == 0 {
					return false, nil
				} else {
					return false, fmt.Errorf("git reset --hard %s: rc=%d: %s", ref, rc3, strings.TrimSpace(out3))
				}
			} else {
				return false, fmt.Errorf("git checkout --force %s: rc=%d: %s", ref, rc2, strings.TrimSpace(out2))
			}
		} else {
			return false, fmt.Errorf("git worktree add --no-checkout %s: rc=%d: %s", ref, rc, strings.TrimSpace(out))
		}
	}
	if rc, out := run(root, []string{"-c", "core.longpaths=true", "-c", "core.fsmonitor=false", "-c", "checkout.workers=" + workers, "worktree", "add", "--detach", wt, ref}); rc != 0 {
		return false, fmt.Errorf("git worktree add %s: rc=%d: %s", ref, rc, strings.TrimSpace(out))
	}
	ConfigureWorktreeDefaults(wt, root, run)
	return false, nil
}
