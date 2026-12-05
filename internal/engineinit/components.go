package engineinit

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func ListComponents(dir string) ([]enginekit.ComponentLock, error) {
	lock, err := readLockfile(dir)
	if err != nil {
		return nil, err
	}
	out := make([]enginekit.ComponentLock, len(lock.Components))
	copy(out, lock.Components)
	return out, nil
}

func PinComponent(dir, id string, mode enginekit.PinMode, value string) (enginekit.Lockfile, error) {
	lock, err := readLockfile(dir)
	if err != nil {
		return enginekit.Lockfile{}, err
	}
	if err := lock.PinComponent(id, mode, value); err != nil {
		return enginekit.Lockfile{}, err
	}
	if err := updateLockSpecDigest(&lock); err != nil {
		return enginekit.Lockfile{}, err
	}
	if err := writeLockfile(dir, lock); err != nil {
		return enginekit.Lockfile{}, err
	}
	return lock, nil
}

func UnpinComponent(dir, id string) (enginekit.Lockfile, error) {
	lock, err := readLockfile(dir)
	if err != nil {
		return enginekit.Lockfile{}, err
	}
	if err := lock.UnpinComponent(id); err != nil {
		return enginekit.Lockfile{}, err
	}
	if err := updateLockSpecDigest(&lock); err != nil {
		return enginekit.Lockfile{}, err
	}
	if err := writeLockfile(dir, lock); err != nil {
		return enginekit.Lockfile{}, err
	}
	return lock, nil
}

func RunComponents(stdout, stderr io.Writer, argv []string) int {
	if len(argv) == 0 {
		fmt.Fprintln(stderr, "usage: fak engine components <list|pin|unpin>")
		return 2
	}
	switch argv[0] {
	case "list":
		fs := flag.NewFlagSet("engine components list", flag.ContinueOnError)
		fs.SetOutput(stderr)
		dir := fs.String("dir", ".", "engine module directory")
		jsonOut := fs.Bool("json", false, "emit JSON")
		if err := fs.Parse(argv[1:]); err != nil {
			return 2
		}
		comps, err := ListComponents(*dir)
		if err != nil {
			fmt.Fprintf(stderr, "fak engine components list: %v\n", err)
			return 1
		}
		if *jsonOut {
			return encodeJSON(stdout, stderr, comps)
		}
		for _, c := range comps {
			fmt.Fprintf(stdout, "%s\t%s\tmode=%s\tresolved=%s\n", c.ID, c.Plane, c.PinMode, c.ResolvedVersion)
		}
		return 0
	case "pin":
		fs := flag.NewFlagSet("engine components pin", flag.ContinueOnError)
		fs.SetOutput(stderr)
		dir := fs.String("dir", ".", "engine module directory")
		id := fs.String("id", "", "component ID")
		mode := fs.String("mode", string(enginekit.PinSemver), "pin mode (follow-root|semver|sha|local)")
		value := fs.String("value", "", "pin version, SHA, or local override path")
		jsonOut := fs.Bool("json", false, "emit JSON")
		if err := fs.Parse(argv[1:]); err != nil {
			return 2
		}
		lock, err := PinComponent(*dir, *id, enginekit.PinMode(*mode), *value)
		if err != nil {
			fmt.Fprintf(stderr, "fak engine components pin: %v\n", err)
			return 1
		}
		if *jsonOut {
			return encodeJSON(stdout, stderr, lock)
		}
		fmt.Fprintf(stdout, "pinned %s (%s=%s) spec_digest=%s\n", *id, *mode, *value, lock.SpecDigest)
		return 0
	case "unpin":
		fs := flag.NewFlagSet("engine components unpin", flag.ContinueOnError)
		fs.SetOutput(stderr)
		dir := fs.String("dir", ".", "engine module directory")
		id := fs.String("id", "", "component ID")
		jsonOut := fs.Bool("json", false, "emit JSON")
		if err := fs.Parse(argv[1:]); err != nil {
			return 2
		}
		lock, err := UnpinComponent(*dir, *id)
		if err != nil {
			fmt.Fprintf(stderr, "fak engine components unpin: %v\n", err)
			return 1
		}
		if *jsonOut {
			return encodeJSON(stdout, stderr, lock)
		}
		fmt.Fprintf(stdout, "unpinned %s spec_digest=%s\n", *id, lock.SpecDigest)
		return 0
	default:
		fmt.Fprintln(stderr, "usage: fak engine components <list|pin|unpin>")
		return 2
	}
}

func readLockfile(dir string) (enginekit.Lockfile, error) {
	if dir == "" {
		return enginekit.Lockfile{}, errors.New("dir is required")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "engine.lock.json"))
	if err != nil {
		return enginekit.Lockfile{}, err
	}
	var lock enginekit.Lockfile
	if err := json.Unmarshal(raw, &lock); err != nil {
		return enginekit.Lockfile{}, err
	}
	return lock, nil
}

func writeLockfile(dir string, lock enginekit.Lockfile) error {
	raw, err := json.MarshalIndent(lock, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	return writeAtomic(filepath.Join(dir, "engine.lock.json"), raw)
}

func updateLockSpecDigest(lock *enginekit.Lockfile) error {
	if lock.Preset != "" {
		module := moduleFromUpgrade(lock.Upgrade)
		if module == "" {
			module = "example.com/engine"
		}
		if eng, err := resolveSeedEngine(lock.Preset, module); err == nil {
			spec := eng.Spec().ApplyComponentLocks(lock.Components)
			digest, err := spec.Digest()
			if err != nil {
				return err
			}
			lock.SpecDigest = digest
			return nil
		}
	}
	digest, err := lock.ComputeDigest()
	if err != nil {
		return err
	}
	lock.SpecDigest = digest
	return nil
}

func moduleFromUpgrade(upgrade []string) string {
	for i := 0; i+1 < len(upgrade); i++ {
		if upgrade[i] == "--module" {
			return upgrade[i+1]
		}
	}
	return ""
}

func encodeJSON(stdout, stderr io.Writer, v any) int {
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		fmt.Fprintf(stderr, "encode json: %v\n", err)
		return 1
	}
	return 0
}
