package enginekit

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	defaultWatchInterval = 100 * time.Millisecond
	defaultWatchDebounce = 50 * time.Millisecond
)

type WatchConfig struct {
	ComponentID            string
	Plane                  EnginePlane
	SourcePath             string
	PollInterval           time.Duration
	Debounce               time.Duration
	RequireParity          bool
	RollbackOnRegression   bool
	RegressionTolerancePct float64
	ProbePrompts           []string
	Toolchain              string
	BuildCmd               []string
	OnEvent                func(HotReloadReceipt, error)
}

type fileStatSignature struct {
	modTime time.Time
	size    int64
}

func (r *Runner) WatchComponent(ctx context.Context, cfg WatchConfig) error {
	if r == nil {
		return &Error{Code: CodeInvalid, Op: "watch", Err: errors.New("nil runner")}
	}
	if strings.TrimSpace(cfg.ComponentID) == "" {
		return &Error{Code: CodeInvalid, Op: "watch", Err: errors.New("component_id is required")}
	}
	if !isSupportedPlane(cfg.Plane) {
		return &Error{Code: CodeInvalid, Op: "watch", Err: fmt.Errorf("unsupported plane %q", cfg.Plane)}
	}
	src := strings.TrimSpace(cfg.SourcePath)
	if src == "" {
		return &Error{Code: CodeInvalid, Op: "watch", Err: errors.New("source_path is required")}
	}
	absSrc, err := filepath.Abs(src)
	if err != nil {
		return &Error{Code: CodeInvalid, Op: "watch", Err: err}
	}
	interval := cfg.PollInterval
	if interval <= 0 {
		interval = defaultWatchInterval
	}
	debounce := cfg.Debounce
	if debounce <= 0 {
		debounce = defaultWatchDebounce
	}

	lastHash, lastStat, hasLastStat, err := hashSourcePathStat(absSrc, fileStatSignature{}, false)
	if err != nil {
		return &Error{Code: CodeInvalid, Op: "watch", Err: err}
	}

	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
			curHash, nextStat, nextHasStat, err := hashSourcePathStat(absSrc, lastStat, hasLastStat)
			if err != nil || curHash == "" || curHash == lastHash {
				if err == nil && nextHasStat {
					lastStat = nextStat
					hasLastStat = true
				}
				continue
			}
			if debounce > 0 {
				timer := time.NewTimer(debounce)
				select {
				case <-ctx.Done():
					timer.Stop()
					return nil
				case <-timer.C:
				}
				settledHash, settledStat, settledHasStat, settledErr := hashSourcePathStat(absSrc, nextStat, nextHasStat)
				if settledErr == nil && settledHash != "" {
					curHash = settledHash
					nextStat = settledStat
					nextHasStat = settledHasStat
				}
			}
			if curHash == lastHash {
				continue
			}
			lastHash = curHash
			lastStat = nextStat
			hasLastStat = nextHasStat
			receipt, reloadErr := r.HotReload(ctx, HotReloadRequest{
				ComponentID:            cfg.ComponentID,
				Plane:                  cfg.Plane,
				SourcePath:             absSrc,
				ProbePrompts:           cfg.ProbePrompts,
				RequireParity:          cfg.RequireParity,
				RollbackOnRegression:   cfg.RollbackOnRegression,
				RegressionTolerancePct: cfg.RegressionTolerancePct,
				Toolchain:              cfg.Toolchain,
				BuildCmd:               cfg.BuildCmd,
			})
			if cfg.OnEvent != nil {
				cfg.OnEvent(receipt, reloadErr)
			}
		}
	}
}

func hashSourcePathStat(absPath string, prevStat fileStatSignature, hasPrev bool) (string, fileStatSignature, bool, error) {
	info, err := os.Stat(absPath)
	if err != nil {
		return "", fileStatSignature{}, false, err
	}
	if info.IsDir() {
		h, err := hashDirSHA256(absPath)
		return h, fileStatSignature{}, false, err
	}
	curStat := fileStatSignature{modTime: info.ModTime(), size: info.Size()}
	if hasPrev && curStat.modTime.Equal(prevStat.modTime) && curStat.size == prevStat.size {
		return "", curStat, true, nil
	}
	h, err := hashFileSHA256(absPath)
	return h, curStat, err == nil, err
}
