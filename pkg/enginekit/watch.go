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

const defaultWatchInterval = 250 * time.Millisecond

type WatchConfig struct {
	ComponentID            string
	Plane                  EnginePlane
	SourcePath             string
	PollInterval           time.Duration
	RequireParity          bool
	RollbackOnRegression   bool
	RegressionTolerancePct float64
	ProbePrompts           []string
	Toolchain              string
	BuildCmd               []string
	OnEvent                func(HotReloadReceipt, error)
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

	lastHash, err := hashSourcePath(absSrc)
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
			curHash, err := hashSourcePath(absSrc)
			if err != nil || curHash == lastHash {
				continue
			}
			lastHash = curHash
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

func hashSourcePath(absPath string) (string, error) {
	info, err := os.Stat(absPath)
	if err != nil {
		return "", err
	}
	if info.IsDir() {
		return hashDirSHA256(absPath)
	}
	return hashFileSHA256(absPath)
}
