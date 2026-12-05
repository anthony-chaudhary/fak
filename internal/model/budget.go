package model

import (
	"fmt"
	"math"
	"runtime"
	"strconv"
	"strings"
	"sync"
)

const defaultWorkerBudgetSource = "default(GOMAXPROCS)"

var (
	workerBudgetMu sync.Mutex
	gomaxprocsNow  = func() int { return runtime.GOMAXPROCS(0) }
)

func currentWorkerCount() int {
	workerBudgetMu.Lock()
	defer workerBudgetMu.Unlock()
	if workerBudgetSource == defaultWorkerBudgetSource {
		w := gomaxprocsNow()
		if w < 1 {
			w = 1
		}
		numWorkers = w
	}
	return numWorkers
}

func currentWorkerBudget() (int, string) {
	workerBudgetMu.Lock()
	defer workerBudgetMu.Unlock()
	if workerBudgetSource == defaultWorkerBudgetSource {
		w := gomaxprocsNow()
		if w < 1 {
			w = 1
		}
		numWorkers = w
	}
	return numWorkers, workerBudgetSource
}

func SetWorkerBudget(frac float64) error {
	w, ok := budgetToWorkers(frac, runtime.GOMAXPROCS(0))
	if !ok {
		return fmt.Errorf("budget %v is not a fraction in (0,1] or a percent in (0,100]", frac)
	}
	workerBudgetMu.Lock()
	numWorkers = w
	workerBudgetSource = fmt.Sprintf("-budget=%g", frac)
	workerBudgetMu.Unlock()
	return nil
}

func SetWorkers(n int) error {
	if n < 1 {
		return fmt.Errorf("workers %d must be >= 1", n)
	}
	workerBudgetMu.Lock()
	numWorkers = n
	workerBudgetSource = fmt.Sprintf("-jobs=%d", n)
	workerBudgetMu.Unlock()
	return nil
}

func Q8DecodeWorkers() int {
	workers, source := currentWorkerBudget()
	w, _ := q8DecodeWorkersFor(workers, source, runtime.GOOS, runtime.GOARCH)
	return w
}

func Q8DecodeWorkerBudget() string {
	workers, budgetSource := currentWorkerBudget()
	_, source := q8DecodeWorkersFor(workers, budgetSource, runtime.GOOS, runtime.GOARCH)
	return source
}

func q8DecodeWorkers() int {
	return Q8DecodeWorkers()
}

func Q8DecodeKernel() (kernel string, fused bool) { return q8DecodeKernel() }

func decodeWorkersFor(workers int, source, goos, goarch, label string, amd64Div, amd64Max int) (int, string) {
	if workers < 1 {
		workers = 1
	}
	if source != defaultWorkerBudgetSource {
		return workers, source
	}
	if goos == "darwin" && goarch == "arm64" && workers >= 8 {
		w := (workers + 1) / 2
		if w > 6 {
			w = 6
		}
		if w < 1 {
			w = 1
		}
		return w, defaultWorkerBudgetSource + "; " + label + "_decode=darwin/arm64-half-cap"
	}
	if goarch == "amd64" && workers >= 64 {
		w := workers / amd64Div
		if w > amd64Max {
			w = amd64Max
		}
		if w < 8 {
			w = 8
		}
		return w, defaultWorkerBudgetSource + "; " + label + "_decode=amd64-manycore-cap"
	}
	return workers, source
}

// q8DecodeWorkersFor caps the Q8 batch-1 decode budget: many-core amd64 to workers/8 (<=16).
func q8DecodeWorkersFor(workers int, source, goos, goarch string) (int, string) {
	return decodeWorkersFor(workers, source, goos, goarch, "q8", 8, 16)
}

func Q4KDecodeWorkers() int {
	workers, source := currentWorkerBudget()
	w, _ := q4kDecodeWorkersFor(workers, source, runtime.GOOS, runtime.GOARCH)
	return w
}

func q4kDecodeWorkers() int { return Q4KDecodeWorkers() }

func KQuantDecodeWorkers() int { return Q4KDecodeWorkers() }

func kQuantDecodeWorkers() int { return KQuantDecodeWorkers() }

// Q4KDecodeWorkerBudget reports how Q4KDecodeWorkers was derived (for a bench JSON line).
func Q4KDecodeWorkerBudget() string {
	workers, budgetSource := currentWorkerBudget()
	_, source := q4kDecodeWorkersFor(workers, budgetSource, runtime.GOOS, runtime.GOARCH)
	return source
}

func q4kDecodeWorkersFor(workers int, source, goos, goarch string) (int, string) {
	return decodeWorkersFor(workers, source, goos, goarch, "q4k", 4, 64)
}

func budgetToWorkers(raw float64, cores int) (int, bool) {
	if cores < 1 {
		cores = 1
	}
	frac := raw
	if frac > 1 {
		frac = frac / 100.0 // a value >1 is a percent, same rule as the env form
	}
	if frac <= 0 || frac > 1 {
		return 0, false
	}
	w := int(math.Floor(float64(cores)*frac + 0.5))
	if w < 1 {
		w = 1
	}
	if w > cores {
		w = cores
	}
	return w, true
}

func resolveBudgetWorkers(envWorkers, envBudget string, cores int, notify func(string)) (workers int, source string) {
	if cores < 1 {
		cores = 1
	}

	// 1. FAK_WORKERS — absolute override, unchanged historical behavior.
	if s := strings.TrimSpace(envWorkers); s != "" {
		if n, err := strconv.Atoi(s); err == nil && n >= 1 {
			return n, "FAK_WORKERS=" + s
		}
	}

	// 2. FAK_BUDGET — fractional/percent budget of the machine.
	if s := strings.TrimSpace(envBudget); s != "" {
		if frac, ok := parseBudgetFraction(s); ok {
			w, _ := budgetToWorkers(frac, cores)
			return w, "FAK_BUDGET=" + s
		}
		if notify != nil {
			notify(fmt.Sprintf("FAK_BUDGET=%q is not a fraction in (0,1] or a percent; ignoring (using all %d cores)", s, cores))
		}
	}

	// 3. default — all cores.
	return cores, defaultWorkerBudgetSource
}

func parseBudgetFraction(s string) (float64, bool) {
	s = strings.TrimSpace(s)
	percentSign := strings.HasSuffix(s, "%")
	num := strings.TrimSpace(strings.TrimSuffix(s, "%"))
	v, err := strconv.ParseFloat(num, 64)
	if err != nil {
		return 0, false
	}
	if percentSign || v > 1 {
		v = v / 100.0
	}
	if v <= 0 || v > 1 {
		return 0, false
	}
	return v, true
}
