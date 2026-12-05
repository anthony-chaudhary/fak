package gateway

import (
	"time"

	"github.com/anthony-chaudhary/fak/internal/enginestep"
	"github.com/anthony-chaudhary/fak/internal/metrics"
	"github.com/anthony-chaudhary/fak/internal/stepobs"
)

func attachStepObservation() {
	stepobs.Attach()
	enginestep.SetStepObserver(func(_ string, _ int, d time.Duration) {
		stepobs.Default.ObservePlannerStep(stepobs.StepKindStep, d)
	})
	metrics.SetSpanObserver(func(kind metrics.MicroSpanKind, d time.Duration) {
		stepobs.Default.ObserveEngineStep(string(kind), d)
	})
}
