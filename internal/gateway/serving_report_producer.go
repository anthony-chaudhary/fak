package gateway

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

// ServingReportOptions is what the caller must supply that the membership cannot know.
type ServingReportOptions struct {
	Now time.Time

	MaxAge time.Duration

	Covers []modelroute.PlacementZone

	ModelsFor func(WorkerStatus) []string
}

func defaultModelsFor(st WorkerStatus) []string {
	if len(st.Spec.Models) > 0 {
		return st.Spec.Models
	}
	return []string{st.Spec.ID}
}

func servingStateFor(st WorkerStatus) modelroute.ServingState {
	if st.Draining {
		return modelroute.ServingDown
	}
	switch st.Health {
	case HealthHealthy:
		return modelroute.ServingUp
	case HealthUnhealthy:
		return modelroute.ServingDown
	default:
		return modelroute.ServingUnknown
	}
}

func ServingReportFromSnapshot(statuses []WorkerStatus, opts ServingReportOptions) (modelroute.ServingReport, error) {
	var rep modelroute.ServingReport
	if len(statuses) == 0 {
		return rep, nil
	}
	if opts.Now.IsZero() {
		return rep, errors.New("gateway: a serving report needs an as-of stamp; without one nothing can measure its age and it is honored forever")
	}
	if opts.MaxAge <= 0 {
		return rep, errors.New("gateway: a serving report needs a positive MaxAge; a report declaring no freshness bound is honored at any age, so a dead producer would pin the fleet rung open")
	}
	now := opts.Now.Unix()
	modelsFor := opts.ModelsFor
	if modelsFor == nil {
		modelsFor = defaultModelsFor
	}
	rep = modelroute.ServingReport{
		Schema:        modelroute.ServingReportSchema,
		AsOfUnix:      now,
		MaxAgeSeconds: int64(opts.MaxAge / time.Second),
		Covers:        append([]modelroute.PlacementZone(nil), opts.Covers...),
		Models:        make(map[string]modelroute.ServingObservation, len(statuses)),
	}
	if rep.MaxAgeSeconds <= 0 {
		return modelroute.ServingReport{}, fmt.Errorf("gateway: MaxAge %s truncates to zero seconds, which reads as NO freshness bound at all; declare at least one second", opts.MaxAge)
	}
	for _, st := range statuses {
		state := servingStateFor(st)
		for _, model := range modelsFor(st) {
			model = strings.TrimSpace(model)
			if model == "" {
				continue
			}
			if prior, seen := rep.Models[model]; seen && servingWorseOrEqual(prior.State, state) {
				continue
			}
			rep.Models[model] = modelroute.ServingObservation{State: state, ObservedUnix: now}
		}
	}
	if err := rep.Validate(); err != nil {
		return modelroute.ServingReport{}, fmt.Errorf("gateway: produced serving report is invalid: %w", err)
	}
	return rep, nil
}

func servingSeverity(s modelroute.ServingState) int {
	switch s {
	case modelroute.ServingDown:
		return 3
	case modelroute.ServingUnknown:
		return 2
	case modelroute.ServingDegraded:
		return 1
	default:
		return 0
	}
}

func servingWorseOrEqual(a, b modelroute.ServingState) bool {
	return servingSeverity(a) >= servingSeverity(b)
}

func WriteServingReport(path string, rep modelroute.ServingReport) error {
	path = strings.TrimSpace(path)
	if path == "" {
		return errors.New("gateway: no serving report path; set FLEET_STATE_DIR or pass one explicitly")
	}
	if err := rep.Validate(); err != nil {
		return fmt.Errorf("gateway: refusing to publish an invalid serving report: %w", err)
	}
	data, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, filepath.Base(path)+".*.publishing")
	if err != nil {
		return err
	}
	name := tmp.Name()
	if _, err := tmp.Write(append(data, '\n')); err != nil {
		tmp.Close()
		_ = os.Remove(name)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(name)
		return err
	}
	if err := os.Rename(name, path); err != nil {
		_ = os.Remove(name)
		return err
	}
	return nil
}

func DefaultServingReportPath() string {
	if v := strings.TrimSpace(os.Getenv("FLEET_STATE_DIR")); v != "" {
		return filepath.Join(v, "modelroute", "serving.json")
	}
	if v := strings.TrimSpace(os.Getenv("FLEET_REG_DIR")); v != "" {
		return filepath.Join(v, "modelroute", "serving.json")
	}
	if v := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); v != "" {
		cand := filepath.Join(v, "Fleet")
		if fi, err := os.Stat(cand); err == nil && fi.IsDir() {
			return filepath.Join(cand, "modelroute", "serving.json")
		}
	}
	return ""
}
