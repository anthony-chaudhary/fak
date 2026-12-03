package gateway

import (
	"strings"
	"time"
)

func debugModelLoadProfile(p *ModelLoadProfile) *debugModelLoadVars {
	if p == nil {
		return nil
	}
	out := &debugModelLoadVars{
		LoadID:              p.LoadID,
		RecordedUnixMS:      p.RecordedUnixMS,
		Source:              p.Source,
		Mode:                p.Mode,
		TotalSeconds:        p.TotalSeconds,
		Bytes:               p.Bytes,
		Tensors:             p.Tensors,
		Bottleneck:          p.Bottleneck,
		MemoryHeadroomRatio: p.MemoryHeadroomRatio,
		Messages:            append([]StartupMessage(nil), p.Messages...),
	}
	if pc := p.StartupResidency; pc != nil {
		out.StartupResidency = &debugModelLoadResidencyVars{StartupCase: pc.StartupCase, ResidentBytes: pc.ResidentBytes, FileBytes: pc.FileBytes, Files: pc.Files}
	}
	for _, ph := range p.sorted() {
		out.Phases = append(out.Phases, debugModelLoadPhaseVars{
			Phase:   ph.Phase,
			Seconds: ph.Seconds,
			Bytes:   ph.Bytes,
			Tensors: ph.Tensors,
		})
	}
	for _, path := range p.LoadPaths {
		out.LoadPaths = append(out.LoadPaths, debugModelLoadPathVars{
			QuantType:       path.QuantType,
			Class:           modelLoadPathClass(path.Expert),
			ResidentTensors: path.ResidentTensors,
			ResidentBytes:   path.ResidentBytes,
			DequantTensors:  path.DequantTensors,
			DequantBytes:    path.DequantBytes,
		})
	}
	for _, row := range p.MemoryPlan {
		out.MemoryPlan = appendDebugMemoryPlanVar(out.MemoryPlan, row.Class, row.Scope, row.Bytes, row.Detail, row.DType)
	}
	for _, cap := range p.sortedMemoryCapacities() {
		out.MemoryCapacities = appendDebugCapacityVar(out.MemoryCapacities, cap.Scope, cap.TotalBytes, cap.FreeBytes, cap.Known, cap.FreeKnown)
	}
	out.MemoryFit = debugMemoryFitRows(modelLoadMemoryFitRows(p.MemoryPlan, p.MemoryCapacities, p.MemoryHeadroomRatio))
	if p.FitConfirm != nil {
		out.FitConfirm = p.FitConfirm
	}
	out.PlanLedgerDiff = p.PlanLedgerDiff.Clone()
	return out
}

func debugStartupProfile(s startupSnapshot, report string, modelLoad *debugModelLoadVars) debugStartupVars {
	status := "starting"
	if !s.ready.IsZero() {
		status = "ready"
	}
	out := debugStartupVars{
		Status:             status,
		TimeToReadySeconds: s.timeToReady(),
		UnaccountedSeconds: s.unaccountedSeconds(),
		ModelLoad:          modelLoad,
		Messages:           append([]StartupMessage(nil), s.messages...),
	}
	if !s.start.IsZero() {
		out.StartedAt = s.start.UTC().Format(time.RFC3339Nano)
	}
	if !s.ready.IsZero() {
		out.ReadyAt = s.ready.UTC().Format(time.RFC3339Nano)
	}
	for _, ph := range s.phases {
		provenance := ph.Provenance
		if provenance == "" {
			provenance = "measured"
		}
		stage := "gateway-boot"
		if ph.PostReady {
			stage = "post-ready"
		}
		out.Phases = append(out.Phases, debugStartupPhaseVars{
			Name:       ph.Name,
			Seconds:    ph.Dur.Seconds(),
			Provenance: provenance,
			Stage:      stage,
		})
	}
	if modelLoad != nil {
		out.Messages = append(out.Messages, modelLoad.Messages...)
	}
	if strings.TrimSpace(report) != "" {
		out.Messages = append(out.Messages, StartupMessage{
			Source: "guard",
			Kind:   "startup-report",
			Level:  "info",
			Text:   report,
		})
	}
	return out
}

// appendDebugMemoryPlanVar folds one memory-plan demand row (from either the
// request-memory or model-load reporter, which carry structurally identical rows)
// into the shared debug var shape, dropping zero/negative-byte rows. Single source
// of the class/scope/dtype label-mapping the request and model-load paths shared.
func appendDebugMemoryPlanVar(out []debugModelLoadMemoryPlanVars, class, scope string, bytes int64, detail, dtype string) []debugModelLoadMemoryPlanVars {
	if bytes <= 0 {
		return out
	}
	return append(out, debugModelLoadMemoryPlanVars{
		Class:  modelLoadClass(class),
		Scope:  modelLoadScope(scope),
		Bytes:  bytes,
		Detail: detail,
		DType:  modelLoadDType(dtype),
	})
}

// appendDebugCapacityVar folds one memory-capacity row into the shared debug var
// shape. FreeKnown is gated on Known to match the prior inline behavior.
func appendDebugCapacityVar(out []debugModelLoadCapacityVars, scope string, totalBytes, freeBytes int64, known, freeKnown bool) []debugModelLoadCapacityVars {
	return append(out, debugModelLoadCapacityVars{
		Scope:      modelLoadScope(scope),
		TotalBytes: totalBytes,
		FreeBytes:  freeBytes,
		Known:      known,
		FreeKnown:  known && freeKnown,
	})
}

func debugMemoryFitRows(rows []memoryFitRow) []debugMemoryFitVars {
	if len(rows) == 0 {
		return nil
	}
	out := make([]debugMemoryFitVars, 0, len(rows))
	for _, row := range rows {
		out = append(out, debugMemoryFitVars{
			Scope:         row.Scope,
			WantBytes:     row.WantBytes,
			BudgetBytes:   row.BudgetBytes,
			MarginBytes:   row.MarginBytes,
			CapacityKnown: row.CapacityKnown,
			FreeKnown:     row.FreeKnown,
		})
	}
	return out
}
