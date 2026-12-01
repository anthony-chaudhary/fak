package main

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

// serve_pd_ncpumoe.go — the GRADED `--n-cpu-moe` placement on the P/D roles (ds41 ncpumoe), plus
// the host-compute switch both serve shapes apply after a graded load.
//
// The single-worker serve resolves the grade before the load (serveNCPUMoEGraded) and installs it
// on the model. The P/D q4k arm had no such arm: it took the activated-expert ring or the retained
// resident load, so a grade set on a P/D role was silently ignored. This file gives the P/D q4k arm
// the same graded streamed load. Each P/D session then gets the same plan through the cluster's
// session hook, because P/D sessions are minted by the cluster rather than the in-kernel planner.

// serveNCPUMoEHostGEMVEnv opts graded spilled experts into host compute. By default a graded load
// keeps the transient per-pick device upload, which is bit-exact with the device route. "1", "on" or
// "true" selects the packed multithreaded host GEMV (Model.SetHostExpertPackedGEMV), so a spilled
// layer is computed from host RAM, as llama.cpp's --n-cpu-moe does. It is opt-in because its f32
// reduction order differs from the device IQ GEMV: on G4 the France greedy sha diverged from the
// device route, and the climb requires exact greedy parity.
const serveNCPUMoEHostGEMVEnv = "FAK_NCPUMOE_HOST_GEMV"

// errServePDNCPUMoENeedsQ4K refuses a P/D grade without the q4k arm, the only P/D arm that can load
// a streamed checkpoint tier.
var errServePDNCPUMoENeedsQ4K = errors.New("fak serve pd: --n-cpu-moe needs --q4k (the graded spill loads through the resident K-quant arm)")

// serveApplyNCPUMoEPlacement installs a pre-load graded plan on the loaded model and, only when the
// operator opted in, selects the packed host GEMV for the spilled layers. A plan that spills nothing
// leaves the GEMV off: no expert is host-computed.
func serveApplyNCPUMoEPlacement(mm *fakmodel.Model, p fakmodel.ExpertSpillPlacement, getenv func(string) string) {
	if mm == nil {
		return
	}
	mm.SetExpertSpillPlacement(p)
	switch strings.ToLower(strings.TrimSpace(getenv(serveNCPUMoEHostGEMVEnv))) {
	case "1", "on", "true":
	default:
		return
	}
	if p.Fit.SpillLayers > 0 {
		mm.SetHostExpertPackedGEMV(0)
	}
}

// servePDNCPUMoEPreflight refuses a P/D grade the role cannot honor, before the load. The grade has
// already been carried to agent.ExpertSpillEnv by applyServeNCPUMoE.
func servePDNCPUMoEPreflight(q4k bool, getenv func(string) string) error {
	_, set, err := agent.ParseExpertSpillGrade(getenv(agent.ExpertSpillEnv))
	if err != nil || !set {
		return nil
	}
	if !q4k {
		return errServePDNCPUMoENeedsQ4K
	}
	return nil
}

// servePDSessionPlacement returns the per-session half of the graded P/D arm: every session the
// cluster mints gets the same plan the load was sized for, so its ExpertRingBytes equals the tier's
// declared device ring. nil plan returns nil (no hook work).
func servePDSessionPlacement(p *fakmodel.ExpertSpillPlacement) func(*fakmodel.Session) {
	if p == nil {
		return nil
	}
	plan := *p
	return func(sess *fakmodel.Session) { sess.ApplyExpertSpillPlacement(plan) }
}

// loadServePDGradedModel is the P/D q4k arm's graded load. It reports taken=false, with no error, when
// no grade is set, so the caller keeps its ring/resident placement byte-for-byte. With a grade set it
// takes the streamed cpu-offload route the single-worker serve takes: the same streamed decision, the
// same pre-load graded plan and options, the same device and host-scope refusals, then installs the
// plan (and the host GEMV) on the loaded model.
func loadServePDGradedModel(backend compute.Backend, ggufPath string, ctxTokens int, fit *serveFitBudget) (*fakmodel.Model, *fakmodel.ExpertSpillPlacement, bool, error) {
	if _, set, err := agent.ParseExpertSpillGrade(os.Getenv(agent.ExpertSpillEnv)); err != nil || !set {
		return nil, nil, false, nil
	}
	if backend == nil {
		return nil, nil, true, fmt.Errorf("fak serve pd: --%s needs a device backend to size the graded placement against measured device memory", serveNCPUMoEFlag)
	}
	hostFit := serveStreamedHostFit(backend, fit)
	streamed, streamedBound, _, err := serveStreamedCPUOffloadPathNetFit(ggufPath, backend, 1, ctxTokens, hostFit, ggufload.BackendSharesHostRAM(backend))
	if err != nil {
		return nil, nil, true, err
	}
	if !streamed {
		return nil, nil, true, fmt.Errorf("fak serve pd: --%s grades the streamed expert tier, but this checkpoint/backend does not take the streamed cpu-offload arm", serveNCPUMoEFlag)
	}
	plan, gradedOpts, err := serveNCPUMoEGraded(ggufPath, backend, 1, ctxTokens, hostFit, fit)
	if err != nil {
		return nil, nil, true, err
	}
	if plan == nil {
		return nil, nil, false, nil
	}
	ws, err := ggufload.OpenWeights(ggufPath)
	if err != nil {
		return nil, nil, true, err
	}
	artifactQuant := ggufload.ClassifyTensorQuant(ws.File.Tensors)
	if err := ws.Close(); err != nil {
		return nil, nil, true, err
	}
	q4kOpts := serveResidentQ4KLoadOptions(backend, ggufPath, serveArtifactResidentQ4K(backend, artifactQuant), artifactQuant)
	q4kOpts = append(q4kOpts, ggufload.WithStreamedExperts(streamedBound))
	q4kOpts = append(q4kOpts, gradedOpts...)
	memPlan, _, err := fitServeStreamedCPUOffloadPathOnDevice(ggufPath, backend, 1, ctxTokens, hostFit, fit)
	if err != nil {
		return nil, nil, true, err
	}
	if err := compute.RefuseHostScopedPlanIfTooBigForHost(memPlan, serveGGUFHostHeadroom); err != nil {
		return nil, nil, true, err
	}
	devTotal, devFree, devKnown := compute.DeviceMemoryInfo(backend)
	if err := refuseDeviceStagingAgainstReportedAperture(memPlan, hostFit, devTotal, devFree, devKnown); err != nil {
		return nil, nil, true, err
	}
	mm, _, _, _, _, err := loadResidentQ4KDeviceErr(ggufPath, time.Now(), memPlan, backend, nil, q4kOpts...)
	if err != nil {
		return nil, nil, true, err
	}
	serveApplyNCPUMoEPlacement(mm, *plan, os.Getenv)
	fmt.Fprintf(os.Stderr, "fak serve pd: --%s graded placement loaded (host GEMV workers %d)\n", serveNCPUMoEFlag, mm.HostExpertPackedWorkers())
	return mm, plan, true, nil
}
