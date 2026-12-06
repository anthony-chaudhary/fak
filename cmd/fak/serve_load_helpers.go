package main

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelengine"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

func newServeLoadProfiler() *ggufload.LoadProfiler {
	p := ggufload.NewLoadProfiler()
	p.AlertWriter = os.Stderr
	return p
}

func serveStreamedHostFit(backend compute.Backend, fit *serveFitBudget) serveFitBudget {
	if backend == nil && fit != nil {
		return *fit
	}
	return serveHostFitBudget()
}

func serveLoadStreamedDenseOptions(hostFit serveFitBudget, armed, streamedOffload bool, streamedExpertBound int64) []ggufload.Q4KLoadOption {
	if !armed || (os.Getenv("FAK_STREAM_Q4K") != "1" && os.Getenv("FAK_METAL_STREAM_Q4K") != "1") {
		return nil
	}
	denseBound := serveStreamedDenseQ4KWorkingSetBound(hostFit)
	if streamedOffload {
		if combined := serveCombinedStreamedDenseResidentBound(hostFit, streamedExpertBound); combined < denseBound {
			denseBound = combined
		}
	}
	return []ggufload.Q4KLoadOption{ggufload.WithStreamedDenseQ4KWorkingSet(denseBound)}
}

func loadServeInKernelModel(modelPath string, backend compute.Backend, cpuOffloadExperts bool, contextBudgetTokens int, expertShard *ggufload.ExpertShard, expertRanks int, fit *serveFitBudget) (inKernelModel *fakmodel.Model, inKernelQ4K bool, loadProfile *gateway.ModelLoadProfile, phase gateway.StartupPhase) {
	return loadServeInKernelModelPlaced(modelPath, backend, cpuOffloadExperts, false, contextBudgetTokens, expertShard, expertRanks, fit)
}

func loadServeInKernelModelPlaced(modelPath string, backend compute.Backend, cpuOffloadExperts, requireDevice bool, contextBudgetTokens int, expertShard *ggufload.ExpertShard, expertRanks int, fit *serveFitBudget) (inKernelModel *fakmodel.Model, inKernelQ4K bool, loadProfile *gateway.ModelLoadProfile, phase gateway.StartupPhase) {
	m, q4k, prof, ph, _, err := loadServeInKernelModelPlacedErr(modelPath, backend, cpuOffloadExperts, requireDevice, contextBudgetTokens, expertShard, expertRanks, fit)
	if serveNoteMTPRetentionFallback(err, os.Getenv) {
		m, q4k, prof, ph, _, err = loadServeInKernelModelPlacedErr(modelPath, backend, cpuOffloadExperts, requireDevice, contextBudgetTokens, expertShard, expertRanks, fit)
	}
	must(err)
	return m, q4k, prof, ph
}

type serveDirLoadArm string

const (
	serveDirArmSafetensors   serveDirLoadArm = "safetensors"
	serveDirArmModelOptNVFP4 serveDirLoadArm = "modelopt-nvfp4"
)

func serveSelectDirLoadArm(dir string) (serveDirLoadArm, error) {
	_, ok, err := fakmodel.ReadModelOptNVFP4Config(dir)
	if err != nil {
		return "", err
	}
	if ok {
		return serveDirArmModelOptNVFP4, nil
	}
	return serveDirArmSafetensors, nil
}

func serveQuantBackendName(backend compute.Backend) string {
	if backend == nil {
		return "metal"
	}
	return "cpu"
}

func serveRefuseUnsupportedQuants(mm *fakmodel.Model, backend compute.Backend) error {
	if mm == nil {
		return nil
	}
	refusal := mm.RefuseUnsupportedQuants(serveQuantBackendName(backend))
	if refusal == nil {
		return nil
	}
	return refusal
}

func loadServeInKernelModelPlacedErr(modelPath string, backend compute.Backend, cpuOffloadExperts, requireDevice bool, contextBudgetTokens int, expertShard *ggufload.ExpertShard, expertRanks int, fit *serveFitBudget) (inKernelModel *fakmodel.Model, inKernelQ4K bool, loadProfile *gateway.ModelLoadProfile, phase gateway.StartupPhase, plan compute.MemoryPlan, err error) {
	if modelPath == "" {
		return nil, false, nil, gateway.StartupPhase{}, nil, nil
	}
	tLoad := time.Now()
	if info, err := os.Stat(modelPath); err == nil && info.IsDir() {
		return loadServeDirModelPlacedErr(modelPath, backend, tLoad)
	}
	ggufPath := modelPath
	if serveIsInkling2GGUF(ggufPath) {
		err := serveRefuseInkling2LoopGeneric(backend)
		fmt.Fprintln(os.Stderr, "fak serve:", err)
		return nil, false, nil, gateway.StartupPhase{}, nil, err
	}
	artifactSource, err := ggufload.OpenWeights(ggufPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "fak serve: GGUF quant inventory:", err)
		return nil, false, nil, gateway.StartupPhase{}, nil, err
	}
	artifactQuant := ggufload.ClassifyTensorQuant(artifactSource.File.Tensors)
	hostQ3Fallback := !cpuOffloadExperts && serveV41CUDAHostQ3Fallback(artifactSource, backend)
	if err := serveAdmitManifestPreflight(ggufPath, artifactSource.File); err != nil {
		_ = artifactSource.Close()
		fmt.Fprintln(os.Stderr, "fak serve: GGUF manifest preflight:", err)
		return nil, false, nil, gateway.StartupPhase{}, nil, err
	}
	if err := artifactSource.Close(); err != nil {
		fmt.Fprintln(os.Stderr, "fak serve: GGUF quant inventory close:", err)
		return nil, false, nil, gateway.StartupPhase{}, nil, err
	}
	residentQ4K := serveArtifactResidentQ4K(backend, artifactQuant)
	cpuOffloadArm, err := serveLoadCPUOffloadArm(ggufPath, cpuOffloadExperts)
	if err != nil {
		return nil, false, nil, gateway.StartupPhase{}, nil, err
	}
	var loadMessages []gateway.StartupMessage
	q4kOpts := serveResidentQ4KLoadOptions(backend, ggufPath, residentQ4K, artifactQuant)
	if expertShard != nil {
		q4kOpts = append(q4kOpts, ggufload.WithExpertShard(expertShard.Lo, expertShard.Hi))
		if err := serveShardSeamRefusal(backend, cpuOffloadExperts, cpuOffloadArm, serveShardSeamEnvQ4K() && artifactQuant.Q4KResident); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
	}
	residentRanks := 1
	if expertShard != nil && expertRanks > 1 {
		residentRanks = expertRanks
	}
	hostFit := serveStreamedHostFit(backend, fit)
	streamedOffload := false
	var streamedBound int64
	denseFit := hostFit
	if cpuOffloadArm && expertShard == nil {
		streamedOffload, streamedBound, denseFit, err = serveStreamedCPUOffloadPathNetFit(ggufPath, backend, residentRanks, contextBudgetTokens, hostFit, ggufload.BackendSharesHostRAM(backend))
		if err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		if streamedOffload {
			q4kOpts = append(q4kOpts, ggufload.WithStreamedExperts(streamedBound))
		}
	}
	var gradedPlan *fakmodel.ExpertSpillPlacement
	if streamedOffload && backend != nil {
		var gradedOpts []ggufload.Q4KLoadOption
		gradedPlan, gradedOpts, err = serveNCPUMoEGraded(ggufPath, backend, residentRanks, contextBudgetTokens, hostFit, fit)
		if err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		q4kOpts = append(q4kOpts, gradedOpts...)
	}
	if opts := serveLoadStreamedDenseOptions(denseFit, residentQ4K || (cpuOffloadExperts && cpuOffloadArm), streamedOffload, streamedBound); len(opts) > 0 && gradedPlan == nil {
		q4kOpts = append(q4kOpts, opts...)
	} // #1062 pre-launch load-path check: warn (don't refuse) before a large GGUF load when the
	if w := compute.WarnSlowLoadPath(compute.ProbeLoadPath(ggufPath)); w != "" {
		loadMessages = append(loadMessages, serveStartupMessage("slow-load-path", "warning", w))
	}
	switch {
	case backend == nil && cpuOffloadExperts && cpuOffloadArm:
		if err := reportDroppedExpertRing("device-less --cpu-offload-experts host", os.Getenv); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		loadMessages = append(loadMessages, serveQuantProvenance(artifactQuant, true))
		if streamedOffload {
			if err := fitServeStreamedCPUOffloadPathOnHost(ggufPath, residentRanks, contextBudgetTokens, hostFit); err != nil {
				return nil, false, nil, gateway.StartupPhase{}, nil, err
			}
			loadMessages = append(loadMessages, serveStartupMessage("serving-expert-residency", "info", fmt.Sprintf("routed-expert set exceeds host RAM; streaming the checkpoint with a bounded resident working set (%s) and faulting the remaining strides from the staged shards on demand", bytesText(uint64(max(streamedBound, 0))))))
		} else if err := fitServeGGUFPathOnHostForArm(ggufPath, serveLoadArmCPUOffloadExperts, contextBudgetTokens, fit); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		loadMessages = append(loadMessages, serveStartupMessage("load-mode", "info", "GGUF host load -> direct-resident K-quant on the host (no device backend registered; dense + routed experts host-resident, raw super-blocks, dequant fused into the GEMM tile, no f32/Q8 round-trip; --cpu-offload-experts)"))
		mm, prof, loadNanos, err := loadResidentQ4KProfiledErr(ggufPath, tLoad, q4kOpts...)
		if err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		if err := serveRefuseUnsupportedQuants(mm, compute.Default()); err != nil { // #12983 post-load census
			_ = mm.CloseWeights()
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		loadMessages = append(loadMessages, serveStartupMessage("resident-layout", "info", fakmodel.FormatResidentReport(mm.ResidentReport())))
		profile := withServeStartupMessages(toGatewayLoadProfile(prof.Snapshot("gguf-resident-q4k-host", ggufPath, loadNanos)), loadMessages...)
		return mm, true, profile, gateway.StartupPhase{Name: "model-load", Dur: time.Duration(loadNanos)}, nil, nil
	case backend != nil && cpuOffloadExperts && cpuOffloadArm:
		if err := reportDroppedExpertRing("--cpu-offload-experts", os.Getenv); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		return loadServeCPUOffloadDeviceErr(ggufPath, backend, residentRanks, contextBudgetTokens, hostFit, fit, streamedOffload, streamedBound, gradedPlan, artifactQuant, q4kOpts, loadMessages, tLoad)
	case residentQ4K:
		if backend != nil {
			return loadServeDeviceResidentQ4KErr(ggufPath, backend, residentRanks, contextBudgetTokens, requireDevice, expertShard, hostFit, fit, hostQ3Fallback, artifactQuant, q4kOpts, loadMessages, tLoad)
		}
		if err := reportDroppedExpertRing("Apple-Silicon Metal resident-Q4_K", os.Getenv); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		if err := fitServeGGUFPathOnHostForArm(ggufPath, serveLoadArmResidentQ4K, contextBudgetTokens, fit); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		if servePQ2Artifact(artifactQuant) {
			loadMessages = append(loadMessages, serveStartupMessage("load-mode", "info", "GGUF PQ2_0 load -> packed CPU ternary matmul; Metal PQ2 execution is not yet wired"))
		} else {
			loadMessages = append(loadMessages, serveStartupMessage("load-mode", "info", "GGUF Apple-Silicon Metal load -> resident quantized weights in Unified Memory (raw super-blocks, resident decode, ~0.56 B/param vs Q8 ~1 B/param)"))
		}
		mm, prof, loadNanos, err := loadResidentQ4KProfiledErr(ggufPath, tLoad, q4kOpts...)
		if err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		if err := serveRefuseUnsupportedQuants(mm, nil); err != nil { // #12983 post-load census (Metal-native arm)
			_ = mm.CloseWeights()
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		loadMessages = append(loadMessages, serveStartupMessage("resident-layout", "info", fakmodel.FormatResidentReport(mm.ResidentReport())))
		profile := withServeStartupMessages(toGatewayLoadProfile(prof.Snapshot("gguf-resident-q4k", ggufPath, loadNanos)), loadMessages...)
		return mm, true, profile, gateway.StartupPhase{Name: "model-load", Dur: time.Duration(loadNanos)}, nil, nil
	case backend != nil:
		if err := reportDroppedExpertRing("mixed-precision/f32 device", os.Getenv); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		return loadServeNonResidentDeviceErr(ggufPath, backend, contextBudgetTokens, fit, artifactQuant, loadMessages, tLoad)
	case (os.Getenv("FAK_Q4K") != "" && os.Getenv("FAK_Q4K") != "0") && artifactQuant.Q4KResident ||
		servePQ2Artifact(artifactQuant) && os.Getenv("FAK_Q4K") != "0":
		if err := reportDroppedExpertRing("pure-CPU FAK_Q4K", os.Getenv); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		if err := fitServeGGUFPathOnHost(ggufPath, false, contextBudgetTokens, fit); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		mm, prof, loadNanos, err := loadResidentQ4KProfiledErr(ggufPath, tLoad, q4kOpts...)
		if err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		if err := serveRefuseUnsupportedQuants(mm, compute.Default()); err != nil { // #12983 post-load census
			_ = mm.CloseWeights()
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		if servePQ2Artifact(artifactQuant) {
			loadMessages = append(loadMessages, serveStartupMessage("load-mode", "info", "GGUF PQ2_0 load -> packed CPU ternary matmul; Metal PQ2 execution is not yet wired"))
		}
		loadMessages = append(loadMessages, serveStartupMessage("resident-layout", "info", fakmodel.FormatResidentReport(mm.ResidentReport())))
		profile := withServeStartupMessages(toGatewayLoadProfile(prof.Snapshot("gguf-resident-q4k", ggufPath, loadNanos)), loadMessages...)
		return mm, true, profile, gateway.StartupPhase{Name: "model-load", Dur: time.Duration(loadNanos)}, nil, nil
	default:
		if err := reportDroppedExpertRing("lean CPU", os.Getenv); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		if err := fitServeGGUFPathOnHost(ggufPath, false, contextBudgetTokens, fit); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		prof := newServeLoadProfiler()
		mm, err := ggufload.LoadModelQuantProfile(ggufPath, prof)
		if err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		if err := serveRefuseUnsupportedQuants(mm, compute.Default()); err != nil { // #12983 post-load census
			_ = mm.CloseWeights()
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		modelengine.Preload(mm)
		loadNanos := time.Since(tLoad).Nanoseconds()
		profile := withServeStartupMessages(toGatewayLoadProfile(prof.Snapshot("gguf-lean-q8", ggufPath, loadNanos)), loadMessages...)
		return mm, false, profile, gateway.StartupPhase{Name: "model-load", Dur: time.Duration(loadNanos)}, nil, nil
	}
}

func loadServeDirModelPlacedErr(modelPath string, backend compute.Backend, tLoad time.Time) (*fakmodel.Model, bool, *gateway.ModelLoadProfile, gateway.StartupPhase, compute.MemoryPlan, error) {
	arm, err := serveSelectDirLoadArm(modelPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "fak serve: directory load arm:", err)
		return nil, false, nil, gateway.StartupPhase{}, nil, err
	}
	var m *fakmodel.Model
	switch arm {
	case serveDirArmModelOptNVFP4:
		m, err = fakmodel.LoadModelOptNVFP4Dir(modelPath, backend)
	default:
		if err := serveAdmitSafetensorsPreflight(modelPath); err != nil {
			fmt.Fprintln(os.Stderr, "fak serve: safetensors manifest preflight:", err)
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		m, err = fakmodel.LoadSafetensorsQuantConfigDir(modelPath)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "fak serve: %s load: %v\n", arm, err)
		return nil, false, nil, gateway.StartupPhase{}, nil, err
	}
	loadDur := time.Since(tLoad)
	profile := &gateway.ModelLoadProfile{
		Source:       modelPath,
		Mode:         string(arm),
		TotalSeconds: loadDur.Seconds(),
		Bottleneck:   string(arm) + "-load",
		Phases:       []gateway.ModelLoadPhase{{Phase: string(arm) + "-load", Seconds: loadDur.Seconds()}},
		Messages: []gateway.StartupMessage{serveStartupMessage("load-complete", "info",
			fmt.Sprintf("model_type=%s layers=%d hidden=%d %s", m.Cfg.ModelType, m.Cfg.NumLayers, m.Cfg.HiddenSize, fakmodel.FormatResidentReport(m.ResidentReport())))},
	}
	return m, false, profile, gateway.StartupPhase{Name: "model-load", Dur: loadDur}, nil, nil
}

func loadServeCPUOffloadDeviceErr(ggufPath string, backend compute.Backend, residentRanks, contextBudgetTokens int, hostFit serveFitBudget, fit *serveFitBudget, streamedOffload bool, streamedBound int64, gradedPlan *fakmodel.ExpertSpillPlacement, artifactQuant ggufload.ArtifactQuant, q4kOpts []ggufload.Q4KLoadOption, loadMessages []gateway.StartupMessage, tLoad time.Time) (*fakmodel.Model, bool, *gateway.ModelLoadProfile, gateway.StartupPhase, compute.MemoryPlan, error) {
	if err := reportDroppedExpertRing("--cpu-offload-experts", os.Getenv); err != nil {
		return nil, false, nil, gateway.StartupPhase{}, nil, err
	}
	loadMessages = append(loadMessages, serveQuantProvenance(artifactQuant, true))
	if !backend.Caps().UploadDtype {
		return nil, false, nil, gateway.StartupPhase{}, nil, fmt.Errorf("fak serve: --cpu-offload-experts requires backend %q to advertise quantized UploadDtype (Q8_0 upload); use a quantized-upload backend or omit --cpu-offload-experts", backend.Name())
	}
	loadMessages = append(loadMessages, serveStartupMessage("load-mode", "info", fmt.Sprintf("GGUF device load -> direct-resident Q4_K on backend %q (raw super-blocks copied to VRAM/host, dequant fused into the GEMM tile, no f32/Q8 round-trip; experts host-resident)", backend.Name())))
	var memPlan compute.MemoryPlan
	var err error
	if streamedOffload {
		memPlan, _, err = fitServeStreamedCPUOffloadPathOnDevice(ggufPath, backend, residentRanks, contextBudgetTokens, hostFit, fit)
		if err != nil {
			return nil, false, nil, gateway.StartupPhase{}, memPlan, err
		}
		loadMessages = append(loadMessages, serveStartupMessage("serving-expert-residency", "info", fmt.Sprintf("routed-expert set exceeds host RAM; streaming the checkpoint with a bounded resident working set (%s) and faulting the remaining strides from the staged shards on demand", bytesText(uint64(max(streamedBound, 0))))))
	} else {
		memPlan, err = fitAndPlanServeGGUFCPUOffloadPathOnDevice(ggufPath, backend, residentRanks, contextBudgetTokens, fit)
		if err != nil {
			return nil, false, nil, gateway.StartupPhase{}, memPlan, err
		}
	}
	if err := compute.RefuseHostScopedPlanIfTooBigForHost(memPlan, serveGGUFHostHeadroom); err != nil {
		return nil, false, nil, gateway.StartupPhase{}, memPlan, err
	}
	devTotal, devFree, devKnown := compute.DeviceMemoryInfo(backend)
	if err := refuseDeviceStagingAgainstReportedAperture(memPlan, hostFit, devTotal, devFree, devKnown); err != nil {
		return nil, false, nil, gateway.StartupPhase{}, memPlan, err
	}
	logBound := streamedBound
	if gradedPlan != nil {
		logBound = gradedPlan.Fit.HostSpillBytes
	}
	logServeDeviceCPUOffloadArmStaging(backend, streamedOffload, logBound, memPlan, hostFit)
	mm, q4k, profile, phase, plan, loadErr := loadResidentQ4KDeviceErr(ggufPath, tLoad, memPlan, backend, loadMessages, q4kOpts...)
	if loadErr == nil && gradedPlan != nil && mm != nil {
		serveApplyNCPUMoEPlacement(mm, *gradedPlan, os.Getenv)
	}
	if loadErr == nil && mm != nil {
		if err := serveInstallMoEStaticPlacement(mm, backend, ggufPath, devFree, devKnown); err != nil {
			_ = mm.CloseWeights()
			return nil, false, nil, gateway.StartupPhase{}, memPlan, err
		}
	}
	return mm, q4k, profile, phase, plan, loadErr
}

func loadServeDeviceResidentQ4KErr(ggufPath string, backend compute.Backend, residentRanks, contextBudgetTokens int, requireDevice bool, expertShard *ggufload.ExpertShard, hostFit serveFitBudget, fit *serveFitBudget, hostQ3Fallback bool, artifactQuant ggufload.ArtifactQuant, q4kOpts []ggufload.Q4KLoadOption, loadMessages []gateway.StartupMessage, tLoad time.Time) (*fakmodel.Model, bool, *gateway.ModelLoadProfile, gateway.StartupPhase, compute.MemoryPlan, error) {
	if serveArtifactNativeKQuant(backend, artifactQuant) {
		loadMessages = append(loadMessages, serveStartupMessage("load-mode", "info", fmt.Sprintf("GGUF device load -> resident %s on backend %q (eligible native packed weights; canonical conversion fallback retained)", artifactQuant.Name, backend.Name())))
	} else if hostQ3Fallback {
		loadMessages = append(loadMessages, serveStartupMessage("load-mode", "info", "GGUF V4.1 packed load on CUDA with bounded host Q3_K fallback (Q3_K CUDA execution unavailable; no whole-slab expansion)"))
	} else if serveArtifactMixedQuantHostFallback(backend, artifactQuant) {
		loadMessages = append(loadMessages, serveStartupMessage("load-mode", "info", fmt.Sprintf("GGUF device load -> resident %s on backend %q (packed Q2_K device-native; dense Q3_K converted to Q8 with charged bytes; routed experts retain raw source bytes)", artifactQuant.Name, backend.Name())))
	} else {
		loadMessages = append(loadMessages, serveStartupMessage("load-mode", "info", fmt.Sprintf("GGUF device load -> resident Q4_K on backend %q (raw super-blocks, dequant-fused GEMM, ~0.56 B/param vs Q8 ~1 B/param)", backend.Name())))
	}
	var memPlan compute.MemoryPlan
	var err error
	if residentRanks > 1 {
		if err := reportDroppedExpertRing("sharded expert-parallel resident-Q4_K", os.Getenv); err != nil {
			return nil, false, nil, gateway.StartupPhase{}, nil, err
		}
		memPlan, err = fitAndPlanServeGGUFExpertParallelPathOnDevice(ggufPath, backend, residentRanks, contextBudgetTokens, fit)
	} else {
		memPlan, err = fitAndPlanServeGGUFPathOnDevice(ggufPath, backend, false, contextBudgetTokens, fit)
		ring, ringed, ringErr := serveActivatedExpertRingPathPlacement(ggufPath, backend, requireDevice && expertShard == nil, err, contextBudgetTokens, fit, os.Getenv, q4kOpts)
		if ringed {
			memPlan = ring.Plan
			q4kOpts = append(q4kOpts, serveActivatedExpertRingLoadOptions(ring)...)
			q4kOpts = append(q4kOpts, serveActivatedExpertRingDenseOption(ggufPath, q4kOpts, hostFit, os.Getenv))
			text := serveActivatedExpertRingPlanText(ring, ggufload.ApplyQ4KLoadOptions(q4kOpts), serveArtifactMixedQuantHostFallback(backend, artifactQuant) && !serveArtifactNativeKQuant(backend, artifactQuant))
			fmt.Fprintln(os.Stderr, "fak serve: activated-expert device ring:", text)
			loadMessages = append(loadMessages, serveStartupMessage("serving-expert-residency", "info", text))
		}
		err = ringErr
		if ringed {
			if err != nil {
				return nil, false, nil, gateway.StartupPhase{}, memPlan, err
			}
			mm, q4k, profile, phase, ringPlan, loadErr := loadResidentQ4KDeviceErr(ggufPath, tLoad, memPlan, backend, loadMessages, q4kOpts...)
			if loadErr != nil {
				return nil, false, nil, gateway.StartupPhase{}, ringPlan, loadErr
			}
			if err := enableServeSharedExpertRing(mm, backend, ring.Sizing, os.Getenv); err != nil {
				fmt.Fprintln(os.Stderr, "fak serve: activated-expert device ring stays request-scoped:", err)
			}
			return mm, q4k, profile, phase, ringPlan, nil
		}
	}
	if err != nil {
		return nil, false, nil, gateway.StartupPhase{}, memPlan, err
	}
	return loadResidentQ4KDeviceErr(ggufPath, tLoad, memPlan, backend, loadMessages, q4kOpts...)
}

func loadServeNonResidentDeviceErr(ggufPath string, backend compute.Backend, contextBudgetTokens int, fit *serveFitBudget, artifactQuant ggufload.ArtifactQuant, loadMessages []gateway.StartupMessage, tLoad time.Time) (*fakmodel.Model, bool, *gateway.ModelLoadProfile, gateway.StartupPhase, compute.MemoryPlan, error) {
	if err := reportDroppedExpertRing("mixed-precision/f32 device", os.Getenv); err != nil {
		return nil, false, nil, gateway.StartupPhase{}, nil, err
	}
	loadMessages = append(loadMessages, serveQuantProvenance(artifactQuant, false))
	if backend.Caps().UploadDtype {
		loadMessages = append(loadMessages, serveStartupMessage("load-mode", "info", fmt.Sprintf("GGUF device load -> mixed precision on backend %q (Q8 resident weights, f32 activations/KV)", backend.Name())))
		memPlan, err := fitAndPlanServeGGUFPathOnDevice(ggufPath, backend, false, contextBudgetTokens, fit)
		if err != nil {
			return nil, false, nil, gateway.StartupPhase{}, memPlan, err
		}
		prof := newServeLoadProfiler()
		mm, err := ggufload.LoadModelQuantProfile(ggufPath, prof)
		if err != nil {
			return nil, false, nil, gateway.StartupPhase{}, memPlan, err
		}
		if err := serveRefuseUnsupportedQuants(mm, backend); err != nil {
			_ = mm.CloseWeights()
			return nil, false, nil, gateway.StartupPhase{}, memPlan, err
		}
		modelengine.Preload(mm)
		loadNanos := time.Since(tLoad).Nanoseconds()
		profile := withServeStartupMessages(withServeGGUFMemoryProfile(toGatewayLoadProfile(prof.Snapshot("gguf-lean-q8-device", ggufPath, loadNanos)), memPlan, backend), loadMessages...)
		return mm, false, profile, gateway.StartupPhase{Name: "model-load", Dur: time.Duration(loadNanos)}, memPlan, nil
	}
	loadMessages = append(loadMessages, serveStartupMessage("load-mode", "info", fmt.Sprintf("GGUF device load -> f32 resident weights on backend %q (backend has no quantized UploadDtype)", backend.Name())))
	memPlan, err := fitAndPlanServeGGUFPathOnDevice(ggufPath, backend, true, contextBudgetTokens, fit)
	if err != nil {
		return nil, false, nil, gateway.StartupPhase{}, memPlan, err
	}
	mm, err := ggufload.LoadModel(ggufPath)
	if err != nil {
		return nil, false, nil, gateway.StartupPhase{}, memPlan, err
	}
	if err := serveRefuseUnsupportedQuants(mm, backend); err != nil {
		return nil, false, nil, gateway.StartupPhase{}, memPlan, err
	}
	modelengine.Preload(mm)
	loadNanos := time.Since(tLoad).Nanoseconds()
	profile := withServeStartupMessages(withServeGGUFMemoryProfile(toGatewayLoadProfile(&ggufload.LoadProfile{
		Mode:       "gguf-f32-device",
		Source:     ggufPath,
		TotalNanos: loadNanos,
		TotalMS:    float64(loadNanos) / 1e6,
		Phases:     []ggufload.LoadPhaseStat{{Phase: "f32-load", Calls: 1, Nanos: loadNanos, MS: float64(loadNanos) / 1e6, TimePct: 100}},
		Bottleneck: "f32-load",
	}), memPlan, backend), loadMessages...)
	return mm, false, profile, gateway.StartupPhase{Name: "model-load", Dur: time.Duration(loadNanos)}, memPlan, nil
}

func loadResidentQ4KProfiled(ggufPath string, tLoad time.Time, opts ...ggufload.Q4KLoadOption) (*fakmodel.Model, *ggufload.LoadProfiler, int64) {
	return loadResidentQ4KProfiledFor(false, ggufPath, tLoad, opts...)
}

func loadResidentQ4KProfiledErr(ggufPath string, tLoad time.Time, opts ...ggufload.Q4KLoadOption) (*fakmodel.Model, *ggufload.LoadProfiler, int64, error) {
	return loadResidentQ4KProfiledForErr(false, ggufPath, tLoad, opts...)
}

func loadResidentQ4KProfiledFor(mapped bool, ggufPath string, tLoad time.Time, opts ...ggufload.Q4KLoadOption) (*fakmodel.Model, *ggufload.LoadProfiler, int64) {
	mm, prof, nanos, err := loadResidentQ4KProfiledForErr(mapped, ggufPath, tLoad, opts...)
	must(err)
	return mm, prof, nanos
}

func loadResidentQ4KProfiledForErr(mapped bool, ggufPath string, tLoad time.Time, opts ...ggufload.Q4KLoadOption) (*fakmodel.Model, *ggufload.LoadProfiler, int64, error) {
	prof := newServeLoadProfiler()
	var mm *fakmodel.Model
	var err error
	effects := ggufload.ApplyQ4KLoadOptions(opts)
	switch {
	case effects.StreamedExperts && effects.StreamedExpertDeviceRing > 0 && effects.StreamedDenseQ4K && !serveGGUFMmapDisabled():
		mm, err = ggufload.LoadModelQ4KStreamedExpertsMapped(ggufPath, prof, effects.StreamedExpertBytes, opts...)
	case effects.StreamedExperts:
		mm, err = ggufload.LoadModelQ4KStreamedExperts(ggufPath, prof, effects.StreamedExpertBytes, opts...)
	case effects.StreamedDenseQ4K || os.Getenv("FAK_STREAM_Q4K") == "1" || os.Getenv("FAK_METAL_STREAM_Q4K") == "1":
		mm, err = ggufload.LoadModelQ4KStreamedDense(ggufPath, prof, opts...)
	case mapped:
		mm, err = ggufload.LoadModelQ4KMappedResident(ggufPath, prof, opts...)
	case serveMappedQ4KResidencyRequested():
		mm, err = ggufload.LoadModelQ4KStreamedDense(ggufPath, prof, opts...)
		if err == nil {
			err = mm.RetainMappedQ4KResidency()
			if err != nil {
				if closeErr := mm.CloseWeights(); closeErr != nil {
					err = fmt.Errorf("%w; checkpoint close: %v", err, closeErr)
				}
			}
		}
	default:
		mm, err = ggufload.LoadModelQ4KProfileOptions(ggufPath, prof, opts...)
	}
	if err != nil {
		return nil, nil, 0, err
	}
	modelengine.PreloadQ4K(mm)
	loadNanos := time.Since(tLoad).Nanoseconds()
	return mm, prof, loadNanos, nil
}

func serveDeviceMappedQ4KResidency(goos string, backend compute.Backend, opts []ggufload.Q4KLoadOption) bool {
	if backend == nil || goos != "linux" || !backend.Caps().DeviceMemory || !backend.Caps().UploadDtype {
		return false
	}
	mmap := strings.ToLower(strings.TrimSpace(os.Getenv("FAK_GGUF_MMAP")))
	switch backend.Name() {
	case "vulkan":
		if mmap == "0" || mmap == "off" || mmap == "false" {
			return false
		}
	case "cuda":
		if mmap != "1" && mmap != "on" && mmap != "true" {
			return false
		}
	default:
		return false
	}
	if os.Getenv("FAK_STREAM_Q4K") == "1" || os.Getenv("FAK_METAL_STREAM_Q4K") == "1" {
		return false
	}
	effects := ggufload.ApplyQ4KLoadOptions(opts)
	return !effects.StreamedExperts && !effects.StreamedDenseQ4K && !effects.ExpertShard
}

func serveGGUFMmapDisabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("FAK_GGUF_MMAP"))) {
	case "0", "off", "false":
		return true
	}
	return false
}

func serveMappedQ4KResidencyRequested() bool {
	if runtime.GOOS != "darwin" {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(os.Getenv("FAK_GGUF_MMAP"))) {
	case "1", "on", "true":
		return true
	default:
		return false
	}
}

func loadResidentQ4KDeviceErr(ggufPath string, tLoad time.Time, memPlan compute.MemoryPlan, backend compute.Backend, messages []gateway.StartupMessage, opts ...ggufload.Q4KLoadOption) (*fakmodel.Model, bool, *gateway.ModelLoadProfile, gateway.StartupPhase, compute.MemoryPlan, error) {
	mapped := serveDeviceMappedQ4KResidency(runtime.GOOS, backend, opts)
	cudaMapped := mapped && backend.Name() == "cuda"
	if cudaMapped {
		cfg, supported := serveQwen35SequencePrefillConfig(backend, ggufPath)
		cudaMapped = supported && !cfg.IsMoE()
		mapped = cudaMapped
	}
	recordAdmission := func(admission gateway.StartupMessage, peak ggufload.HostLoadPeak, peakOK bool) {
		fmt.Fprintln(os.Stderr, "fak serve: host-peak admission:", admission.Text)
		messages = append(messages, admission)
		if peakOK {
			limitMsg := applyServeGoMemoryLimit(planServeGoMemoryLimit(peak, true, 0, false, os.Getenv))
			fmt.Fprintln(os.Stderr, "fak serve: go memory limit:", limitMsg.Text)
			messages = append(messages, limitMsg)
		}
	}
	var mm *fakmodel.Model
	var prof *ggufload.LoadProfiler
	var loadNanos int64
	var err error
	if cudaMapped {
		prof = newServeLoadProfiler()
		mm, err = ggufload.LoadModelQ4KMappedResidentWithHostCheck(ggufPath, prof, func(peak ggufload.HostLoadPeak) error {
			msg, peakOK, err := evaluateServeHostLoadPeak(peak, nil, opts, os.Getenv)
			if err != nil {
				return err
			}
			recordAdmission(msg, peak, peakOK)
			return nil
		}, opts...)
		if err == nil {
			modelengine.PreloadQ4K(mm)
			loadNanos = time.Since(tLoad).Nanoseconds()
		}
	} else {
		admission, peak, peakOK, admissionErr := serveNativeHostLoadPeakAdmissionPeak(ggufPath, mapped, opts, os.Getenv)
		if admissionErr != nil {
			return nil, false, nil, gateway.StartupPhase{}, memPlan, admissionErr
		}
		recordAdmission(admission, peak, peakOK)
		mm, prof, loadNanos, err = loadResidentQ4KProfiledForErr(mapped, ggufPath, tLoad, opts...)
	}
	if err != nil {
		return nil, false, nil, gateway.StartupPhase{}, memPlan, err
	}
	if err := serveRefuseUnsupportedQuants(mm, backend); err != nil { // #12983 post-load census (device arms)
		_ = mm.CloseWeights()
		return nil, false, nil, gateway.StartupPhase{}, memPlan, err
	}
	mm.BindHALLMHeadBackend(backend)
	messages = append(messages, serveStartupMessage("resident-layout", "info", fakmodel.FormatResidentReport(mm.ResidentReport())))
	if text, ok := serveVulkanPostLoadReservations(mm, backend, memPlan); ok {
		fmt.Fprintln(os.Stderr, "fak serve: post-load Vulkan reservations:", text)
		messages = append(messages, serveStartupMessage("post-load-device-reservations", "info", text))
	}
	if text, ok := serveVulkanH2DUpload(backend); ok {
		fmt.Fprintln(os.Stderr, "fak serve: post-load H2D upload:", text)
		messages = append(messages, serveStartupMessage("post-load-h2d-upload", "info", text))
	}
	profile := withServeStartupMessages(withServeGGUFMemoryProfile(toGatewayLoadProfile(prof.Snapshot("gguf-resident-q4k-device", ggufPath, loadNanos)), memPlan, backend), messages...)
	return mm, true, profile, gateway.StartupPhase{Name: "model-load", Dur: time.Duration(loadNanos)}, memPlan, nil
}

func resolveServeTokenizer(tokPath, ggufPath string, sinks ...func(gateway.StartupMessage)) (*tokenizer.Tokenizer, bool) {
	emit := func(message gateway.StartupMessage) {
		for _, sink := range sinks {
			if sink != nil {
				sink(message)
			}
		}
	}
	if tokPath != "" {
		tok, err := loadExplicitServeTokenizer(tokPath)
		must(err)
		modelengine.SetTokenizer(tok)
		return tok, true
	}
	if ggufPath != "" {
		if info, err := os.Stat(ggufPath); err == nil && info.IsDir() {
			tok, err := loadAutomaticServeDirectoryTokenizer(ggufPath)
			if err != nil {
				if errors.Is(err, tokenizer.ErrNativeSPMProfile) {
					must(err)
				}
				emit(serveStartupMessage("tokenizer-fallback", "warning",
					fmt.Sprintf("safetensors directory has no usable tokenizer.json (%v); chat uses the offline mock planner", err)))
				return nil, false
			}
			modelengine.SetTokenizer(tok)
			return tok, true
		}
		if tok, err := embeddedGGUFTokenizer(ggufPath); err == nil {
			modelengine.SetTokenizer(tok)
			return tok, true
		} else {
			emit(serveStartupMessage("tokenizer-fallback", "warning",
				fmt.Sprintf("--gguf has no usable embedded BPE tokenizer (%v); chat uses the offline mock planner; pass --tokenizer <dir|file> for real chat", err)))
		}
	}
	return nil, false
}

func resetOnBudgetHook(enabled bool, freshContextTokens int) gateway.ResetOnBudgetFunc {
	if !enabled {
		return nil
	}
	return resetServedSessionOnBudget(freshContextTokens)
}

func refuseOversubscribedMetalGGUF(path string) error {
	total, _, known := compute.HostSystemMemoryInfo()
	return refuseOversubscribedMetalGGUFForHost(path, total, known)
}

func refuseOversubscribedMetalGGUFForHost(path string, total int64, known bool) error {
	if os.Getenv("FAK_STREAM_Q4K") == "1" || os.Getenv("FAK_METAL_STREAM_Q4K") == "1" {
		return refuseStreamedQ4KMetalCapacity(total, known, os.Getenv("FAK_Q4K_FREE_CPU") == "1")
	}
	ws, err := ggufload.OpenWeights(path)
	if err != nil {
		return err
	}
	defer ws.Close()
	arm := resolveMetalServeLoadArm(ws)
	plan, rawBasis, err := serveMetalGGUFAdmissionWeights(path, ws)
	if err != nil {
		return err
	}
	steady := plan.Total()
	peakBasis := steady
	if arm == serveLoadArmResidentQ4K {
		peakBasis = max(steady, rawBasis)
	}
	peak, refuse := metalServeStartupPeakBytes(arm, peakBasis, total, known)
	if !refuse {
		return nil
	}
	return fmt.Errorf("fak serve: METAL_GGUF_PEAK_TOO_BIG: estimated steady weights %.2f GiB, startup peak %.2f GiB (arm=%s), host has %.2f GiB; native Metal startup would overcommit unified memory before listener readiness; use a larger-memory Mac or a delegated quantized Metal engine", float64(steady)/(1<<30), float64(peak)/(1<<30), arm, float64(total)/(1<<30))
}

func serveMetalGGUFAdmissionWeights(path string, ws *ggufload.WeightSource) (compute.MemoryPlan, int64, error) {
	arm := resolveMetalServeLoadArm(ws)
	plan, err := serveGGUFWeightMemoryPlanForArm(ws, arm, serveQ4KFitOptions(path, ws, nil, arm, serveFitBudget{})...)
	if err != nil {
		return nil, 0, err
	}
	steady := plan.Total()
	if steady <= 0 {
		return nil, 0, fmt.Errorf("empty Metal resident weight plan")
	}
	rawBasis := steady
	if arm == serveLoadArmResidentQ4K {
		payload, err := ws.EstimateLoadBytes()
		if err != nil {
			return nil, 0, err
		}
		rawBasis = payload
	}
	return plan, rawBasis, nil
}

func serveActivatedExpertRingPlanText(ring serveActivatedExpertRing, effects ggufload.Q4KLoadOptionEffects, hostQ3Fallback ...bool) string {
	execution := "no host expert GEMMs"
	if len(hostQ3Fallback) > 0 && hostQ3Fallback[0] {
		execution = "bounded host Q3_K fallback permitted"
	}
	text := fmt.Sprintf("full device plan does not fit; planned dense device charge=%s; planned device expert-ring capacity=%s; device weights staged on demand, actual residency unmeasured; routed experts streamed from checkpoint (%s); ring scope=model (shared by every request); %s",
		bytesText(uint64(max(ring.Fit.DeviceBaseBytes, 0))), bytesText(uint64(max(ring.RingBytes, 0))), execution, ring.Sizing.Text())
	if effects.StreamedDenseBounded {
		text += fmt.Sprintf("; bounded dense HOST working-set ceiling=%s", bytesText(uint64(max(effects.StreamedDenseBytes, 0))))
	} else if effects.StreamedDenseQ4K {
		text += "; dense checkpoint streaming requested without an explicit host working-set ceiling"
	}
	return text
}
