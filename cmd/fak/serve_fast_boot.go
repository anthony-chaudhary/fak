package main

import (
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

type ServeCUDAFastBootReceipt struct {
	Active              bool
	Backend             string
	ParallelSafetensors bool
	DirectIO            bool
	PinnedRing          bool
	PinnedRingConfig    compute.CUDAPinnedRingConfig
	WeightArena         bool
	OptOutReason        string
}

func isServeCUDABackend(be compute.Backend) bool {
	if be == nil {
		return false
	}
	name := strings.ToLower(strings.TrimSpace(be.Name()))
	return name == "cuda" || strings.HasPrefix(name, "cuda:") || strings.HasPrefix(name, "cuda-") || strings.HasPrefix(name, "cuda_")
}

func serveFastBootEnvDisabled(getenv func(string) string, key string) bool {
	if getenv == nil {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(getenv(key))) {
	case "0", "false", "off", "no":
		return true
	default:
		return false
	}
}

func ApplyServeCUDAFastBoot(sf *serveFlags, rt *serveRuntime) ServeCUDAFastBootReceipt {
	return ApplyServeCUDAFastBootWithEnv(sf, rt, os.Getenv, nil)
}

func ApplyServeCUDAFastBootWithProfile(sf *serveFlags, rt *serveRuntime, prof *fakmodel.StartupProfile) ServeCUDAFastBootReceipt {
	return ApplyServeCUDAFastBootWithEnv(sf, rt, os.Getenv, prof)
}

func ApplyServeCUDAFastBootWithEnv(
	sf *serveFlags,
	rt *serveRuntime,
	getenv func(string) string,
	prof *fakmodel.StartupProfile,
) ServeCUDAFastBootReceipt {
	_ = sf
	if getenv == nil {
		getenv = os.Getenv
	}
	span := prof.StartPhase(fakmodel.StartupPhaseCUDACtxInit)
	defer span.End(0)

	var be compute.Backend
	if rt != nil {
		be = rt.chatBackend
	}
	if !isServeCUDABackend(be) {
		fakmodel.SetDefaultParallelSafetensorsLoad(false, fakmodel.ParallelLoadConfig{})
		name := ""
		if be != nil {
			name = be.Name()
		}
		return ServeCUDAFastBootReceipt{
			Active:       false,
			Backend:      name,
			OptOutReason: "non-cuda-backend",
		}
	}

	if !compute.CUDAFastBootEnabled(getenv) {
		fakmodel.SetDefaultParallelSafetensorsLoad(false, fakmodel.ParallelLoadConfig{})
		compute.SetCUDAPinnedRingEnabled(false)
		compute.SetCUDAWeightArenaEnabled(false)
		rt.addStartupMessage(newServeStartupMessage("serve", "cuda-fast-boot", "info",
			"CUDA fast-boot pipeline disabled via FAK_CUDA_FAST_BOOT"))
		return ServeCUDAFastBootReceipt{
			Active:       false,
			Backend:      be.Name(),
			OptOutReason: "env-disabled",
		}
	}

	parallelEnabled := !serveFastBootEnvDisabled(getenv, "FAK_SAFETENSORS_PARALLEL")
	pcfg := fakmodel.ResolveParallelLoadConfig(getenv)
	fakmodel.SetDefaultParallelSafetensorsLoad(parallelEnabled, pcfg)

	ringEnabled := compute.CUDAPinnedRingEnabled(getenv)
	compute.SetCUDAPinnedRingEnabled(ringEnabled)
	sm := 0
	if smProvider, ok := be.(interface{ SMVersion() int }); ok {
		sm = smProvider.SMVersion()
	}
	ringCfg := compute.ResolveCUDAPinnedRingConfig(sm, getenv)
	if ringEnabled {
		if uploader, ok := be.(compute.PinnedRingUploader); ok {
			if err := uploader.ConfigurePinnedRing(ringCfg); err != nil {
				rt.addStartupMessage(newServeStartupMessage("serve", "cuda-fast-boot", "warn",
					fmt.Sprintf("pinned H2D ring configure fallback: %v", err)))
			}
		}
	}

	arenaEnabled := compute.CUDAWeightArenaEnabled(getenv)
	compute.SetCUDAWeightArenaEnabled(arenaEnabled)

	receipt := ServeCUDAFastBootReceipt{
		Active:              parallelEnabled || ringEnabled || arenaEnabled,
		Backend:             be.Name(),
		ParallelSafetensors: parallelEnabled,
		DirectIO:            parallelEnabled && pcfg.UseDirectIO,
		PinnedRing:          ringEnabled,
		PinnedRingConfig:    ringCfg,
		WeightArena:         arenaEnabled,
	}
	rt.addStartupMessage(newServeStartupMessage("serve", "cuda-fast-boot", "info",
		fmt.Sprintf("backend=%s parallel_safetensors=%v direct_io=%v pinned_ring=%v slots=%d slot_cap_mb=%d streams=%d weight_arena=%v",
			receipt.Backend, receipt.ParallelSafetensors, receipt.DirectIO, receipt.PinnedRing,
			ringCfg.Slots, ringCfg.SlotCapBytes>>20, ringCfg.Streams, receipt.WeightArena)))
	return receipt
}

func StageServeModelWeightsFastBoot(rt *serveRuntime, prof *fakmodel.StartupProfile) (int64, error) {
	return stageServeModelWeightsFastBootWithEnv(rt, os.Getenv, prof)
}

func stageServeModelWeightsFastBootWithEnv(rt *serveRuntime, getenv func(string) string, prof *fakmodel.StartupProfile) (int64, error) {
	if rt == nil || rt.inKernelModel == nil || rt.chatBackend == nil {
		return 0, nil
	}
	if !isServeCUDABackend(rt.chatBackend) || !compute.CUDAFastBootEnabled(getenv) {
		return 0, nil
	}
	t0 := time.Now()
	if _, err := rt.inKernelModel.StageModelWeights(rt.chatBackend, prof); err != nil {
		return 0, err
	}
	dur := time.Since(t0)
	rt.startupPhases = append(rt.startupPhases, gateway.StartupPhase{Name: "cuda-weight-stage", Dur: dur})
	return rt.inKernelModel.ResidentDeviceWeightBytes(rt.chatBackend), nil
}
