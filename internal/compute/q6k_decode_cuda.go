//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
	"os"
)

var cudaQ6KDecodeArmCur = CUDAQ6KDecodeF32

func initCUDAQ6KDecodeArm(sm int) {
	arm, err := resolveCUDAQ6KDecodeArm(os.Getenv(CUDAQ6KDecodeEnv), sm)
	if err != nil {
		fmt.Fprintf(os.Stderr, "fak-cuda: %v; Q6_K decode keeps arm=%s\n", err, arm)
	}
	applyCUDAQ6KDecodeArm(arm)
	fmt.Fprintf(os.Stderr, "fak-cuda: q6k decode arm=%s\n", arm)
}

func applyCUDAQ6KDecodeArm(arm CUDAQ6KDecodeArm) {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	C.fcuda_set_q6k_decode_arm(C.int(cudaQ6KDecodeArmCodes[arm]))
	cudaQ6KDecodeArmCur = arm
}

func SetCUDAQ6KDecodeArm(arm CUDAQ6KDecodeArm) error {
	joinDeferredBackends()
	sm := 0
	if cudaDev != nil {
		sm = cudaBackendSM(cudaDev)
	}
	if err := CheckCUDAQ6KDecodeArm(arm, sm); err != nil {
		return err
	}
	applyCUDAQ6KDecodeArm(arm)
	return nil
}

func CUDAQ6KDecodeArmInUse() CUDAQ6KDecodeArm {
	joinDeferredBackends()
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return cudaQ6KDecodeArmCur
}

func (c *cudaBackend) q6kMMVQLaunchesForTest() uint64 {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return uint64(C.fcuda_q6k_mmvq_launch_count())
}

func (c *cudaBackend) cudaQ6KDecodeMMVQArmForTest() bool {
	return CUDAQ6KDecodeArmInUse() == CUDAQ6KDecodeMMVQ
}
