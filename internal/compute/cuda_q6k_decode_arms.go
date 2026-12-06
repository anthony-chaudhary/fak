package compute

import (
	"errors"
	"fmt"
)

type CUDAQ6KDecodeArm string

const (
	CUDAQ6KDecodeF32  CUDAQ6KDecodeArm = "f32"
	CUDAQ6KDecodeMMVQ CUDAQ6KDecodeArm = "mmvq"
)

const CUDAQ6KDecodeEnv = "FAK_CUDA_Q6K_DECODE"

const cudaQ6KMMVQMaxCols = 3

const cudaQ6KMMVQMinSM = 80

var (
	ErrCUDAQ6KDecodeArmUnknown = errors.New("unknown CUDA Q6_K decode arm")
	ErrCUDAQ6KDecodeArmArch    = errors.New("CUDA Q6_K decode arm is not supported on this GPU arch")
)

var cudaQ6KDecodeArmCodes = map[CUDAQ6KDecodeArm]int{
	CUDAQ6KDecodeF32:  0,
	CUDAQ6KDecodeMMVQ: 1,
}

func DefaultCUDAQ6KDecodeArm(sm int) CUDAQ6KDecodeArm {
	if sm >= cudaQ6KMMVQMinSM {
		return CUDAQ6KDecodeMMVQ
	}
	return CUDAQ6KDecodeF32
}

func CheckCUDAQ6KDecodeArm(arm CUDAQ6KDecodeArm, sm int) error {
	if _, ok := cudaQ6KDecodeArmCodes[arm]; !ok {
		return fmt.Errorf("%s=%q: %w", CUDAQ6KDecodeEnv, string(arm), ErrCUDAQ6KDecodeArmUnknown)
	}
	if arm == CUDAQ6KDecodeMMVQ && sm > 0 && sm < cudaQ6KMMVQMinSM {
		return fmt.Errorf("%s=%q on sm_%d: %w", CUDAQ6KDecodeEnv, string(arm), sm, ErrCUDAQ6KDecodeArmArch)
	}
	return nil
}

func resolveCUDAQ6KDecodeArm(s string, sm int) (CUDAQ6KDecodeArm, error) {
	if s == "" {
		return DefaultCUDAQ6KDecodeArm(sm), nil
	}
	arm := CUDAQ6KDecodeArm(s)
	if err := CheckCUDAQ6KDecodeArm(arm, sm); err != nil {
		return CUDAQ6KDecodeF32, err
	}
	return arm, nil
}

func cudaQ6KDecodeMMVQEligible(arm CUDAQ6KDecodeArm, dt Dtype, p int, qualificationSelected bool) bool {
	return arm == CUDAQ6KDecodeMMVQ && dt == Q6_K && p >= 1 && p <= cudaQ6KMMVQMaxCols && !qualificationSelected
}
