package model

import (
	"errors"
	"fmt"
	"strings"
)

type Glm53StateTensorClass string

const (
	Glm53StateKDALatent Glm53StateTensorClass = "kda_latent_state"
	Glm53StateKDAConv   Glm53StateTensorClass = "kda_conv_state"
)

var allGlm53StateTensorClasses = []Glm53StateTensorClass{Glm53StateKDALatent, Glm53StateKDAConv}

type Glm53ArchStateDescriptor struct {
	// Arch names the architecture family, e.g. "glm5-next".
	Arch string
	// StateTensors lists every extra state tensor class the arch registers.
	StateTensors []Glm53StateTensorClass
}

func (d Glm53ArchStateDescriptor) Declares(c Glm53StateTensorClass) bool {
	for _, s := range d.StateTensors {
		if s == c {
			return true
		}
	}
	return false
}

var Glm53LegacyStateDescriptor = Glm53ArchStateDescriptor{Arch: "glm5"}

var Glm53NextStateDescriptor = Glm53ArchStateDescriptor{
	Arch:         "glm5-next",
	StateTensors: []Glm53StateTensorClass{Glm53StateKDALatent, Glm53StateKDAConv},
}

var ErrGlm53CheckpointUndeclaredState = errors.New("model: glm53 state tensor: checkpoint declares a state tensor the arch descriptor does not register")

var ErrGlm53DescriptorMissingState = errors.New("model: glm53 state tensor: arch descriptor requires a state tensor the checkpoint does not declare")

func ValidateGlm53StateTensorContract(desc Glm53ArchStateDescriptor, checkpoint []Glm53StateTensorClass) error {
	for _, c := range checkpoint {
		if !desc.Declares(c) {
			return fmt.Errorf("%w: %s", ErrGlm53CheckpointUndeclaredState, c)
		}
	}
	for _, c := range desc.StateTensors {
		declared := false
		for _, p := range checkpoint {
			if p == c {
				declared = true
				break
			}
		}
		if !declared {
			return fmt.Errorf("%w: %s", ErrGlm53DescriptorMissingState, c)
		}
	}
	return nil
}

type Glm53LayerStateAllocation struct {
	// Layer is the layer index the allocation was computed for.
	Layer       int
	IsKDA       bool
	TensorBytes map[Glm53StateTensorClass]int64
	// Total is the sum over TensorBytes.
	Total int64
}

func AllocateGlm53LayerState(desc Glm53ArchStateDescriptor, cfg GLM5NextConfig, layer int) Glm53LayerStateAllocation {
	alloc := Glm53LayerStateAllocation{
		Layer:       layer,
		IsKDA:       cfg.IsKDALayer(layer),
		TensorBytes: make(map[Glm53StateTensorClass]int64),
	}
	if !alloc.IsKDA {
		return alloc
	}
	numHeads := cfg.KDANumHeads
	if numHeads <= 0 {
		numHeads = 64
	}
	headDim := cfg.KDAHeadDim
	if headDim <= 0 {
		headDim = 128
	}
	convWindow := cfg.ConvWindowSize
	if convWindow <= 0 {
		convWindow = 4
	}
	if desc.Declares(Glm53StateKDALatent) {
		bytes := int64(numHeads*headDim*headDim) * 4
		alloc.TensorBytes[Glm53StateKDALatent] = bytes
		alloc.Total += bytes
	}
	if desc.Declares(Glm53StateKDAConv) {
		bytes := int64(3*(convWindow-1)*numHeads*headDim) * 4
		alloc.TensorBytes[Glm53StateKDAConv] = bytes
		alloc.Total += bytes
	}
	return alloc
}

func Glm53StateTensorClassesFromManifest(man map[string]tensorMeta) []Glm53StateTensorClass {
	for name := range man {
		if strings.Contains(name, ".linear_attn.") {
			return append([]Glm53StateTensorClass(nil), allGlm53StateTensorClasses...)
		}
	}
	return nil
}
