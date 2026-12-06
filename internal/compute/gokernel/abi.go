package gokernel

import (
	"errors"
	"fmt"
)

const (
	BlackwellParamBase    uint32 = 0x380
	BlackwellUR4Base      uint32 = 0x358
	PreBlackwellParamBase uint32 = 0x160
	MinBlackwellSM               = 100
	MinSupportedSM               = 80
)

type ParamABI struct {
	Ordinal        uint16
	Name           string
	TypeName       string
	Kind           ParamKind
	CBankIndex     uint16
	RelativeOffset uint32
	Offset         uint32
	Size           uint32
	Align          uint32
}

type ABILayout struct {
	KernelName             string
	SMArch                 int
	ParamBaseOffset        uint32
	UniformParamBaseReg    string
	UniformParamBaseOffset uint32
	Params                 []ParamABI
	ParamSize              uint32
	AlignedParamSize       uint32
	EndOffset              uint32
}

func (l *ABILayout) ParamByName(name string) (ParamABI, bool) {
	if l == nil {
		return ParamABI{}, false
	}
	for _, p := range l.Params {
		if p.Name == name {
			return p, true
		}
	}
	return ParamABI{}, false
}

func ExtractABILayout(k *KernelIR, smArch int) (*ABILayout, error) {
	if k == nil {
		return nil, errors.New("gokernel: nil KernelIR")
	}
	if smArch < MinSupportedSM {
		return nil, fmt.Errorf("gokernel: unsupported smArch %d (minimum supported is sm_%d)", smArch, MinSupportedSM)
	}

	layout := &ABILayout{
		KernelName: k.Name,
		SMArch:     smArch,
	}
	if smArch >= MinBlackwellSM {
		layout.ParamBaseOffset = BlackwellParamBase
		layout.UniformParamBaseReg = "UR4"
		layout.UniformParamBaseOffset = BlackwellUR4Base
	} else {
		layout.ParamBaseOffset = PreBlackwellParamBase
	}

	var rel uint32
	var maxAlign uint32 = 1
	var ordinal uint16

	for _, p := range k.Params {
		if p.Kind == ParamGridCtx {
			continue
		}
		if p.Size == 0 || p.Align == 0 {
			return nil, fmt.Errorf("gokernel: parameter %q has invalid ABI size=%d align=%d", p.Name, p.Size, p.Align)
		}
		rel = alignUp(rel, p.Align)
		if p.Align > maxAlign {
			maxAlign = p.Align
		}
		layout.Params = append(layout.Params, ParamABI{
			Ordinal:        ordinal,
			Name:           p.Name,
			TypeName:       p.TypeName,
			Kind:           p.Kind,
			CBankIndex:     0,
			RelativeOffset: rel,
			Offset:         layout.ParamBaseOffset + rel,
			Size:           p.Size,
			Align:          p.Align,
		})
		rel += p.Size
		ordinal++
	}

	layout.ParamSize = rel
	if rel > 0 {
		layout.AlignedParamSize = alignUp(rel, maxAlign)
	}
	layout.EndOffset = layout.ParamBaseOffset + rel
	return layout, nil
}

func alignUp(v, align uint32) uint32 {
	if align <= 1 {
		return v
	}
	return (v + align - 1) &^ (align - 1)
}
