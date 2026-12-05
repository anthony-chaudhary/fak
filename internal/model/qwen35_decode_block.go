package model

import "os"

type qwen35DecodeBlockReceipt struct {
	CommandBuffers, Commits, CompletionWaits                    int
	ProjectionDispatches, MixerProjectionDispatches             int
	MLPProjectionDispatches, Quantizers, GDNEncoders            int
	RMSNormEncoders, ResidualAddEncoders, SwiGLUEncoders        int
	InputUploads, ConstantUploads, FinalReadbacks               int
	IntermediateReadbacks, StateH2DTransfers, StateD2HTransfers int
	Encoders                                                    int
	Committed, CompletedWait                                    bool
}

type qwen35MetalDecodeBlock interface {
	Qwen35MetalDecodeBlock(*Session, int, []float32) ([]float32, qwen35DecodeBlockReceipt, bool, error)
}

func (s *Session) tryQwen35MetalDecodeBlock(layer int, x []float32) ([]float32, qwen35DecodeBlockReceipt, bool, error) {
	if s == nil || s.qwen35HAL == nil || !s.qwen35HAL.decodeAccepted || s.tapActive != nil && s.tapActive.ops || s.qwen35DecodeHandoffMode() != Qwen35DecodeHandoffAuto {
		return nil, qwen35DecodeBlockReceipt{}, false, nil
	}
	block, ok := s.qwen35HAL.sequenceBackend.(qwen35MetalDecodeBlock)
	if !ok {
		return nil, qwen35DecodeBlockReceipt{}, false, nil
	}
	out, receipt, accepted, err := block.Qwen35MetalDecodeBlock(s, layer, x)
	if !accepted {
		return nil, receipt, false, err
	}
	s.recordQwen35DecodeBlockAccepted()
	if err != nil {
		return nil, receipt, true, s.failQwen35GDNSequence(layer, "resident decode block", err)
	}
	return out, receipt, true, nil
}

type qwen35MetalDecodeTokenizer interface {
	Qwen35MetalDecodeToken(*Session, int) ([]float32, Qwen35MetalForwardSequenceReceipt, bool, error)
}

func (s *Session) tryQwen35MetalDecodeWholeToken(id int) ([]float32, bool, error) {
	if s == nil || s.qwen35HAL == nil || !s.qwen35HAL.decodeAccepted || s.tapActive != nil ||
		s.qwen35DecodeHandoffMode() == Qwen35DecodeHandoffControl {
		return nil, false, nil
	}
	if os.Getenv("FAK_QWEN35_WHOLE_TOKEN_DECODE") == "0" {
		return nil, false, nil
	}
	tok, ok := s.qwen35HAL.sequenceBackend.(qwen35MetalDecodeTokenizer)
	if !ok {
		return nil, false, nil
	}
	hidden, receipt, accepted, err := tok.Qwen35MetalDecodeToken(s, id)
	if !accepted {
		return nil, false, err
	}
	s.recordQwen35DecodeBlockAccepted()
	if err != nil {
		return nil, true, s.failQwen35GDNSequence(-1, "whole-token decode graph", err)
	}
	if s.qwen35HAL != nil {
		s.qwen35HAL.setMetalForwardReceipt(receipt)
	}
	return hidden, true, nil
}
