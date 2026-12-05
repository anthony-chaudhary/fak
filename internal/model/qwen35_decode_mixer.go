package model

type qwen35DecodeMixerReceipt struct {
	CommandBuffers, Commits, CompletionWaits                    int
	ProjectionDispatches, Quantizers, GDNEncoders               int
	InputUploads, FinalReadbacks                                int
	IntermediateReadbacks, StateH2DTransfers, StateD2HTransfers int
	Encoders                                                    int
	Committed, CompletedWait                                    bool
}

type qwen35MetalDecodeMixer interface {
	Qwen35MetalDecodeMixer(*Session, int, []float32) ([]float32, qwen35DecodeMixerReceipt, bool, error)
}

func (s *Session) tryQwen35MetalDecodeMixer(layer int, xn []float32) ([]float32, qwen35DecodeMixerReceipt, bool, error) {
	if s == nil || s.qwen35HAL == nil || !s.qwen35HAL.decodeAccepted || s.tapActive != nil && s.tapActive.ops || s.qwen35DecodeHandoffMode() == Qwen35DecodeHandoffControl {
		return nil, qwen35DecodeMixerReceipt{}, false, nil
	}
	mixer, ok := s.qwen35HAL.sequenceBackend.(qwen35MetalDecodeMixer)
	if !ok {
		return nil, qwen35DecodeMixerReceipt{}, false, nil
	}
	out, receipt, accepted, err := mixer.Qwen35MetalDecodeMixer(s, layer, xn)
	if !accepted {
		return nil, receipt, false, err
	}
	s.recordQwen35DecodeMixerAccepted()
	if err != nil {
		return nil, receipt, true, s.failQwen35GDNSequence(layer, "resident decode mixer", err)
	}
	return out, receipt, true, nil
}
