package compute

import "fmt"

type CUDAGridBlock struct {
	GridX  int
	GridY  int
	GridZ  int
	BlockX int
	BlockY int
	BlockZ int
}

type GenericKVIngressLaunchSpec struct {
	HeadDim    int
	KVHeads    int
	QHeads     int
	QuantType  Dtype
	NumExperts int
	TopK       int
	Tokens     int
	Layers     int
}

type GenericMMQPrefillSpec struct {
	HeadDim        int
	KVHeads        int
	QHeads         int
	QuantType      Dtype
	NumExperts     int
	TopK           int
	Tokens         int
	OutDim         int
	InDim          int
	SM             int
	LibraryVersion int
}

type GenericMTPLaunchSpec struct {
	HeadDim     int
	KVHeads     int
	QHeads      int
	QuantType   Dtype
	NumExperts  int
	TopK        int
	BatchSize   int
	DraftTokens int
	VocabSize   int
}

func validateGenericKernelArch(op string, headDim, kvHeads, qHeads int, quantType Dtype, numExperts, topK int) error {
	if headDim <= 0 || headDim%2 != 0 {
		return fmt.Errorf("%s: invalid head_dim %d", op, headDim)
	}
	if kvHeads <= 0 || qHeads <= 0 || qHeads%kvHeads != 0 {
		return fmt.Errorf("%s: invalid head geometry q=%d kv=%d", op, qHeads, kvHeads)
	}
	if quantType.String() == "dtype?" {
		return fmt.Errorf("%s: unsupported quant_type %d", op, quantType)
	}
	if numExperts < 0 || topK < 0 {
		return fmt.Errorf("%s: negative moe config experts=%d topk=%d", op, numExperts, topK)
	}
	if numExperts == 0 && topK != 0 {
		return fmt.Errorf("%s: topk=%d requires num_experts > 0", op, topK)
	}
	if numExperts > 0 && (topK <= 0 || topK > numExperts) {
		return fmt.Errorf("%s: invalid topk=%d for num_experts=%d", op, topK, numExperts)
	}
	return nil
}

func ceilDivPositive(n, d int) int {
	return (n + d - 1) / d
}

func (s GenericKVIngressLaunchSpec) Validate() error {
	if err := validateGenericKernelArch("cuda_generic_kv_ingress", s.HeadDim, s.KVHeads, s.QHeads, s.QuantType, s.NumExperts, s.TopK); err != nil {
		return err
	}
	if s.Tokens <= 0 {
		return fmt.Errorf("cuda_generic_kv_ingress: tokens must be > 0, got %d", s.Tokens)
	}
	if s.Layers <= 0 {
		return fmt.Errorf("cuda_generic_kv_ingress: layers must be > 0, got %d", s.Layers)
	}
	return nil
}

func (s GenericKVIngressLaunchSpec) GridBlock() (CUDAGridBlock, error) {
	if err := s.Validate(); err != nil {
		return CUDAGridBlock{}, err
	}
	blockX := ceilDivPositive(s.HeadDim, 32) * 32
	if blockX > 256 {
		blockX = 256
	}
	return CUDAGridBlock{
		GridX:  s.Tokens,
		GridY:  s.QHeads,
		GridZ:  s.Layers,
		BlockX: blockX,
		BlockY: 1,
		BlockZ: 1,
	}, nil
}

func (s GenericMMQPrefillSpec) Validate() error {
	if err := validateGenericKernelArch("cuda_generic_mmq_prefill", s.HeadDim, s.KVHeads, s.QHeads, s.QuantType, s.NumExperts, s.TopK); err != nil {
		return err
	}
	if s.Tokens <= 0 || s.OutDim <= 0 || s.InDim <= 0 {
		return fmt.Errorf("cuda_generic_mmq_prefill: invalid dims tokens=%d out=%d in=%d", s.Tokens, s.OutDim, s.InDim)
	}
	if s.QuantType == NVFP4 && s.SM > 0 && !NVFP4CUBLASLtEligible(s.SM, s.LibraryVersion) {
		return fmt.Errorf("cuda_generic_mmq_prefill: nvfp4 ineligible for sm=%d lib=%d", s.SM, s.LibraryVersion)
	}
	return nil
}

func (s GenericMMQPrefillSpec) GridBlock() (CUDAGridBlock, error) {
	if err := s.Validate(); err != nil {
		return CUDAGridBlock{}, err
	}
	gridZ := 1
	if s.NumExperts > 0 {
		gridZ = s.TopK
	}
	return CUDAGridBlock{
		GridX:  ceilDivPositive(s.OutDim, 64),
		GridY:  ceilDivPositive(s.Tokens, 32),
		GridZ:  gridZ,
		BlockX: 128,
		BlockY: 1,
		BlockZ: 1,
	}, nil
}

func (s GenericMTPLaunchSpec) Validate() error {
	if err := validateGenericKernelArch("cuda_generic_mtp", s.HeadDim, s.KVHeads, s.QHeads, s.QuantType, s.NumExperts, s.TopK); err != nil {
		return err
	}
	if s.BatchSize <= 0 || s.DraftTokens <= 0 || s.VocabSize <= 0 {
		return fmt.Errorf("cuda_generic_mtp: invalid dims batch=%d draft=%d vocab=%d", s.BatchSize, s.DraftTokens, s.VocabSize)
	}
	return nil
}

func (s GenericMTPLaunchSpec) GridBlock() (CUDAGridBlock, error) {
	if err := s.Validate(); err != nil {
		return CUDAGridBlock{}, err
	}
	return CUDAGridBlock{
		GridX:  ceilDivPositive(s.VocabSize, 256),
		GridY:  s.DraftTokens,
		GridZ:  s.BatchSize,
		BlockX: 256,
		BlockY: 1,
		BlockZ: 1,
	}, nil
}
