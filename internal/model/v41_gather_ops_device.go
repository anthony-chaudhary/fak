package model

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type v41DeviceGatherOps struct {
	owner                     *Session
	indexerKeyBudgetBytes     int64
	indexerKeys               *v41IndexerKeyCache
	indexerKeyCall            *v41IndexerKeyCall // synchronous score invocation only
	inverseOutput             v41InverseOutputRoPEFunc
	indexSelect               v41IndexSelectFunc
	indexRoPE                 v41IndexRoPEFunc
	embedGather               v41EmbeddingGatherFunc
	compressedPublicationRoPE v41CompressedPublicationRoPEFunc
	engramGate                v41EngramGateFunc
	compressorPool            v41CompressorPoolFunc
	compressorRing            *v41CompressorRing
	bf16Publish               *v41BF16PublicationBinding
	indexWeightScale          v41IndexWeightScaleFunc
}

const v41IndexerKeyHeadroom = 0.5

func (s *Session) v41IndexerKeyAdmissionBytes() int64 {
	if s == nil || s.Backend == nil {
		return 0
	}
	rows, ok := s.Backend.(compute.V41RowLogBackend)
	if !ok || !rows.V41RowLogAvailable() {
		return 0
	}
	_, free, known := compute.DeviceMemoryInfo(s.Backend)
	if !known || free <= 0 {
		return 0
	}
	return compute.BudgetAfterHeadroom(free, v41IndexerKeyHeadroom)
}

func (s *Session) v41DeviceGatherOpsFunc() *v41DeviceGatherOps {
	if s == nil {
		return nil
	}
	ops := &v41DeviceGatherOps{owner: s, indexerKeyBudgetBytes: s.v41IndexerKeyAdmissionBytes(), inverseOutput: s.v41InverseOutputRoPEFunc(), indexSelect: s.v41IndexSelectFunc(), embedGather: s.v41EmbeddingGatherFunc(), indexRoPE: s.v41IndexRoPEFunc(), compressedPublicationRoPE: s.v41CompressedPublicationRoPEFunc(), engramGate: s.v41EngramGateFunc(), compressorPool: s.v41CompressorPoolFunc()}
	ops.bf16Publish = s.v41BindBF16Publication()
	ops.indexWeightScale = s.v41IndexWeightScaleFunc()
	ops.compressorRing = s.v41CompressorRingBinding()
	return ops
}

func (o *v41DeviceGatherOps) bf16PublishFunc() v41BF16BoundaryFunc {
	if o == nil {
		return nil
	}
	publish := o.bf16Publish.publicationFunc()
	if publish == nil && o.owner.v41DeviceOnlyPolicy() {
		return func(layer int, _ string, _ []float32) ([]float32, error) {
			return nil, o.owner.v41DeviceOnlyMissingOp(layer, "bf16-boundary")
		}
	}
	return publish
}

func (o *v41DeviceGatherOps) setBF16Publication(publish v41BF16BoundaryFunc) {
	o.bf16Publish = o.bf16Publish.withPublication(publish)
}

func (o *v41DeviceGatherOps) indexWeightScaleFunc() v41IndexWeightScaleFunc {
	if o == nil {
		return nil
	}
	if o.indexWeightScale == nil && o.owner.v41DeviceOnlyPolicy() {
		return func(layer int, _ []float32, _ float32) ([]float32, error) {
			return nil, o.owner.v41DeviceOnlyMissingOp(layer, "indexer-weight-scale")
		}
	}
	return o.indexWeightScale
}

func (o *v41DeviceGatherOps) inverseOutputFunc() v41InverseOutputRoPEFunc {
	if o == nil {
		return nil
	}
	if o.inverseOutput == nil && o.owner.v41DeviceOnlyPolicy() {
		return func(layer int, _, _, _ []float32, _, _, _ int) ([]float32, error) {
			return nil, o.owner.v41DeviceOnlyMissingOp(layer, "attention-output-rotation")
		}
	}
	return o.inverseOutput
}

func (o *v41DeviceGatherOps) indexSelectFunc() v41IndexSelectFunc {
	if o == nil {
		return nil
	}
	if o.indexSelect == nil && o.owner.v41DeviceOnlyPolicy() {
		return func(layer int, _ []float32, _, _, _ int) ([]int32, error) {
			return nil, o.owner.v41DeviceOnlyMissingOp(layer, "attention-index-list")
		}
	}
	return o.indexSelect
}

func (o *v41DeviceGatherOps) indexRoPEFunc() v41IndexRoPEFunc {
	if o == nil {
		return nil
	}
	if o.indexRoPE == nil && o.owner.v41DeviceOnlyPolicy() {
		return func(layer int, _, _, _ []float32, _, _, _ int) ([]float32, error) {
			return nil, o.owner.v41DeviceOnlyMissingOp(layer, "indexer-query-rope")
		}
	}
	return o.indexRoPE
}

func (o *v41DeviceGatherOps) embeddingGatherFunc() v41EmbeddingGatherFunc {
	if o == nil {
		return nil
	}
	if o.embedGather == nil && o.owner.v41DeviceOnlyPolicy() {
		return func([]int) ([]float32, error) {
			return nil, o.owner.v41DeviceOnlyMissingOp(-1, "embedding-panel")
		}
	}
	return o.embedGather
}

func (s *Session) v41DeviceOnlyPolicy() bool {
	return s != nil && s.executionPolicy == ExecutionPolicyDeviceOnly
}

func (s *Session) v41DeviceOnlyMissingOp(layer int, op string) error {
	backend := ""
	if s.Backend != nil {
		backend = s.Backend.Name()
	}
	closed := &BackendForwardOperationError{
		Backend: backend, Forward: ForwardPathKind("deepseek41"), Path: "device-only", Layer: layer,
		Stage: op + ": backend lacks the device operation",
		Cause: fmt.Errorf("%w: %s", errV41DeviceOnlyHostOp, op),
	}
	s.halFailure = closed
	s.closeBackendOwned()
	return closed
}

func (o *v41DeviceGatherOps) compressedPublicationRoPEFunc() v41CompressedPublicationRoPEFunc {
	if o == nil {
		return nil
	}
	if o.compressedPublicationRoPE == nil && o.owner.v41DeviceOnlyPolicy() {
		return func(layer int, _, _, _ []float32, _, _ int) ([]float32, error) {
			return nil, o.owner.v41DeviceOnlyMissingOp(layer, "compressed-publication-rope")
		}
	}
	return o.compressedPublicationRoPE
}

func (o *v41DeviceGatherOps) engramGateFunc() v41EngramGateFunc {
	if o == nil {
		return nil
	}
	if !o.owner.v41DeviceOnlyPolicy() {
		return o.engramGate
	}
	gate := o.engramGate
	return func(layer int, streams *v41DeviceStreams, rows *v41EngramGatheredRows, positions int, geometry v41EngramGeometry, eps float32) (bool, error) {
		if gate == nil {
			return false, o.owner.v41DeviceOnlyMissingOp(layer, "engram-stream-injection")
		}
		handled, err := gate(layer, streams, rows, positions, geometry, eps)
		if err == nil && !handled {
			return false, o.owner.v41DeviceOnlyDeclined(layer, "engram-stream-injection")
		}
		return handled, err
	}
}

func (o *v41DeviceGatherOps) compressorPoolFunc() v41CompressorPoolFunc {
	if o == nil {
		return nil
	}
	if o.compressorPool == nil && o.owner.v41DeviceOnlyPolicy() {
		return func(layer int, _, _ []float32, _, _ int) ([]float32, error) {
			return nil, o.owner.v41DeviceOnlyMissingOp(layer, "compressor-gated-pool")
		}
	}
	return o.compressorPool
}
