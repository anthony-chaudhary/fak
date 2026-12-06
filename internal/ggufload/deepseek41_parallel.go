package ggufload

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func OpenDeepSeek41WeightsParallel(path string, cfg ParallelGGUFConfig) (*WeightSource, error) {
	ws, err := OpenWeightsParallel(path, cfg)
	if err != nil {
		return nil, err
	}
	arch, ok := ws.File.String("general.architecture")
	if !ok || !archIsDeepSeek41(canonicalGGUFArch(arch)) {
		_ = ws.Close()
		return nil, fmt.Errorf("gguf: %s architecture %q is not deepseek41", path, arch)
	}
	return ws, nil
}

func StageDeepSeek41BulkWeights(
	ws *WeightSource,
	m *model.Model,
	be compute.Backend,
	names []string,
	stageFn func(info TensorInfo, raw []byte) compute.Tensor,
) ([]compute.Tensor, error) {
	if ws == nil || m == nil || be == nil {
		return nil, fmt.Errorf("gguf: StageDeepSeek41BulkWeights requires non-nil source, model, and backend")
	}
	if len(names) == 0 {
		return nil, nil
	}
	type shardBatch struct {
		pr    *ParallelGGUFReader
		names []string
		dsts  [][]byte
	}
	batches := make(map[*ParallelGGUFReader]*shardBatch)
	var batchOrder []*shardBatch
	infos := make([]TensorInfo, len(names))
	raws := make([][]byte, len(names))
	byteLens := make([]int64, len(names))

	for i, name := range names {
		info, ok := ws.Tensor(name)
		if !ok {
			return nil, fmt.Errorf("gguf: deepseek41 tensor %s missing", name)
		}
		n, err := tensorPayloadBytes(info)
		if err != nil {
			return nil, err
		}
		infos[i] = info
		byteLens[i] = int64(n)
		buf := AllocAlignedBuffer(int(n), directIOBlockAlign)
		raws[i] = buf

		r := ws.r
		if idx, ok := ws.byName[name]; ok && idx < len(ws.readerFor) && ws.readerFor[idx] != nil {
			r = ws.readerFor[idx]
		}
		if pr, ok := r.(*ParallelGGUFReader); ok && pr != nil {
			b, exists := batches[pr]
			if !exists {
				b = &shardBatch{pr: pr}
				batches[pr] = b
				batchOrder = append(batchOrder, b)
			}
			b.names = append(b.names, name)
			b.dsts = append(b.dsts, buf)
		} else {
			raw, _, err := ws.TensorBytes(name)
			if err != nil {
				return nil, err
			}
			raws[i] = raw
		}
	}

	for _, b := range batchOrder {
		if err := b.pr.ReadTensorsInto(b.names, b.dsts); err != nil {
			return nil, err
		}
	}

	specs := make([]model.BulkWeightSpec, len(names))
	for i, info := range infos {
		shape, err := modelShapeFromGGUFDims(info.Name, info.Dims)
		if err != nil {
			return nil, err
		}
		raw := raws[i]
		tinfo := info
		var stage func() compute.Tensor
		if stageFn != nil {
			stage = func() compute.Tensor { return stageFn(tinfo, raw) }
		}
		specs[i] = model.BulkWeightSpec{
			Key:     info.Name,
			ByteLen: byteLens[i],
			Shape:   shape,
			Dtype:   ggufTensorTypeToComputeDtype(info.Type),
			Layout:  compute.RowMajor,
			Stage:   stage,
		}
	}
	return m.StageBulkWeights(be, specs)
}
