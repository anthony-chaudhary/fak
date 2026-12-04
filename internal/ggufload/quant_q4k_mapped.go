package ggufload

// This loader keeps eligible packed tensors as read-only mapped views while
// preserving ordinary resident-model semantics. Platforms without mapping
// support fall back to owned storage through the existing reader contract.

import (
	"context"
	"fmt"
	"math"

	"github.com/anthony-chaudhary/fak/internal/model"
)

// MappedQ4KView is a bounded, read-only view over an eligible immutable resident Q4_K
// tensor inside a retained shard mapping. Span starts at shard offset zero and is
// capacity-capped to whole OS pages so native mapped-span consumers can bind the
// page-aligned base and apply Offset; Bytes returns the exact capacity-capped tensor
// slice. The caller must keep the owning WeightSource (or the Model to which its
// lifetime was transferred) open until all consumers finish.
type MappedQ4KView struct {
	Span   []byte
	Offset int
	Length int
}

// Bytes returns the exact capacity-capped tensor payload within Span, or nil when empty.
func (v MappedQ4KView) Bytes() []byte {
	if v.Length <= 0 || v.Offset < 0 || v.Offset > len(v.Span) || v.Length > len(v.Span)-v.Offset {
		return nil
	}
	end := v.Offset + v.Length
	return v.Span[v.Offset:end:end]
}

// TensorMappedQ4K returns a bounded read-only mapped view for an eligible resident Q4_K
// tensor when its shard reader carries a page-aligned mapping whose whole-page prefix
// covers the full payload. Missing, non-Q4_K, or out-of-bounds tensors return an error;
// unmapped platforms, ineligible tensors, or tensors extending into a shard's partial
// final page return (MappedQ4KView{}, info, false, nil) without changing TensorBytes's
// owned-copy contract for other callers.
func (s *WeightSource) TensorMappedQ4K(name string) (MappedQ4KView, TensorInfo, bool, error) {
	if s == nil || s.File == nil {
		return MappedQ4KView{}, TensorInfo{}, false, fmt.Errorf("gguf: nil weight source")
	}
	info, ok := s.Tensor(name)
	if !ok {
		return MappedQ4KView{}, TensorInfo{}, false, fmt.Errorf("gguf: missing tensor %s", name)
	}
	if info.Type != TensorQ4_K {
		return MappedQ4KView{}, info, false, fmt.Errorf("gguf: tensor %s has type %s, want Q4_K", name, info.Type)
	}
	n, err := tensorPayloadBytes(info)
	if err != nil {
		return MappedQ4KView{}, info, false, err
	}
	if n > uint64(math.MaxInt) || n > uint64(math.MaxInt64) {
		return MappedQ4KView{}, info, false, fmt.Errorf("gguf: tensor %s payload is too large", name)
	}
	_, sz, err := s.tensorReader(info)
	if err != nil {
		return MappedQ4KView{}, info, false, err
	}
	if info.FileOffset < 0 || info.FileOffset > math.MaxInt64-int64(n) || info.FileOffset+int64(n) > sz {
		return MappedQ4KView{}, info, false, fmt.Errorf("gguf: tensor %s overruns file", name)
	}
	cfg, err := s.File.Config()
	if err != nil {
		return MappedQ4KView{}, info, false, err
	}
	canon, ok := CanonicalTensorNameArch(info.Name, cfg.ModelType)
	if !ok {
		return MappedQ4KView{}, info, false, nil
	}
	if canon, ok = model.QuantSourceTensorName(cfg, canon); !ok || !model.ResidentQ4KEligible(cfg, canon) || !mappedResidentArchSupported(cfg) {
		return MappedQ4KView{}, info, false, nil
	}
	span, offset, mapped := s.mappedShardSpan(info, sz, int(n))
	if !mapped {
		return MappedQ4KView{}, info, false, nil
	}
	return MappedQ4KView{Span: span, Offset: offset, Length: int(n)}, info, true, nil
}

// LoadModelQ4KMappedResident loads path through the mapped-resident Q4_K path and transfers the
// checkpoint lifetime to the returned model: CloseWeights must be called when serving stops, and
// it unmaps the checkpoint only after dropping the tensor views.
//
// Streamed (WithStreamedDenseQ4K / WithStreamedExperts) and expert-sharded option lists are
// refused: those keep their own bounded entry points and working-set contracts.
func LoadModelQ4KMappedResident(path string, p *LoadProfiler, opts ...Q4KLoadOption) (*model.Model, error) {
	return LoadModelQ4KMappedResidentContext(context.Background(), path, p, opts...)
}

// LoadModelQ4KMappedResidentContext is LoadModelQ4KMappedResident with cooperative cancellation.
// On any error the checkpoint is closed before returning.
func LoadModelQ4KMappedResidentContext(ctx context.Context, path string, p *LoadProfiler, opts ...Q4KLoadOption) (*model.Model, error) {
	return loadModelQ4KMappedResidentContext(ctx, path, p, OpenWeightsMapped, opts...)
}

// mappedResidentArchSupported reports whether the mapped-resident route keeps exactly the
// tensor representations of the historical resident loader. The MLA-MoE layout keeps dense
// k-quants off the raw store (computeQ4KTensorWork's !archUsesMLAMoELayout gate), which the
// descriptor route does not re-check, so those architectures take the owned-copy load.
func mappedResidentArchSupported(cfg model.Config) bool {
	return !archUsesMLAMoELayout(cfg.ModelType)
}

func loadModelQ4KMappedResidentContext(ctx context.Context, path string, p *LoadProfiler, open func(string) (*WeightSource, error), opts ...Q4KLoadOption) (*model.Model, error) {
	return loadModelQ4KMappedResidentWithHostCheck(ctx, path, p, open, nil, opts...)
}

// LoadModelQ4KMappedResidentWithHostCheck admits the actual mapped and owned spans on the source
// that will supply the payloads. The callback runs before materializing any tensor.
func LoadModelQ4KMappedResidentWithHostCheck(path string, p *LoadProfiler, admit func(HostLoadPeak) error, opts ...Q4KLoadOption) (*model.Model, error) {
	if admit == nil {
		return nil, fmt.Errorf("gguf: mapped residency requires a host admission callback")
	}
	return loadModelQ4KMappedResidentWithHostCheck(context.Background(), path, p, OpenWeightsMapped, admit, opts...)
}

func loadModelQ4KMappedResidentWithHostCheck(ctx context.Context, path string, p *LoadProfiler, open func(string) (*WeightSource, error), admit func(HostLoadPeak) error, opts ...Q4KLoadOption) (*model.Model, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if o := probeQ4KLoadOptions(opts); o.streamedExperts || o.streamedDenseQ4K || o.expertShardSet {
		return nil, fmt.Errorf("gguf: mapped-resident Q4_K load is the ordinary unbounded residency; " +
			"streamed or expert-sharded option lists keep their own load entries")
	}
	ws, err := open(path)
	if err != nil {
		return nil, err
	}
	cfg, err := ws.File.Config()
	if err != nil {
		_ = ws.Close()
		return nil, err
	}
	if admit != nil {
		opts = append(append([]Q4KLoadOption(nil), opts...), WithStreamedDenseDeviceResident(nil))
		canMap := mappedResidentArchSupported(cfg)
		peak, err := ws.estimateQ4KHostLoadPeak(func(info TensorInfo, bytes int64) bool {
			if !canMap || bytes <= 0 || bytes > int64(^uint(0)>>1) {
				return false
			}
			_, size, err := ws.tensorReader(info)
			if err != nil {
				return false
			}
			_, _, mapped := ws.mappedShardSpan(info, size, int(bytes))
			return mapped
		}, opts...)
		if err == nil {
			err = admit(peak)
		}
		if err != nil {
			_ = ws.Close()
			return nil, err
		}
	}
	if !mappedResidentArchSupported(cfg) {
		// Same owned-copy residency as LoadModelQ4KProfileOptions, while transferring
		// the checkpoint closer so CloseWeights honours one uniform teardown contract.
		m, err := ws.QuantModelQ4KProfileOptionsContext(ctx, p, opts...)
		if err != nil {
			_ = ws.Close()
			return nil, err
		}
		m.SetWeightCloser(ws)
		return m, nil
	}
	streamed := append(append([]Q4KLoadOption(nil), opts...), WithStreamedDenseQ4K(true))
	m, err := ws.QuantModelQ4KProfileOptionsContext(ctx, p, streamed...)
	if err != nil {
		_ = ws.Close()
		return nil, err
	}
	m.SetWeightCloser(ws)
	if err := m.RetainMappedQ4KResidency(); err != nil {
		if closeErr := m.CloseWeights(); closeErr != nil {
			err = fmt.Errorf("%w; checkpoint close: %v", err, closeErr)
		}
		return nil, err
	}
	return m, nil
}
