package model

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

var (
	ErrV4ExpertSelection = errors.New("invalid v4 expert selection")
	ErrV4ExpertBatchCap  = errors.New("v4 selected expert batch exceeds byte cap")
)

type v4ExpertGroup struct {
	Layer       int
	Expert      int
	TensorNames []string
	Bytes       int64
}

type v4ExpertBatchPlan struct {
	Groups      []v4ExpertGroup
	TensorCount int
	Bytes       int64
}

type v4ExpertBatch struct {
	Plan    v4ExpertBatchPlan
	Tensors []v4ExpertTensor
}

func (s *v4ExpertSource) planV4ExpertBatch(layer int, selected []int, byteCap int64) (v4ExpertBatchPlan, error) {
	if layer < 0 || len(selected) == 0 || byteCap < 0 {
		return v4ExpertBatchPlan{}, fmt.Errorf("%w: layer=%d selected=%d cap=%d", ErrV4ExpertSelection, layer, len(selected), byteCap)
	}
	byExpert := make(map[int][]string)
	for name := range s.entries {
		entryLayer, expert, err := parseV4ExpertIdentity(name)
		if err != nil {
			return v4ExpertBatchPlan{}, err
		}
		if entryLayer == layer {
			byExpert[expert] = append(byExpert[expert], name)
		}
	}

	seen := make(map[int]struct{}, len(selected))
	plan := v4ExpertBatchPlan{Groups: make([]v4ExpertGroup, 0, len(selected))}
	for _, expert := range selected {
		if expert < 0 {
			return v4ExpertBatchPlan{}, fmt.Errorf("%w: negative expert %d", ErrV4ExpertSelection, expert)
		}
		if _, duplicate := seen[expert]; duplicate {
			return v4ExpertBatchPlan{}, fmt.Errorf("%w: duplicate expert %d", ErrV4ExpertSelection, expert)
		}
		seen[expert] = struct{}{}
		names := byExpert[expert]
		if len(names) == 0 {
			return v4ExpertBatchPlan{}, fmt.Errorf("%w: layer %d expert %d missing", ErrV4ExpertSelection, layer, expert)
		}
		slices.Sort(names)
		group := v4ExpertGroup{Layer: layer, Expert: expert, TensorNames: names}
		for _, name := range names {
			entry := s.entries[name]
			start, end, err := safetensorsDataBounds(s.file.dataBase, s.file.size, entry)
			if err != nil {
				return v4ExpertBatchPlan{}, fmt.Errorf("%w: %s: %v", ErrV4ExpertMetadata, name, err)
			}
			group.Bytes += end - start
		}
		plan.TensorCount += len(names)
		plan.Bytes += group.Bytes
		plan.Groups = append(plan.Groups, group)
	}
	if plan.Bytes > byteCap {
		return v4ExpertBatchPlan{}, fmt.Errorf("%w: planned=%d cap=%d", ErrV4ExpertBatchCap, plan.Bytes, byteCap)
	}
	return plan, nil
}

func (s *v4ExpertSource) readV4ExpertBatch(layer int, selected []int, byteCap int64) (v4ExpertBatch, error) {
	plan, err := s.planV4ExpertBatch(layer, selected, byteCap)
	if err != nil {
		return v4ExpertBatch{}, err
	}
	batch := v4ExpertBatch{Plan: plan, Tensors: make([]v4ExpertTensor, 0, plan.TensorCount)}
	for _, group := range plan.Groups {
		for _, name := range group.TensorNames {
			tensor, err := s.read(name)
			if err != nil {
				return v4ExpertBatch{}, err
			}
			batch.Tensors = append(batch.Tensors, tensor)
		}
	}
	return batch, nil
}

func parseV4ExpertIdentity(name string) (layer, expert int, err error) {
	s := strings.TrimPrefix(name, "model.")
	rest, ok := strings.CutPrefix(s, "layers.")
	if !ok {
		return 0, 0, fmt.Errorf("%w: malformed routed-expert name %q", ErrV4ExpertMetadata, name)
	}
	dot := strings.IndexByte(rest, '.')
	if dot <= 0 {
		return 0, 0, fmt.Errorf("%w: malformed routed-expert name %q", ErrV4ExpertMetadata, name)
	}
	layerStr := rest[:dot]
	rest = rest[dot+1:]
	if s2, ok := strings.CutPrefix(rest, "ffn.experts."); ok {
		rest = s2
	} else if s2, ok := strings.CutPrefix(rest, "mlp.experts."); ok {
		rest = s2
	} else {
		return 0, 0, fmt.Errorf("%w: malformed routed-expert name %q", ErrV4ExpertMetadata, name)
	}
	dot = strings.IndexByte(rest, '.')
	if dot <= 0 {
		return 0, 0, fmt.Errorf("%w: malformed routed-expert name %q", ErrV4ExpertMetadata, name)
	}
	expertStr := rest[:dot]
	rest = rest[dot+1:]
	if strings.IndexByte(rest, '.') < 0 {
		return 0, 0, fmt.Errorf("%w: malformed routed-expert name %q", ErrV4ExpertMetadata, name)
	}
	layer, layerErr := strconv.Atoi(layerStr)
	expert, expertErr := strconv.Atoi(expertStr)
	if layerErr != nil || expertErr != nil || layer < 0 || expert < 0 {
		return 0, 0, fmt.Errorf("%w: malformed routed-expert identity %q", ErrV4ExpertMetadata, name)
	}
	return layer, expert, nil
}
