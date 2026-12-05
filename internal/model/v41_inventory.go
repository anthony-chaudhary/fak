package model

import (
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"
)

var ErrV41Inventory = errors.New("model: invalid DeepSeek V4.1 tensor inventory")

const v41FP8BlockDim = 32

const V41FP8BlockDim = v41FP8BlockDim

const v41KVLoraRank = 512

// V41TensorClass is the closed class of a V4.1 text tensor.
type V41TensorClass string

const (
	V41ClassEmbedding      V41TensorClass = "embedding"
	V41ClassNorm           V41TensorClass = "norm"
	V41ClassAttentionDense V41TensorClass = "attention_dense"
	V41ClassRouter         V41TensorClass = "router"
	V41ClassRouterBias     V41TensorClass = "router_bias"
	V41ClassRoutedExpert   V41TensorClass = "routed_expert"
	V41ClassSharedExpert   V41TensorClass = "shared_expert"
	V41ClassHead           V41TensorClass = "head"
)

type V41TensorRef struct {
	Name         string         `json:"name"`
	Class        V41TensorClass `json:"class"`
	Layer        int            `json:"layer,omitempty"`
	Dtype        string         `json:"dtype"`
	Shape        []int          `json:"shape"`
	LogicalShape []int          `json:"logical_shape"`
	PackedWeight bool           `json:"packed_weight,omitempty"`
	ScaleName    string         `json:"scale_name,omitempty"`
	ScaleDtype   string         `json:"scale_dtype,omitempty"`
	ScaleShape   []int          `json:"scale_shape,omitempty"`
}

// HasScale reports whether the tensor carries a scale sibling.
func (r V41TensorRef) HasScale() bool { return r.ScaleName != "" }

type V41Inventory struct {
	byName map[string]V41TensorRef
	order  []V41TensorRef
	names  []string
	layers int
}

// Len returns the number of weight tensors (scale siblings are not counted).
func (inv *V41Inventory) Len() int {
	if inv == nil {
		return 0
	}
	return len(inv.order)
}

// Layers returns the number of decoder layers the inventory was built for.
func (inv *V41Inventory) Layers() int {
	if inv == nil {
		return 0
	}
	return inv.layers
}

func (inv *V41Inventory) Entries() []V41TensorRef {
	if inv == nil {
		return nil
	}
	return append([]V41TensorRef(nil), inv.order...)
}

func (inv *V41Inventory) Names() []string {
	if inv == nil {
		return nil
	}
	return append([]string(nil), inv.names...)
}

func (inv *V41Inventory) Lookup(name string) (V41TensorRef, bool) {
	if inv == nil {
		return V41TensorRef{}, false
	}
	if ref, ok := inv.byName[name]; ok {
		return ref, true
	}
	for _, ref := range inv.order {
		if ref.ScaleName == name {
			return ref, true
		}
	}
	return V41TensorRef{}, false
}

func (inv *V41Inventory) TotalWeightBytes() (int64, error) {
	if inv == nil {
		return 0, fmt.Errorf("%w: nil inventory", ErrV41Inventory)
	}
	var total int64
	for _, ref := range inv.order {
		n, ok := checkedShapeProduct(ref.Shape...)
		if !ok {
			return 0, fmt.Errorf("%w: %s shape %v overflows", ErrV41Inventory, ref.Name, ref.Shape)
		}
		total += int64(n)
	}
	return total, nil
}

func DeepSeekV41Inventory(c Config) (*V41Inventory, error) {
	if !c.IsDeepSeekV41() || c.DeepSeekV41 == nil {
		return nil, fmt.Errorf("%w: config is not admitted DeepSeek V4.1", ErrV41Inventory)
	}
	if c.NumLayers <= 0 || c.HiddenSize <= 0 || c.NumHeads <= 0 || c.HeadDim <= 0 ||
		c.QLoraRank <= 0 || c.OLoraRank <= 0 || c.OGroups <= 0 ||
		c.MoEIntermediateSize <= 0 || c.NumExperts <= 0 || c.VocabSize <= 0 {
		return nil, fmt.Errorf("%w: incomplete geometry", ErrV41Inventory)
	}
	if c.HiddenSize%2 != 0 || c.HiddenSize%v41FP8BlockDim != 0 {
		return nil, fmt.Errorf("%w: hidden size %d is not a multiple of %d", ErrV41Inventory, c.HiddenSize, v41FP8BlockDim)
	}
	if c.MoEIntermediateSize%2 != 0 || c.MoEIntermediateSize%v41FP8BlockDim != 0 {
		return nil, fmt.Errorf("%w: moe_intermediate_size %d is not a multiple of %d", ErrV41Inventory, c.MoEIntermediateSize, v41FP8BlockDim)
	}
	qHeadDim, ok := checkedShapeProduct(c.NumHeads, c.HeadDim)
	if !ok || qHeadDim <= 0 {
		return nil, fmt.Errorf("%w: num_heads*head_dim overflow", ErrV41Inventory)
	}
	oDim, ok := checkedShapeProduct(c.OLoraRank, c.OGroups)
	if !ok || oDim <= 0 {
		return nil, fmt.Errorf("%w: o_lora_rank*o_groups overflow", ErrV41Inventory)
	}
	if c.NumHeads%c.OGroups != 0 {
		return nil, fmt.Errorf("%w: num_heads %d is not a multiple of o_groups %d", ErrV41Inventory, c.NumHeads, c.OGroups)
	}

	inv := &V41Inventory{byName: map[string]V41TensorRef{}, layers: c.NumLayers}
	add := func(ref V41TensorRef) error {
		if ref.Name == "" {
			return fmt.Errorf("%w: empty tensor name", ErrV41Inventory)
		}
		if _, dup := inv.byName[ref.Name]; dup {
			return fmt.Errorf("%w: duplicate tensor %s", ErrV41Inventory, ref.Name)
		}
		inv.byName[ref.Name] = ref
		inv.order = append(inv.order, ref)
		return nil
	}
	dense := func(name string, class V41TensorClass, layer, o, i int) V41TensorRef {
		return V41TensorRef{
			Name:         name,
			Class:        class,
			Layer:        layer,
			Dtype:        "F8_E4M3",
			Shape:        []int{o, i},
			LogicalShape: []int{o, i},
			ScaleName:    strings.TrimSuffix(name, ".weight") + ".scale",
			ScaleDtype:   "F8_E8M0",
			ScaleShape:   []int{(o-1)/v41FP8BlockDim + 1, (i-1)/v41FP8BlockDim + 1},
		}
	}
	plain := func(name string, class V41TensorClass, dtype string, layer int, shape ...int) V41TensorRef {
		return V41TensorRef{
			Name:         name,
			Class:        class,
			Layer:        layer,
			Dtype:        dtype,
			Shape:        append([]int(nil), shape...),
			LogicalShape: append([]int(nil), shape...),
		}
	}

	if err := add(plain("embed.weight", V41ClassEmbedding, "BF16", 0, c.VocabSize, c.HiddenSize)); err != nil {
		return nil, err
	}
	for layer := 0; layer < c.NumLayers; layer++ {
		prefix := "layers." + strconv.Itoa(layer)
		for _, ref := range []V41TensorRef{
			plain(prefix+".attn_norm.weight", V41ClassNorm, "BF16", layer, c.HiddenSize),
			plain(prefix+".ffn_norm.weight", V41ClassNorm, "BF16", layer, c.HiddenSize),
			dense(prefix+".attn.wq_a.weight", V41ClassAttentionDense, layer, c.QLoraRank, c.HiddenSize),
			dense(prefix+".attn.wq_b.weight", V41ClassAttentionDense, layer, qHeadDim, c.QLoraRank),
			dense(prefix+".attn.wkv.weight", V41ClassAttentionDense, layer, v41KVLoraRank, c.HiddenSize),
			dense(prefix+".attn.wo_a.weight", V41ClassAttentionDense, layer, oDim, qHeadDim/c.OGroups),
			dense(prefix+".attn.wo_b.weight", V41ClassAttentionDense, layer, c.HiddenSize, oDim),
			plain(prefix+".ffn.gate.weight", V41ClassRouter, "BF16", layer, c.NumExperts, c.HiddenSize),
			plain(prefix+".ffn.gate.bias", V41ClassRouterBias, "F32", layer, c.NumExperts),
			dense(prefix+".ffn.shared_experts.w1.weight", V41ClassSharedExpert, layer, c.MoEIntermediateSize, c.HiddenSize),
			dense(prefix+".ffn.shared_experts.w3.weight", V41ClassSharedExpert, layer, c.MoEIntermediateSize, c.HiddenSize),
			dense(prefix+".ffn.shared_experts.w2.weight", V41ClassSharedExpert, layer, c.HiddenSize, c.MoEIntermediateSize),
		} {
			if err := add(ref); err != nil {
				return nil, err
			}
		}
		for expert := 0; expert < c.NumExperts; expert++ {
			stem := prefix + ".ffn.experts." + strconv.Itoa(expert)
			for _, ref := range []V41TensorRef{
				packedExpert(stem+".w1", layer, c.MoEIntermediateSize, c.HiddenSize),
				packedExpert(stem+".w3", layer, c.MoEIntermediateSize, c.HiddenSize),
				packedExpert(stem+".w2", layer, c.HiddenSize, c.MoEIntermediateSize),
			} {
				if err := add(ref); err != nil {
					return nil, err
				}
			}
		}
	}
	if err := add(plain("norm.weight", V41ClassNorm, "BF16", 0, c.HiddenSize)); err != nil {
		return nil, err
	}
	if err := add(plain("head.weight", V41ClassHead, "BF16", 0, c.VocabSize, c.HiddenSize)); err != nil {
		return nil, err
	}

	sort.SliceStable(inv.order, func(i, j int) bool {
		a, b := inv.order[i], inv.order[j]
		if a.Layer != b.Layer {
			return a.Layer < b.Layer
		}
		if a.Class != b.Class {
			return a.Class < b.Class
		}
		return a.Name < b.Name
	})
	inv.names = make([]string, 0, len(inv.order))
	for _, ref := range inv.order {
		inv.names = append(inv.names, ref.Name)
	}
	return inv, nil
}

func packedExpert(name string, layer, o, k int) V41TensorRef {
	return V41TensorRef{
		Name:         name + ".weight",
		Class:        V41ClassRoutedExpert,
		Layer:        layer,
		Dtype:        "I8",
		Shape:        []int{o, k / 2},
		LogicalShape: []int{o, k},
		PackedWeight: true,
		ScaleName:    name + ".scale",
		ScaleDtype:   "F8_E8M0",
		ScaleShape:   []int{o, k / v41FP8BlockDim},
	}
}
