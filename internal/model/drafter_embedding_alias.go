package model

import (
	"errors"
	"fmt"
	"sync/atomic"
)

type EmbeddingTableIdentity struct {
	Name   string
	Vocab  int
	Hidden int
	Dtype  string
}

type EmbeddingTable struct {
	identity EmbeddingTableIdentity
	data     []float32
}

// Identity returns the table's declared identity.
func (t *EmbeddingTable) Identity() EmbeddingTableIdentity {
	if t == nil {
		return EmbeddingTableIdentity{}
	}
	return t.identity
}

func (t *EmbeddingTable) Data() []float32 {
	if t == nil {
		return nil
	}
	return t.data
}

func (t *EmbeddingTable) Aliases(other *EmbeddingTable) bool {
	if t == nil || other == nil || len(t.data) == 0 || len(other.data) == 0 {
		return false
	}
	return &t.data[0] == &other.data[0]
}

var (
	ErrDrafterEmbeddingNilTarget      = errors.New("model: drafter embedding alias needs a target table")
	ErrDrafterEmbeddingVocabMismatch  = errors.New("model: drafter embedding vocab size differs from target")
	ErrDrafterEmbeddingHiddenMismatch = errors.New("model: drafter embedding hidden size differs from target")
	ErrDrafterEmbeddingDtypeMismatch  = errors.New("model: drafter embedding dtype differs from target")
)

var embeddingTableAllocCount atomic.Int64

func EmbeddingTableAllocCount() int64 { return embeddingTableAllocCount.Load() }

func NewEmbeddingTable(identity EmbeddingTableIdentity, data []float32) (*EmbeddingTable, error) {
	if identity.Vocab <= 0 || identity.Hidden <= 0 {
		return nil, fmt.Errorf("model: embedding table %q has invalid geometry [%d, %d]", identity.Name, identity.Vocab, identity.Hidden)
	}
	if want := identity.Vocab * identity.Hidden; len(data) != want {
		return nil, fmt.Errorf("model: embedding table %q payload %d elements, want %d", identity.Name, len(data), want)
	}
	embeddingTableAllocCount.Add(1)
	return &EmbeddingTable{identity: identity, data: data}, nil
}

func AliasDrafterEmbedding(target *EmbeddingTable, drafter EmbeddingTableIdentity) (*EmbeddingTable, error) {
	if target == nil {
		return nil, ErrDrafterEmbeddingNilTarget
	}
	t := target.identity
	if drafter.Vocab != t.Vocab {
		return nil, fmt.Errorf("%w: drafter %q vocab=%d, target %q vocab=%d",
			ErrDrafterEmbeddingVocabMismatch, drafter.Name, drafter.Vocab, t.Name, t.Vocab)
	}
	if drafter.Hidden != t.Hidden {
		return nil, fmt.Errorf("%w: drafter %q hidden=%d, target %q hidden=%d",
			ErrDrafterEmbeddingHiddenMismatch, drafter.Name, drafter.Hidden, t.Name, t.Hidden)
	}
	if drafter.Dtype != t.Dtype {
		return nil, fmt.Errorf("%w: drafter %q dtype=%q, target %q dtype=%q",
			ErrDrafterEmbeddingDtypeMismatch, drafter.Name, drafter.Dtype, t.Name, t.Dtype)
	}
	// Alias: same backing array, the drafter's own name retained for diagnostics.
	return &EmbeddingTable{identity: drafter, data: target.data}, nil
}

func (m *Model) TargetEmbeddingTable() (*EmbeddingTable, error) {
	if m == nil {
		return nil, ErrDrafterEmbeddingNilTarget
	}
	if m.Q2KEmbedding != nil {
		return nil, fmt.Errorf("model: target %s is a packed %s store with no f32 alias view",
			tiedEmbeddingName, m.Q2KEmbedding.Format())
	}
	meta, ok := m.manifest[tiedEmbeddingName]
	if !ok {
		return nil, fmt.Errorf("model: target model has no %s", tiedEmbeddingName)
	}
	if len(meta.Shape) != 2 {
		return nil, fmt.Errorf("model: target %s shape %v is not [vocab, hidden]", tiedEmbeddingName, meta.Shape)
	}
	return &EmbeddingTable{
		identity: EmbeddingTableIdentity{
			Name:   tiedEmbeddingName,
			Vocab:  meta.Shape[0],
			Hidden: meta.Shape[1],
			Dtype:  meta.Dtype,
		},
		data: m.tensor(tiedEmbeddingName),
	}, nil
}

func (m *Model) AliasDrafterEmbeddingTable(drafter EmbeddingTableIdentity) (*EmbeddingTable, error) {
	target, err := m.TargetEmbeddingTable()
	if err != nil {
		return nil, err
	}
	return AliasDrafterEmbedding(target, drafter)
}
