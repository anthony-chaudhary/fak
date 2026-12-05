package kvmmu

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/model"
)

var (
	ErrEmptyModelID          = errors.New("kvmmu: state tile plan requires a non-empty model id")
	ErrInvalidChunks         = errors.New("kvmmu: state tile plan requires at least one chunk per layer")
	ErrUnsupportedStateDtype = errors.New("kvmmu: unsupported recurrent state dtype")
	ErrNonPositiveGeometry   = errors.New("kvmmu: recurrent state geometry must be positive")
	ErrStateTileOverflow     = errors.New("kvmmu: recurrent state tile payload overflow")
)

type StateTileLayout struct {
	Dtype        string
	ElementBytes int
	Heads        int
	KeyHeadDim   int
	ValueHeadDim int
	RowElements  int
	Elements     int
	Bytes        int64
}

func NewStateTileLayout(dtype string, heads, keyHeadDim, valueHeadDim int) (StateTileLayout, error) {
	d := strings.ToLower(strings.TrimSpace(dtype))
	if d == "" {
		d = "f32"
	}
	elementBytes := 0
	switch d {
	case "f32":
		elementBytes = 4
	case "f16", "bf16":
		elementBytes = 2
	default:
		return StateTileLayout{}, fmt.Errorf("%w: %q", ErrUnsupportedStateDtype, dtype)
	}
	if heads <= 0 || keyHeadDim <= 0 || valueHeadDim <= 0 {
		return StateTileLayout{}, ErrNonPositiveGeometry
	}
	row, rowOK := checkedIntMul(keyHeadDim, valueHeadDim)
	elements, elOK := checkedIntMul(heads, row)
	if !rowOK || !elOK {
		return StateTileLayout{}, ErrStateTileOverflow
	}
	bytes, bytesOK := checkedInt64Mul(int64(elements), int64(elementBytes))
	if !bytesOK {
		return StateTileLayout{}, ErrStateTileOverflow
	}
	return StateTileLayout{
		Dtype: d, ElementBytes: elementBytes,
		Heads: heads, KeyHeadDim: keyHeadDim, ValueHeadDim: valueHeadDim,
		RowElements: row, Elements: elements, Bytes: bytes,
	}, nil
}

func (l StateTileLayout) Digest() string {
	buf := make([]byte, 0, len(l.Dtype)+1+5*4)
	buf = append(buf, l.Dtype...)
	buf = append(buf, 0)
	buf = binary.LittleEndian.AppendUint32(buf, uint32(l.ElementBytes))
	buf = binary.LittleEndian.AppendUint32(buf, uint32(l.Heads))
	buf = binary.LittleEndian.AppendUint32(buf, uint32(l.KeyHeadDim))
	buf = binary.LittleEndian.AppendUint32(buf, uint32(l.ValueHeadDim))
	buf = binary.LittleEndian.AppendUint32(buf, uint32(l.RowElements))
	sum := sha256.Sum256(buf)
	return hex.EncodeToString(sum[:])
}

type RecurrentStateTile struct {
	Key    string
	Layer  int
	Chunk  int
	Layout StateTileLayout
	Group  model.KVLayerGroup
}

// StateTilePlan addresses recurrent-layer state as a fixed tile grid in one contiguous slab.
type StateTilePlan struct {
	modelID string
	cfg     model.Config
	layout  StateTileLayout
	chunks  int
	layers  []int
	rank    map[int]int
	tiles   int
}

func NewStateTilePlan(modelID string, cfg model.Config, layout StateTileLayout, chunksPerLayer int) (*StateTilePlan, error) {
	if strings.TrimSpace(modelID) == "" {
		return nil, ErrEmptyModelID
	}
	if chunksPerLayer < 1 {
		return nil, ErrInvalidChunks
	}
	if layout.Bytes <= 0 {
		return nil, ErrNonPositiveGeometry
	}
	var layers []int
	for l := 0; l < cfg.NumLayers; l++ {
		if cfg.KVLayerGroupOf(l) == model.KVGroupRecurrent {
			layers = append(layers, l)
		}
	}
	tiles, ok := checkedIntMul(len(layers), chunksPerLayer)
	if !ok {
		return nil, ErrStateTileOverflow
	}
	if tiles > 0 && layout.Bytes > int64(maxInt64)/int64(tiles) {
		return nil, ErrStateTileOverflow
	}
	p := &StateTilePlan{
		modelID: modelID, cfg: cfg, layout: layout,
		chunks: chunksPerLayer, layers: layers, tiles: tiles,
		rank: make(map[int]int, len(layers)),
	}
	for i, l := range layers {
		p.rank[l] = i
	}
	return p, nil
}

func (p *StateTilePlan) TileCount() int { return p.tiles }

func (p *StateTilePlan) SlabBytes() int64 { return int64(p.tiles) * p.layout.Bytes }

func (p *StateTilePlan) Address(layer, chunk int) (int64, bool) {
	rank, isRecurrent := p.rank[layer]
	if !isRecurrent || chunk < 0 || chunk >= p.chunks {
		return 0, false
	}
	return int64(rank*p.chunks+chunk) * p.layout.Bytes, true
}

func (p *StateTilePlan) Decode(offset int64) (int, int, bool) {
	if len(p.layers) == 0 || p.layout.Bytes <= 0 {
		return 0, 0, false
	}
	if offset < 0 || offset >= int64(p.tiles)*p.layout.Bytes {
		return 0, 0, false
	}
	idx, rem := offset/p.layout.Bytes, offset%p.layout.Bytes
	if rem != 0 {
		return 0, 0, false
	}
	rank, chunk := int(idx)/p.chunks, int(idx)%p.chunks
	if rank < 0 || rank >= len(p.layers) {
		return 0, 0, false
	}
	return p.layers[rank], chunk, true
}

func (p *StateTilePlan) Tile(layer, chunk int) (RecurrentStateTile, bool) {
	if _, ok := p.Address(layer, chunk); !ok {
		return RecurrentStateTile{}, false
	}
	return RecurrentStateTile{
		Key:    p.tileKey(layer, chunk),
		Layer:  layer,
		Chunk:  chunk,
		Layout: p.layout,
		Group:  model.KVGroupRecurrent,
	}, true
}

func (p *StateTilePlan) tileKey(layer, chunk int) string {
	return fmt.Sprintf("kvmmu/recstate/v1/%s/l%d/c%d/%s", p.modelID, layer, chunk, p.layout.Digest())
}

type ListingKind string

const (
	ListingKVSpan    ListingKind = "kv-token-span"
	ListingStateTile ListingKind = "recurrent-state-tile"
)

type CacheableEntry struct {
	Group  model.KVLayerGroup
	Kind   ListingKind
	Layers []int
	Tile   *RecurrentStateTile
}

func (p *StateTilePlan) CacheableListing() []CacheableEntry {
	var out []CacheableEntry
	var full, window []int
	for l := 0; l < p.cfg.NumLayers; l++ {
		switch p.cfg.KVLayerGroupOf(l) {
		case model.KVGroupFull:
			full = append(full, l)
		case model.KVGroupSlidingWindow:
			window = append(window, l)
		}
	}
	if len(full) > 0 {
		out = append(out, CacheableEntry{Group: model.KVGroupFull, Kind: ListingKVSpan, Layers: full})
	}
	if len(window) > 0 {
		out = append(out, CacheableEntry{Group: model.KVGroupSlidingWindow, Kind: ListingKVSpan, Layers: window})
	}
	for _, l := range p.layers {
		for c := 0; c < p.chunks; c++ {
			tile, _ := p.Tile(l, c)
			out = append(out, CacheableEntry{Group: model.KVGroupRecurrent, Kind: ListingStateTile, Tile: &tile})
		}
	}
	return out
}

const (
	maxInt   = int(^uint(0) >> 1)
	maxInt64 = int64(^uint(0) >> 1)
)

func checkedIntMul(a, b int) (int, bool) {
	if a < 0 || b < 0 || (b != 0 && a > maxInt/b) {
		return 0, false
	}
	return a * b, true
}

func initDefaultStateTiles() {
	_, _ = NewStateTileLayout("f32", 1, 4, 4)
}

func checkedInt64Mul(a, b int64) (int64, bool) {
	if a < 0 || b < 0 || (b != 0 && a > maxInt64/b) {
		return 0, false
	}
	return a * b, true
}
