package model

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const (
	ggufMagicLE         = 0x46554747
	ggufDefaultAlign    = 32
	ggufTensorTypeF32   = 0
	ggufTensorTypeF16   = 1
	ggufTensorTypeBF16  = 30
	ggufMetaTypeUint8   = 0
	ggufMetaTypeInt8    = 1
	ggufMetaTypeUint16  = 2
	ggufMetaTypeInt16   = 3
	ggufMetaTypeUint32  = 4
	ggufMetaTypeInt32   = 5
	ggufMetaTypeFloat32 = 6
	ggufMetaTypeBool    = 7
	ggufMetaTypeString  = 8
	ggufMetaTypeArray   = 9
	ggufMetaTypeUint64  = 10
	ggufMetaTypeInt64   = 11
	ggufMetaTypeFloat64 = 12
)

// LoadLoRAGGUF loads a GGUF-packaged LoRA adapter into a new LoRASet.
func LoadLoRAGGUF(path string) (*LoRASet, error) {
	set := NewLoRASet()
	if err := AddLoRAGGUF(set, path); err != nil {
		return nil, err
	}
	return set, nil
}

// AddLoRAGGUF parses a GGUF LoRA file and adds its adapters to set.
func AddLoRAGGUF(set *LoRASet, path string) error {
	if set == nil {
		return fmt.Errorf("lora gguf: nil LoRASet")
	}
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("lora gguf: open %q: %w", path, err)
	}
	defer func() { _ = f.Close() }()

	bundle := strings.TrimSuffix(filepath.Base(filepath.Clean(path)), filepath.Ext(path))
	adapters, err := ParseLoRAGGUF(f, bundle)
	if err != nil {
		return err
	}
	for _, a := range adapters {
		if err := set.Add(a); err != nil {
			return err
		}
	}
	return nil
}

type ggufLoRATensorInfo struct {
	name   string
	dims   []uint64
	dtype  uint32
	offset uint64
}

// ParseLoRAGGUF reads a GGUF v2/v3 LoRA adapter stream into validated LoRAAdapter entries.
func ParseLoRAGGUF(r io.ReadSeeker, bundle string) ([]*LoRAAdapter, error) {
	if r == nil {
		return nil, fmt.Errorf("lora gguf: nil reader")
	}
	var hdr struct {
		Magic   uint32
		Version uint32
		Tensors uint64
		KVs     uint64
	}
	if err := binary.Read(r, binary.LittleEndian, &hdr); err != nil {
		return nil, fmt.Errorf("lora gguf: header: %w", err)
	}
	if hdr.Magic != ggufMagicLE {
		return nil, fmt.Errorf("lora gguf: bad magic 0x%08x", hdr.Magic)
	}
	if hdr.Version != 2 && hdr.Version != 3 {
		return nil, fmt.Errorf("lora gguf: unsupported version %d", hdr.Version)
	}

	align := uint64(ggufDefaultAlign)
	var generalType, adapterType, generalName string
	var loraAlpha float64

	for i := uint64(0); i < hdr.KVs; i++ {
		key, err := readGGUFString(r)
		if err != nil {
			return nil, fmt.Errorf("lora gguf: kv[%d] key: %w", i, err)
		}
		var vtype uint32
		if err := binary.Read(r, binary.LittleEndian, &vtype); err != nil {
			return nil, fmt.Errorf("lora gguf: kv %q type: %w", key, err)
		}
		val, err := readGGUFMetaValue(r, vtype)
		if err != nil {
			return nil, fmt.Errorf("lora gguf: kv %q value: %w", key, err)
		}
		switch key {
		case "general.type":
			if s, ok := val.(string); ok {
				generalType = s
			}
		case "adapter.type":
			if s, ok := val.(string); ok {
				adapterType = s
			}
		case "general.name":
			if s, ok := val.(string); ok {
				generalName = s
			}
		case "adapter.lora.alpha":
			switch v := val.(type) {
			case float32:
				loraAlpha = float64(v)
			case float64:
				loraAlpha = v
			}
		case "general.alignment":
			switch v := val.(type) {
			case uint32:
				if v > 0 && v&(v-1) == 0 {
					align = uint64(v)
				}
			case uint64:
				if v > 0 && v&(v-1) == 0 {
					align = v
				}
			}
		}
	}

	if generalType != "" && !strings.EqualFold(generalType, "adapter") {
		return nil, fmt.Errorf("lora gguf: general.type=%q, want adapter", generalType)
	}
	if adapterType != "" && !strings.EqualFold(adapterType, "lora") {
		return nil, fmt.Errorf("lora gguf: adapter.type=%q, want lora", adapterType)
	}
	if bundle == "" {
		bundle = generalName
	}
	if bundle == "" {
		bundle = "gguf-lora"
	}

	infos := make([]ggufLoRATensorInfo, 0, hdr.Tensors)
	for i := uint64(0); i < hdr.Tensors; i++ {
		name, err := readGGUFString(r)
		if err != nil {
			return nil, fmt.Errorf("lora gguf: tensor[%d] name: %w", i, err)
		}
		var ndims uint32
		if err := binary.Read(r, binary.LittleEndian, &ndims); err != nil {
			return nil, fmt.Errorf("lora gguf: tensor %q ndims: %w", name, err)
		}
		if ndims == 0 || ndims > 4 {
			return nil, fmt.Errorf("lora gguf: tensor %q invalid ndims=%d", name, ndims)
		}
		dims := make([]uint64, ndims)
		if err := binary.Read(r, binary.LittleEndian, dims); err != nil {
			return nil, fmt.Errorf("lora gguf: tensor %q dims: %w", name, err)
		}
		var dtype uint32
		var offset uint64
		if err := binary.Read(r, binary.LittleEndian, &dtype); err != nil {
			return nil, fmt.Errorf("lora gguf: tensor %q dtype: %w", name, err)
		}
		if err := binary.Read(r, binary.LittleEndian, &offset); err != nil {
			return nil, fmt.Errorf("lora gguf: tensor %q offset: %w", name, err)
		}
		infos = append(infos, ggufLoRATensorInfo{name: name, dims: dims, dtype: dtype, offset: offset})
	}

	pos, err := r.Seek(0, io.SeekCurrent)
	if err != nil {
		return nil, fmt.Errorf("lora gguf: tell: %w", err)
	}
	dataStart := (uint64(pos) + align - 1) &^ (align - 1)

	type pair struct{ a, b *NamedTensorF32 }
	pairs := map[string]*pair{}
	order := []string{}
	get := func(target string) *pair {
		p, ok := pairs[target]
		if !ok {
			p = &pair{}
			pairs[target] = p
			order = append(order, target)
		}
		return p
	}

	for _, info := range infos {
		target, isA, isB := classifyGGUFLoRATensor(info.name)
		if !isA && !isB {
			continue
		}
		if len(info.dims) != 2 {
			return nil, fmt.Errorf("lora gguf: tensor %q must be 2D, got dims=%v", info.name, info.dims)
		}
		// GGUF stores dims in ggml ne[0], ne[1] (cols, rows) order.
		cols, rows := int(info.dims[0]), int(info.dims[1])
		data, err := readGGUFTensorAsF32(r, dataStart+info.offset, cols*rows, info.dtype)
		if err != nil {
			return nil, fmt.Errorf("lora gguf: tensor %q: %w", info.name, err)
		}
		nt := &NamedTensorF32{Name: info.name, Shape: []int{rows, cols}, Data: data}
		p := get(target)
		if isA {
			p.a = nt
		} else {
			p.b = nt
		}
	}

	if len(order) == 0 {
		return nil, fmt.Errorf("lora gguf %q: no lora_a/lora_b tensors found", bundle)
	}

	out := make([]*LoRAAdapter, 0, len(order))
	for _, target := range order {
		p := pairs[target]
		if p.a == nil || p.b == nil {
			return nil, fmt.Errorf("lora gguf %q: target %q missing %s factor", bundle, target, missingFactor(p.a, p.b))
		}
		rank, in := p.a.Shape[0], p.a.Shape[1]
		outDim, rankB := p.b.Shape[0], p.b.Shape[1]
		if rank != rankB {
			return nil, fmt.Errorf("lora gguf %q: target %q rank mismatch (A=%d B=%d)", bundle, target, rank, rankB)
		}
		alpha := loraAlpha
		if alpha == 0 {
			alpha = float64(rank)
		}
		a := &LoRAAdapter{
			Adapter: bundle,
			Target:  target,
			In:      in,
			Out:     outDim,
			Rank:    rank,
			Alpha:   alpha,
			A:       p.a.Data,
			B:       p.b.Data,
		}
		if err := a.validate(); err != nil {
			return nil, err
		}
		out = append(out, a)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Target < out[j].Target })
	return out, nil
}

func classifyGGUFLoRATensor(raw string) (target string, isA, isB bool) {
	name := strings.TrimPrefix(raw, "base_model.model.")
	switch {
	case strings.HasSuffix(name, ".lora_a"):
		return strings.TrimSuffix(name, ".lora_a") + ".weight", true, false
	case strings.HasSuffix(name, ".lora_b"):
		return strings.TrimSuffix(name, ".lora_b") + ".weight", false, true
	case strings.HasSuffix(name, ".lora_a.weight"):
		return strings.TrimSuffix(name, ".lora_a.weight") + ".weight", true, false
	case strings.HasSuffix(name, ".lora_b.weight"):
		return strings.TrimSuffix(name, ".lora_b.weight") + ".weight", false, true
	case strings.HasSuffix(name, ".lora_A.weight"):
		return strings.TrimSuffix(name, ".lora_A.weight") + ".weight", true, false
	case strings.HasSuffix(name, ".lora_B.weight"):
		return strings.TrimSuffix(name, ".lora_B.weight") + ".weight", false, true
	default:
		return "", false, false
	}
}

func readGGUFString(r io.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 1<<20 {
		return "", fmt.Errorf("string too long: %d", n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

func readGGUFMetaValue(r io.Reader, vtype uint32) (any, error) {
	switch vtype {
	case ggufMetaTypeUint8:
		var v uint8
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufMetaTypeInt8:
		var v int8
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufMetaTypeUint16:
		var v uint16
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufMetaTypeInt16:
		var v int16
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufMetaTypeUint32:
		var v uint32
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufMetaTypeInt32:
		var v int32
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufMetaTypeFloat32:
		var v float32
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufMetaTypeBool:
		var v uint8
		err := binary.Read(r, binary.LittleEndian, &v)
		return v != 0, err
	case ggufMetaTypeString:
		return readGGUFString(r)
	case ggufMetaTypeUint64:
		var v uint64
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufMetaTypeInt64:
		var v int64
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufMetaTypeFloat64:
		var v float64
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case ggufMetaTypeArray:
		var elemType uint32
		var count uint64
		if err := binary.Read(r, binary.LittleEndian, &elemType); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
			return nil, err
		}
		for i := uint64(0); i < count; i++ {
			if _, err := readGGUFMetaValue(r, elemType); err != nil {
				return nil, err
			}
		}
		return nil, nil
	default:
		return nil, fmt.Errorf("unsupported gguf metadata type %d", vtype)
	}
}

func readGGUFTensorAsF32(r io.ReadSeeker, absOffset uint64, count int, dtype uint32) ([]float32, error) {
	if count < 0 {
		return nil, fmt.Errorf("negative element count %d", count)
	}
	if _, err := r.Seek(int64(absOffset), io.SeekStart); err != nil {
		return nil, err
	}
	out := make([]float32, count)
	switch dtype {
	case ggufTensorTypeF32:
		raw := make([]byte, count*4)
		if _, err := io.ReadFull(r, raw); err != nil {
			return nil, err
		}
		for i := 0; i < count; i++ {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
	case ggufTensorTypeF16:
		raw := make([]byte, count*2)
		if _, err := io.ReadFull(r, raw); err != nil {
			return nil, err
		}
		for i := 0; i < count; i++ {
			out[i] = ggufF16ToF32(binary.LittleEndian.Uint16(raw[i*2:]))
		}
	case ggufTensorTypeBF16:
		raw := make([]byte, count*2)
		if _, err := io.ReadFull(r, raw); err != nil {
			return nil, err
		}
		for i := 0; i < count; i++ {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[i*2:])) << 16)
		}
	default:
		return nil, fmt.Errorf("unsupported tensor dtype %d", dtype)
	}
	return out, nil
}

func ggufF16ToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1f)
	mant := uint32(h & 0x03ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		exp = 127 - 15 + 1
		for mant&0x0400 == 0 {
			mant <<= 1
			exp--
		}
		mant &= 0x03ff
		return math.Float32frombits(sign | (exp << 23) | (mant << 13))
	case 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
	}
}
