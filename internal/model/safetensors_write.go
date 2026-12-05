package model

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

type SafetensorsTensor struct {
	Name   string
	Dtype  string
	Shape  []int
	Data   []byte
	Reader io.Reader
	Size   int64
}

type SafetensorsWriteOptions struct {
	Metadata map[string]string
	Lineage  *quantprov.Record
}

type SafetensorsIndex struct {
	Metadata  map[string]any    `json:"metadata,omitempty"`
	WeightMap map[string]string `json:"weight_map"`
}

func WriteSafetensors(ctx context.Context, output string, tensors []SafetensorsTensor, opts SafetensorsWriteOptions) error {
	if output == "" {
		return fmt.Errorf("safetensors: output path required")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	meta, err := buildSafetensorsMetadata(opts)
	if err != nil {
		return err
	}
	hdrMap := make(map[string]any, len(tensors)+1)
	if len(meta) > 0 {
		hdrMap["__metadata__"] = meta
	}
	seen := make(map[string]bool, len(tensors))
	sizes := make([]int64, len(tensors))
	var offset int64
	for i, t := range tensors {
		n, err := validateSafetensorsTensor(t, seen)
		if err != nil {
			return err
		}
		seen[t.Name] = true
		sizes[i] = n
		shape := t.Shape
		if shape == nil {
			shape = []int{}
		}
		hdrMap[t.Name] = stEntry{
			Dtype:       t.Dtype,
			Shape:       shape,
			DataOffsets: []int{int(offset), int(offset + n)},
		}
		offset += n
	}
	hdrJSON, err := json.Marshal(hdrMap)
	if err != nil {
		return fmt.Errorf("safetensors: marshal header: %w", err)
	}
	if rem := len(hdrJSON) % 8; rem != 0 {
		pad := 8 - rem
		padded := make([]byte, len(hdrJSON)+pad)
		copy(padded, hdrJSON)
		for i := len(hdrJSON); i < len(padded); i++ {
			padded[i] = ' '
		}
		hdrJSON = padded
	}

	dir := filepath.Dir(output)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".fak-safetensors-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	committed := false
	defer func() {
		_ = tmp.Close()
		if !committed {
			_ = os.Remove(tmpPath)
		}
	}()

	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hdrJSON)))
	if _, err := tmp.Write(lenBuf[:]); err != nil {
		return err
	}
	if _, err := tmp.Write(hdrJSON); err != nil {
		return err
	}
	buf := make([]byte, 64<<10)
	for i, t := range tensors {
		if err := ctx.Err(); err != nil {
			return err
		}
		n := sizes[i]
		if n == 0 {
			continue
		}
		if t.Data != nil {
			if _, err := tmp.Write(t.Data); err != nil {
				return err
			}
			continue
		}
		written, err := io.CopyBuffer(tmp, io.LimitReader(t.Reader, n), buf)
		if err != nil {
			return err
		}
		if written != n {
			return fmt.Errorf("safetensors: tensor %s short write %d < %d", t.Name, written, n)
		}
	}
	if err := tmp.Sync(); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, output); err != nil {
		return err
	}
	committed = true
	return nil
}

func WriteShardedSafetensors(ctx context.Context, dir string, tensors []SafetensorsTensor, maxShardBytes int64, opts SafetensorsWriteOptions) (SafetensorsIndex, error) {
	if dir == "" {
		return SafetensorsIndex{}, fmt.Errorf("safetensors: output directory required")
	}
	if err := ctx.Err(); err != nil {
		return SafetensorsIndex{}, err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return SafetensorsIndex{}, err
	}
	seen := make(map[string]bool, len(tensors))
	sizes := make([]int64, len(tensors))
	var totalBytes int64
	for i, t := range tensors {
		n, err := validateSafetensorsTensor(t, seen)
		if err != nil {
			return SafetensorsIndex{}, err
		}
		seen[t.Name] = true
		sizes[i] = n
		totalBytes += n
	}

	var shards [][]SafetensorsTensor
	if len(tensors) == 0 {
		shards = [][]SafetensorsTensor{{}}
	} else {
		var cur []SafetensorsTensor
		var curBytes int64
		for i, t := range tensors {
			n := sizes[i]
			if maxShardBytes > 0 && len(cur) > 0 && curBytes+n > maxShardBytes {
				shards = append(shards, cur)
				cur = nil
				curBytes = 0
			}
			cur = append(cur, t)
			curBytes += n
		}
		if len(cur) > 0 {
			shards = append(shards, cur)
		}
	}

	weightMap := make(map[string]string, len(tensors))
	for i, shard := range shards {
		name := fmt.Sprintf("model-%05d-of-%05d.safetensors", i+1, len(shards))
		if err := WriteSafetensors(ctx, filepath.Join(dir, name), shard, opts); err != nil {
			return SafetensorsIndex{}, err
		}
		for _, t := range shard {
			weightMap[t.Name] = name
		}
	}

	indexMeta := map[string]any{
		"total_size": totalBytes,
	}
	if opts.Lineage != nil {
		encoded, err := quantprov.EncodeRecord(*opts.Lineage)
		if err != nil {
			return SafetensorsIndex{}, err
		}
		indexMeta[quantprov.LineageMetadataKey] = encoded
	}
	idx := SafetensorsIndex{
		Metadata:  indexMeta,
		WeightMap: weightMap,
	}
	idxBytes, err := json.MarshalIndent(idx, "", "  ")
	if err != nil {
		return SafetensorsIndex{}, err
	}
	tmp, err := os.CreateTemp(dir, ".fak-index-*.tmp")
	if err != nil {
		return SafetensorsIndex{}, err
	}
	tmpPath := tmp.Name()
	committed := false
	defer func() {
		_ = tmp.Close()
		if !committed {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := tmp.Write(idxBytes); err != nil {
		return SafetensorsIndex{}, err
	}
	if err := tmp.Sync(); err != nil {
		return SafetensorsIndex{}, err
	}
	if err := tmp.Close(); err != nil {
		return SafetensorsIndex{}, err
	}
	if err := os.Rename(tmpPath, filepath.Join(dir, "model.safetensors.index.json")); err != nil {
		return SafetensorsIndex{}, err
	}
	committed = true
	return idx, nil
}

func buildSafetensorsMetadata(opts SafetensorsWriteOptions) (map[string]string, error) {
	if len(opts.Metadata) == 0 && opts.Lineage == nil {
		return nil, nil
	}
	meta := make(map[string]string, len(opts.Metadata)+1)
	keys := make([]string, 0, len(opts.Metadata))
	for k := range opts.Metadata {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		meta[k] = opts.Metadata[k]
	}
	if opts.Lineage != nil {
		encoded, err := quantprov.EncodeRecord(*opts.Lineage)
		if err != nil {
			return nil, err
		}
		meta[quantprov.LineageMetadataKey] = encoded
	}
	return meta, nil
}

func validateSafetensorsTensor(t SafetensorsTensor, seen map[string]bool) (int64, error) {
	if t.Name == "" || t.Name == "__metadata__" {
		return 0, fmt.Errorf("safetensors: invalid tensor name %q", t.Name)
	}
	if seen[t.Name] {
		return 0, fmt.Errorf("safetensors: duplicate tensor %q", t.Name)
	}
	if t.Dtype == "" {
		return 0, fmt.Errorf("safetensors: tensor %s missing dtype", t.Name)
	}
	var n int64
	if t.Data != nil {
		n = int64(len(t.Data))
	} else {
		n = t.Size
		if n > 0 && t.Reader == nil {
			return 0, fmt.Errorf("safetensors: tensor %s missing data/reader", t.Name)
		}
	}
	if n < 0 {
		return 0, fmt.Errorf("safetensors: tensor %s negative size %d", t.Name, n)
	}
	if elemSize, ok := safetensorsDtypeBytes(t.Dtype); ok {
		elems := int64(1)
		for _, d := range t.Shape {
			if d < 0 {
				return 0, fmt.Errorf("safetensors: tensor %s negative dim %d", t.Name, d)
			}
			elems *= int64(d)
		}
		if elems*elemSize != n {
			return 0, fmt.Errorf("safetensors: tensor %s size %d != shape*dtype %d", t.Name, n, elems*elemSize)
		}
	}
	return n, nil
}

func safetensorsDtypeBytes(dtype string) (int64, bool) {
	switch dtype {
	case "F64", "I64", "U64":
		return 8, true
	case "F32", "I32", "U32":
		return 4, true
	case "F16", "BF16", "I16", "U16":
		return 2, true
	case "I8", "U8", "F8_E4M3", "F8_E5M2", "BOOL":
		return 1, true
	default:
		return 0, false
	}
}
