package model

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

var ErrV41PackedUnsupported = errors.New("model: DeepSeek V4.1 packed tensor request is not served")

type V41PackedTensor struct {
	Ref        V41TensorRef
	Shaper     string // the shard path this reference was resolved against
	Start      int64  // first payload byte, absolute within the shard file
	End        int64  // one past the last payload byte
	ScaleStart int64  // -1 when the tensor has no scale sibling
	ScaleEnd   int64
}

// ByteLen returns the packed payload length of the weight tensor.
func (t V41PackedTensor) ByteLen() int64 { return t.End - t.Start }

// HasScale reports whether a resolved scale sibling span is attached.
func (t V41PackedTensor) HasScale() bool { return t.Ref.HasScale() && t.ScaleStart >= 0 }

type V41PackedShard struct {
	path    string
	inv     *V41Inventory
	file    *safetensorsFile
	entries map[string]stEntry
	refs    map[string]V41PackedTensor
}

func OpenV41PackedShard(path string, cfg Config) (*V41PackedShard, error) {
	if !cfg.IsDeepSeekV41() || cfg.DeepSeekV41 == nil {
		return nil, fmt.Errorf("%w: config is not admitted DeepSeek V4.1", ErrV41PackedUnsupported)
	}
	inv, err := DeepSeekV41Inventory(cfg)
	if err != nil {
		return nil, err
	}
	return openV41PackedShardWith(path, inv, openSafetensorsFile)
}

func openV41PackedShardWith(path string, inv *V41Inventory, open safetensorsFileOpener) (*V41PackedShard, error) {
	if inv == nil {
		return nil, fmt.Errorf("%w: nil inventory", ErrV41PackedUnsupported)
	}
	sf, err := open(path)
	if err != nil {
		return nil, err
	}
	s := &V41PackedShard{
		path:    path,
		inv:     inv,
		file:    sf,
		entries: map[string]stEntry{},
		refs:    map[string]V41PackedTensor{},
	}
	for name, raw := range sf.hdr {
		if name == "__metadata__" {
			continue
		}
		base := name
		if strings.HasSuffix(name, ".scale") {
			base = strings.TrimSuffix(name, ".scale") + ".weight"
		}
		ref, ok := inv.Lookup(base)
		if !ok {
			continue // not a V4.1 text tensor; ignore foreign tensors.
		}
		var entry stEntry
		if err := json.Unmarshal(raw, &entry); err != nil {
			_ = sf.Close()
			return nil, fmt.Errorf("%w: %s header: %v", ErrV41PackedUnsupported, name, err)
		}
		if err := s.validateEntry(name, ref, entry); err != nil {
			_ = sf.Close()
			return nil, err
		}
		s.entries[name] = entry
	}
	if err := s.buildRefs(); err != nil {
		_ = sf.Close()
		return nil, err
	}
	return s, nil
}

func (s *V41PackedShard) validateEntry(name string, ref V41TensorRef, entry stEntry) error {
	isScale := name == ref.ScaleName
	wantDtype := ref.Dtype
	wantShape := ref.Shape
	if isScale {
		wantDtype = ref.ScaleDtype
		wantShape = ref.ScaleShape
	}
	if entry.Dtype != wantDtype {
		return fmt.Errorf("%w: %s dtype %q, want %q", ErrV41PackedUnsupported, name, entry.Dtype, wantDtype)
	}
	if !sameShape(entry.Shape, wantShape) {
		return fmt.Errorf("%w: %s shape %v, want %v", ErrV41PackedUnsupported, name, entry.Shape, wantShape)
	}
	for _, dim := range entry.Shape {
		if dim <= 0 {
			return fmt.Errorf("%w: %s has non-positive shape %v", ErrV41PackedUnsupported, name, entry.Shape)
		}
	}
	if _, _, err := safetensorsDataBounds(s.file.dataBase, s.file.size, entry); err != nil {
		return fmt.Errorf("%w: %s: %v", ErrV41PackedUnsupported, name, err)
	}
	return nil
}

func (s *V41PackedShard) buildRefs() error {
	for name, entry := range s.entries {
		if strings.HasSuffix(name, ".scale") {
			continue
		}
		ref, ok := s.inv.Lookup(name)
		if !ok {
			continue
		}
		tensor := V41PackedTensor{Ref: ref, Shaper: s.path, ScaleStart: -1, ScaleEnd: -1}
		start, end, err := safetensorsDataBounds(s.file.dataBase, s.file.size, entry)
		if err != nil {
			return fmt.Errorf("%w: %s: %v", ErrV41PackedUnsupported, name, err)
		}
		tensor.Start, tensor.End = start, end
		if ref.HasScale() {
			scaleEntry, ok := s.entries[ref.ScaleName]
			if !ok {
				return fmt.Errorf("%w: %s is missing its scale sibling %s", ErrV41PackedUnsupported, name, ref.ScaleName)
			}
			ss, se, err := safetensorsDataBounds(s.file.dataBase, s.file.size, scaleEntry)
			if err != nil {
				return fmt.Errorf("%w: %s: %v", ErrV41PackedUnsupported, ref.ScaleName, err)
			}
			tensor.ScaleStart, tensor.ScaleEnd = ss, se
		}
		s.refs[name] = tensor
	}
	return nil
}

// Close releases the shard's file handle.
func (s *V41PackedShard) Close() error {
	if s == nil || s.file == nil {
		return nil
	}
	return s.file.Close()
}

// Len returns the number of inventory-admitted weight tensors in this shard.
func (s *V41PackedShard) Len() int {
	if s == nil {
		return 0
	}
	return len(s.refs)
}

func (s *V41PackedShard) Reference(name string) (V41PackedTensor, error) {
	if s == nil {
		return V41PackedTensor{}, fmt.Errorf("%w: nil shard", ErrV41PackedUnsupported)
	}
	if _, ok := s.inv.Lookup(name); !ok {
		return V41PackedTensor{}, fmt.Errorf("%w: %s is not a V4.1 inventory tensor", ErrV41PackedUnsupported, name)
	}
	ref, ok := s.refs[name]
	if !ok {
		return V41PackedTensor{}, fmt.Errorf("%w: %s is not present in shard %s", ErrV41PackedUnsupported, name, s.path)
	}
	return ref, nil
}

func (s *V41PackedShard) Read(t V41PackedTensor, bound int64) ([]byte, error) {
	if s == nil || s.file == nil {
		return nil, fmt.Errorf("%w: nil shard", ErrV41PackedUnsupported)
	}
	if bound > 0 && t.ByteLen() > bound {
		return nil, fmt.Errorf("%w: %s packed payload %d exceeds bound %d", ErrV41PackedUnsupported, t.Ref.Name, t.ByteLen(), bound)
	}
	entry, ok := s.entries[t.Ref.Name]
	if !ok {
		return nil, fmt.Errorf("%w: %s is not present in shard %s", ErrV41PackedUnsupported, t.Ref.Name, s.path)
	}
	start, end, err := safetensorsDataBounds(s.file.dataBase, s.file.size, entry)
	if err != nil {
		return nil, fmt.Errorf("%w: %s: %v", ErrV41PackedUnsupported, t.Ref.Name, err)
	}
	if start != t.Start || end != t.End {
		return nil, fmt.Errorf("%w: %s span moved %d..%d -> %d..%d", ErrV41PackedUnsupported, t.Ref.Name, t.Start, t.End, start, end)
	}
	payload, err := s.file.tensorBytes(entry)
	if err != nil {
		return nil, fmt.Errorf("read V4.1 packed tensor %s: %w", t.Ref.Name, err)
	}
	return payload, nil
}

func (s *V41PackedShard) ReadScale(t V41PackedTensor, bound int64) ([]byte, error) {
	if s == nil || s.file == nil {
		return nil, fmt.Errorf("%w: nil shard", ErrV41PackedUnsupported)
	}
	resolved, err := s.Reference(t.Ref.Name)
	if err != nil {
		return nil, err
	}
	if !resolved.HasScale() {
		return nil, fmt.Errorf("%w: %s has no scale sibling", ErrV41PackedUnsupported, t.Ref.Name)
	}
	if t.Shaper != resolved.Shaper || t.Start != resolved.Start || t.End != resolved.End ||
		t.Ref.ScaleName != resolved.Ref.ScaleName || t.ScaleStart != resolved.ScaleStart || t.ScaleEnd != resolved.ScaleEnd {
		return nil, fmt.Errorf("%w: %s scale reference does not match the resolved shard pair", ErrV41PackedUnsupported, t.Ref.Name)
	}
	t = resolved
	if bound > 0 && t.ScaleEnd-t.ScaleStart > bound {
		return nil, fmt.Errorf("%w: %s scale payload %d exceeds bound %d", ErrV41PackedUnsupported, t.Ref.ScaleName, t.ScaleEnd-t.ScaleStart, bound)
	}
	entry, ok := s.entries[t.Ref.ScaleName]
	if !ok {
		return nil, fmt.Errorf("%w: %s is not present in shard %s", ErrV41PackedUnsupported, t.Ref.ScaleName, s.path)
	}
	start, end, err := safetensorsDataBounds(s.file.dataBase, s.file.size, entry)
	if err != nil {
		return nil, fmt.Errorf("%w: %s: %v", ErrV41PackedUnsupported, t.Ref.ScaleName, err)
	}
	if start != t.ScaleStart || end != t.ScaleEnd {
		return nil, fmt.Errorf("%w: %s scale span moved %d..%d -> %d..%d", ErrV41PackedUnsupported, t.Ref.ScaleName, t.ScaleStart, t.ScaleEnd, start, end)
	}
	payload, err := s.file.tensorBytes(entry)
	if err != nil {
		return nil, fmt.Errorf("read V4.1 scale %s: %w", t.Ref.ScaleName, err)
	}
	return payload, nil
}
