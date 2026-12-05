package model

import (
	"errors"
	"fmt"
	"io"
	"math"
)

var (
	ErrGGUFExpertMetadata = errors.New("invalid gguf fused-expert tensor description")
	// ErrGGUFExpertNotFound reports a read of a tensor name the source does not index.
	ErrGGUFExpertNotFound = errors.New("gguf fused-expert tensor not found")
	// ErrGGUFExpertOutOfRange reports an expert index outside [0, Experts).
	ErrGGUFExpertOutOfRange = errors.New("gguf expert index out of range")
)

type ggufExpertTensorDesc struct {
	Name         string
	Offset       int64
	Experts      int
	Rows         int
	Cols         int
	BlockWeights int
	BlockBytes   int
}

func (d ggufExpertTensorDesc) expertStride() (int64, error) {
	if d.Experts <= 0 || d.Rows <= 0 || d.Cols <= 0 || d.BlockWeights <= 0 || d.BlockBytes <= 0 {
		return 0, fmt.Errorf("%w: %s has non-positive geometry [e=%d out=%d in=%d blockWeights=%d blockBytes=%d]",
			ErrGGUFExpertMetadata, d.Name, d.Experts, d.Rows, d.Cols, d.BlockWeights, d.BlockBytes)
	}
	if d.Cols%d.BlockWeights != 0 {
		return 0, fmt.Errorf("%w: %s reduction dim %d is not a whole number of %d-weight quant blocks",
			ErrGGUFExpertMetadata, d.Name, d.Cols, d.BlockWeights)
	}
	if int64(d.Rows) > math.MaxInt64/int64(d.Cols) {
		return 0, fmt.Errorf("%w: %s expert weight count overflows", ErrGGUFExpertMetadata, d.Name)
	}
	blocks := int64(d.Rows) * int64(d.Cols) / int64(d.BlockWeights)
	if blocks > math.MaxInt64/int64(d.BlockBytes) {
		return 0, fmt.Errorf("%w: %s expert byte stride overflows", ErrGGUFExpertMetadata, d.Name)
	}
	return blocks * int64(d.BlockBytes), nil
}

type ggufExpertEntry struct {
	desc   ggufExpertTensorDesc
	stride int64
}

type ggufExpertSource struct {
	r       io.ReaderAt
	size    int64
	tensors map[string]ggufExpertEntry
	page    *expertPageCacheState
}

func newGGUFExpertSource(r io.ReaderAt, size int64, descs []ggufExpertTensorDesc) (*ggufExpertSource, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil reader", ErrGGUFExpertMetadata)
	}
	if size < 0 {
		return nil, fmt.Errorf("%w: negative source size %d", ErrGGUFExpertMetadata, size)
	}
	s := &ggufExpertSource{r: r, size: size, tensors: make(map[string]ggufExpertEntry, len(descs))}
	for _, d := range descs {
		if d.Name == "" {
			return nil, fmt.Errorf("%w: empty tensor name", ErrGGUFExpertMetadata)
		}
		if _, dup := s.tensors[d.Name]; dup {
			return nil, fmt.Errorf("%w: duplicate tensor %s", ErrGGUFExpertMetadata, d.Name)
		}
		stride, err := d.expertStride()
		if err != nil {
			return nil, err
		}
		if d.Offset < 0 {
			return nil, fmt.Errorf("%w: %s has negative offset %d", ErrGGUFExpertMetadata, d.Name, d.Offset)
		}
		if stride > math.MaxInt64/int64(d.Experts) {
			return nil, fmt.Errorf("%w: %s slab size overflows", ErrGGUFExpertMetadata, d.Name)
		}
		slab := stride * int64(d.Experts)
		if d.Offset > size-slab {
			return nil, fmt.Errorf("%w: %s slab [%d,%d) outside source [0,%d)",
				ErrGGUFExpertMetadata, d.Name, d.Offset, d.Offset+slab, size)
		}
		s.tensors[d.Name] = ggufExpertEntry{desc: d, stride: stride}
	}
	return s, nil
}

func (s *ggufExpertSource) readExpert(name string, e int) ([]byte, error) {
	entry, ok := s.tensors[name]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrGGUFExpertNotFound, name)
	}
	if e < 0 || e >= entry.desc.Experts {
		return nil, fmt.Errorf("%w: expert %d of %s outside [0,%d)", ErrGGUFExpertOutOfRange, e, name, entry.desc.Experts)
	}
	maxInt := int64(^uint(0) >> 1)
	if entry.stride > maxInt {
		return nil, fmt.Errorf("%w: %s expert stride %d exceeds addressable buffer size", ErrGGUFExpertMetadata, name, entry.stride)
	}
	buf := make([]byte, entry.stride)
	if _, err := s.r.ReadAt(buf, entry.desc.Offset+int64(e)*entry.stride); err != nil {
		return nil, fmt.Errorf("model: gguf expert read %s[%d]: %w", name, e, err)
	}
	return buf, nil
}

type ggufReadOnlyRange interface {
	ReadOnlyRange(off, size int64) ([]byte, error)
}

func (s *ggufExpertSource) readExpertReadOnly(name string, e int) ([]byte, error) {
	r, mapped := s.r.(ggufReadOnlyRange)
	if !mapped {
		return s.readExpert(name, e)
	}
	entry, ok := s.tensors[name]
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrGGUFExpertNotFound, name)
	}
	if e < 0 || e >= entry.desc.Experts {
		return nil, fmt.Errorf("%w: expert %d of %s outside [0,%d)", ErrGGUFExpertOutOfRange, e, name, entry.desc.Experts)
	}
	if entry.stride > int64(^uint(0)>>1) {
		return nil, fmt.Errorf("%w: %s expert stride %d exceeds addressable buffer size", ErrGGUFExpertMetadata, name, entry.stride)
	}
	raw, err := r.ReadOnlyRange(entry.desc.Offset+int64(e)*entry.stride, entry.stride)
	if err != nil {
		return nil, fmt.Errorf("model: gguf expert mapped range %s[%d]: %w", name, e, err)
	}
	if int64(len(raw)) != entry.stride {
		return nil, fmt.Errorf("%w: %s expert %d mapped range has %d bytes, want %d", ErrGGUFExpertMetadata, name, e, len(raw), entry.stride)
	}
	return raw[:len(raw):len(raw)], nil
}

func (s *ggufExpertSource) expertReadSpan(name string, e int) (off, size int64, ok bool) {
	entry, found := s.tensors[name]
	if !found || e < 0 || e >= entry.desc.Experts {
		return 0, 0, false
	}
	return entry.desc.Offset + int64(e)*entry.stride, entry.stride, true
}

// expertStride returns the derived per-expert byte stride of the named fused tensor.
func (s *ggufExpertSource) expertStride(name string) (int64, bool) {
	entry, ok := s.tensors[name]
	if !ok {
		return 0, false
	}
	return entry.stride, true
}

// len reports how many fused expert tensors the source indexes.
func (s *ggufExpertSource) len() int { return len(s.tensors) }
