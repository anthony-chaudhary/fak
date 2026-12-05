package model

import (
	"fmt"
	"io"
	"sync"
)

type ExpertSparseOverlay struct {
	fused string

	mu      sync.RWMutex
	present map[string][]byte    // canonical expert name -> resident raw stride bytes (present experts only)
	backed  map[string]backedRow // canonical expert name -> disk-backed row descriptor (present experts only)
	bitmap  []uint64             // row-presence bitmap over expert indices of fused
	rows    int                  // expert count of fused (bitmap width)
}

type backedRow struct {
	reader io.ReaderAt
	off    int64
	size   int64
}

func NewExpertSparseOverlay(fused string, rows int) (*ExpertSparseOverlay, error) {
	if fused == "" {
		return nil, fmt.Errorf("%w: sparse overlay declares no fused tensor", ErrGGUFExpertMetadata)
	}
	if rows <= 0 {
		return nil, fmt.Errorf("%w: sparse overlay for %s declares %d expert rows", ErrGGUFExpertMetadata, fused, rows)
	}
	return &ExpertSparseOverlay{
		fused:   fused,
		present: make(map[string][]byte),
		backed:  make(map[string]backedRow),
		bitmap:  make([]uint64, (rows+63)/64),
		rows:    rows,
	}, nil
}

// Rows is the fused tensor's expert count the bitmap spans.
func (o *ExpertSparseOverlay) Rows() int {
	if o == nil {
		return 0
	}
	o.mu.RLock()
	defer o.mu.RUnlock()
	return o.rows
}

// Fused names the fused tensor this overlay bands.
func (o *ExpertSparseOverlay) Fused() string {
	if o == nil {
		return ""
	}
	return o.fused
}

func (o *ExpertSparseOverlay) SetRow(index int, name string, raw []byte) error {
	if o == nil {
		return fmt.Errorf("%w: nil sparse overlay", ErrGGUFExpertMetadata)
	}
	if index < 0 || index >= o.rows {
		return fmt.Errorf("%w: sparse overlay row %d outside [0,%d)", ErrGGUFExpertMetadata, index, o.rows)
	}
	if name == "" {
		return fmt.Errorf("%w: sparse overlay row %d declares no expert name", ErrGGUFExpertMetadata, index)
	}
	if len(raw) == 0 {
		return fmt.Errorf("%w: sparse overlay row %s declares no bytes", ErrGGUFExpertMetadata, name)
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	cp := make([]byte, len(raw))
	copy(cp, raw)
	o.present[name] = cp
	o.bitmap[index/64] |= 1 << uint(index%64)
	return nil
}

func (o *ExpertSparseOverlay) SetRowBacked(index int, name string, reader io.ReaderAt, off, size int64) error {
	if o == nil {
		return fmt.Errorf("%w: nil sparse overlay", ErrGGUFExpertMetadata)
	}
	if index < 0 || index >= o.rows {
		return fmt.Errorf("%w: sparse overlay row %d outside [0,%d)", ErrGGUFExpertMetadata, index, o.rows)
	}
	if name == "" {
		return fmt.Errorf("%w: sparse overlay row %d declares no expert name", ErrGGUFExpertMetadata, index)
	}
	if reader == nil {
		return fmt.Errorf("%w: sparse overlay row %s declares no backing reader", ErrGGUFExpertMetadata, name)
	}
	if off < 0 || size <= 0 {
		return fmt.Errorf("%w: sparse overlay row %s declares extent offset=%d size=%d", ErrGGUFExpertMetadata, name, off, size)
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if _, ok := o.present[name]; ok {
		return fmt.Errorf("%w: sparse overlay row %s is already resident", ErrGGUFExpertMetadata, name)
	}
	if _, ok := o.backed[name]; ok {
		return fmt.Errorf("%w: sparse overlay row %s already has a backing extent", ErrGGUFExpertMetadata, name)
	}
	o.backed[name] = backedRow{reader: reader, off: off, size: size}
	o.bitmap[index/64] |= 1 << uint(index%64)
	return nil
}

func (o *ExpertSparseOverlay) BackedRows() int {
	if o == nil {
		return 0
	}
	o.mu.RLock()
	defer o.mu.RUnlock()
	return len(o.backed)
}

// RowPresent reports whether the row-presence bitmap marks expert index present.
func (o *ExpertSparseOverlay) RowPresent(index int) bool {
	if o == nil || index < 0 || index >= o.rows {
		return false
	}
	o.mu.RLock()
	defer o.mu.RUnlock()
	return o.bitmap[index/64]&(1<<uint(index%64)) != 0
}

func (o *ExpertSparseOverlay) PresentRows() int {
	if o == nil {
		return 0
	}
	o.mu.RLock()
	defer o.mu.RUnlock()
	n := 0
	for _, w := range o.bitmap {
		n += popcount64(w)
	}
	return n
}

func (o *ExpertSparseOverlay) row(name string) ([]byte, bool) {
	if o == nil {
		return nil, false
	}
	o.mu.RLock()
	raw, resident := o.present[name]
	backed, hasBacking := o.backed[name]
	o.mu.RUnlock()
	if resident {
		cp := make([]byte, len(raw))
		copy(cp, raw)
		return cp, true
	}
	if !hasBacking {
		return nil, false
	}
	buf := make([]byte, backed.size)
	if n, err := backed.reader.ReadAt(buf, backed.off); err != nil || int64(n) != backed.size {
		return nil, false
	}
	return buf, true
}

func (t *ExpertCheckpointTier) SetExpertSparseOverlay(o *ExpertSparseOverlay) error {
	if t == nil {
		return fmt.Errorf("%w: nil tier", ErrGGUFExpertMetadata)
	}
	if o == nil {
		return fmt.Errorf("%w: nil sparse overlay", ErrGGUFExpertMetadata)
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	known := false
	for _, entry := range t.index {
		if entry.fused == o.fused {
			known = true
			break
		}
	}
	if !known {
		return fmt.Errorf("%w: sparse overlay bands %s, which no indexed shard carries", ErrGGUFExpertMetadata, o.fused)
	}
	if t.overlays == nil {
		t.overlays = map[string]*ExpertSparseOverlay{}
	}
	t.overlays[o.fused] = o
	return nil
}

// popcount64 is the set-bit count of one bitmap word.
func popcount64(w uint64) int {
	n := 0
	for w != 0 {
		w &= w - 1
		n++
	}
	return n
}
