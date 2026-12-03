package perfledger

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
)

// DatasetPayloadFormat identifies the verbatim-replay wire payload encoding.
const DatasetPayloadFormat = "PAYLOAD_BYTES"

// TurnScalarSidecar stores per-turn numeric metadata alongside verbatim payload bytes.
type TurnScalarSidecar struct {
	TurnIndex int                `json:"turn_index"`
	ISL       int                `json:"isl,omitempty"`
	OSL       int                `json:"osl,omitempty"`
	DelayMS   float64            `json:"delay_ms,omitempty"`
	Extras    map[string]float64 `json:"extras,omitempty"`
}

// PayloadDatasetIndexEntry records the byte span and sidecar metadata of one dataset entry.
type PayloadDatasetIndexEntry struct {
	ID      string              `json:"id"`
	Offset  int64               `json:"offset"`
	Length  int64               `json:"length"`
	Scalars []TurnScalarSidecar `json:"scalars,omitempty"`
}

// PayloadDatasetIndex is the JSON index stored in index.dat for dataset.dat.
type PayloadDatasetIndex struct {
	Format  string                     `json:"format"`
	Entries []PayloadDatasetIndexEntry `json:"entries"`
}

var (
	ErrDatasetCorruptIndex = errors.New("perfledger: corrupt dataset index")
	ErrDatasetOutOfRange   = errors.New("perfledger: dataset entry index out of range")
)

// ZeroCopyDatasetWriter appends verbatim payload bytes to dataset.dat and writes index.dat.
type ZeroCopyDatasetWriter struct {
	mu      sync.Mutex
	dir     string
	dataF   *os.File
	offset  int64
	entries []PayloadDatasetIndexEntry
}

// NewZeroCopyDatasetWriter creates or opens an append-only dataset store in dir.
func NewZeroCopyDatasetWriter(dir string) (*ZeroCopyDatasetWriter, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	dataPath := filepath.Join(dir, "dataset.dat")
	f, err := os.OpenFile(dataPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, err
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	return &ZeroCopyDatasetWriter{
		dir:    dir,
		dataF:  f,
		offset: info.Size(),
	}, nil
}

// Append writes payload verbatim to dataset.dat and records its byte span and scalar sidecar.
func (w *ZeroCopyDatasetWriter) Append(id string, payload []byte, scalars []TurnScalarSidecar) (PayloadDatasetIndexEntry, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.dataF == nil {
		return PayloadDatasetIndexEntry{}, errors.New("perfledger: dataset writer closed")
	}
	n, err := w.dataF.Write(payload)
	if err != nil {
		return PayloadDatasetIndexEntry{}, err
	}
	if n != len(payload) {
		return PayloadDatasetIndexEntry{}, fmt.Errorf("perfledger: short write %d != %d", n, len(payload))
	}
	entry := PayloadDatasetIndexEntry{
		ID:      id,
		Offset:  w.offset,
		Length:  int64(n),
		Scalars: append([]TurnScalarSidecar(nil), scalars...),
	}
	w.offset += int64(n)
	w.entries = append(w.entries, entry)
	return entry, nil
}

// Close flushes index.dat and closes dataset.dat.
func (w *ZeroCopyDatasetWriter) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.dataF == nil {
		return nil
	}
	idx := PayloadDatasetIndex{
		Format:  DatasetPayloadFormat,
		Entries: w.entries,
	}
	rawIdx, err := json.MarshalIndent(idx, "", "  ")
	if err != nil {
		_ = w.dataF.Close()
		w.dataF = nil
		return err
	}
	if err := os.WriteFile(filepath.Join(w.dir, "index.dat"), rawIdx, 0o644); err != nil {
		_ = w.dataF.Close()
		w.dataF = nil
		return err
	}
	err = w.dataF.Close()
	w.dataF = nil
	return err
}

// ZeroCopyDatasetStore provides concurrent slice-based verbatim replay over dataset.dat + index.dat.
type ZeroCopyDatasetStore struct {
	data    []byte
	entries []PayloadDatasetIndexEntry
}

// OpenZeroCopyDatasetStore loads index.dat and dataset.dat and validates all byte-offset spans.
func OpenZeroCopyDatasetStore(dir string) (*ZeroCopyDatasetStore, error) {
	rawIdx, err := os.ReadFile(filepath.Join(dir, "index.dat"))
	if err != nil {
		return nil, err
	}
	var idx PayloadDatasetIndex
	if err := json.Unmarshal(rawIdx, &idx); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrDatasetCorruptIndex, err)
	}
	if idx.Format != DatasetPayloadFormat {
		return nil, fmt.Errorf("%w: unsupported format %q", ErrDatasetCorruptIndex, idx.Format)
	}
	data, err := os.ReadFile(filepath.Join(dir, "dataset.dat"))
	if err != nil {
		return nil, err
	}
	dataLen := int64(len(data))
	for i, e := range idx.Entries {
		if e.Offset < 0 || e.Length < 0 || e.Offset+e.Length > dataLen {
			return nil, fmt.Errorf("%w: entry %d (%s) span [%d, %d) exceeds data length %d",
				ErrDatasetCorruptIndex, i, e.ID, e.Offset, e.Offset+e.Length, dataLen)
		}
	}
	return &ZeroCopyDatasetStore{
		data:    data,
		entries: idx.Entries,
	}, nil
}

// Len returns the number of entries in the dataset store.
func (s *ZeroCopyDatasetStore) Len() int {
	return len(s.entries)
}

// ReplayVerbatim returns a zero-copy subslice of the stored payload bytes and its scalar sidecar.
// Callers must treat the returned byte slice as read-only.
func (s *ZeroCopyDatasetStore) ReplayVerbatim(i int) ([]byte, []TurnScalarSidecar, error) {
	if i < 0 || i >= len(s.entries) {
		return nil, nil, ErrDatasetOutOfRange
	}
	e := s.entries[i]
	slice := s.data[e.Offset : e.Offset+e.Length : e.Offset+e.Length]
	return slice, e.Scalars, nil
}
