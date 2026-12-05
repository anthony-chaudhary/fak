package perfledger

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
)

// ErrRunNotFound is returned when a requested run ID does not exist in the
// index or on disk.
var ErrRunNotFound = errors.New("perfledger: run not found")

// RunSummary holds the narrow indexed metric columns for fast listing and
// filtering without decompressing full run payloads.
type RunSummary struct {
	RunID         string  `json:"run_id"`
	CreatedUnixMS int64   `json:"created_unix_ms"`
	Model         string  `json:"model"`
	Status        string  `json:"status"`
	RequestCount  int     `json:"request_count"`
	ErrorCount    int     `json:"error_count"`
	ThroughputTPS float64 `json:"throughput_tps"`
	TTFTP99MS     float64 `json:"ttft_p99_ms"`
	ITLP99MS      float64 `json:"itl_p99_ms"`
}

// RunFilter narrows indexed run queries by model, status, or result limit.
type RunFilter struct {
	Model  string
	Status string
	Limit  int
}

type indexedRunRecord struct {
	Summary           RunSummary `json:"summary"`
	CompressedPayload []byte     `json:"compressed_payload,omitempty"`
}

type diskRunArtifact struct {
	Summary RunSummary      `json:"summary"`
	Payload json.RawMessage `json:"payload,omitempty"`
}

// RunsIndex maintains a pure-Go compressed runs index with narrow metric
// columns and a disk-scan fallback so a missing or corrupted index degrades
// gracefully to scanning run artifacts on disk.
type RunsIndex struct {
	mu            sync.Mutex
	indexPath     string
	runsDir       string
	fallbackCount int
}

// NewRunsIndex creates a RunsIndex backed by indexPath and a fallback runsDir
// containing per-run JSON artifact files (<run_id>.json).
func NewRunsIndex(indexPath, runsDir string) *RunsIndex {
	return &RunsIndex{
		indexPath: indexPath,
		runsDir:   runsDir,
	}
}

// FallbackCount reports how many queries or loads fell back to scanning disk
// because the index was missing or corrupted.
func (idx *RunsIndex) FallbackCount() int {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	return idx.fallbackCount
}

// Upsert stores or updates a run's narrow summary columns and gzip-compressed
// payload in the index, and writes the corresponding per-run artifact to
// runsDir when configured.
func (idx *RunsIndex) Upsert(summary RunSummary, payload []byte) error {
	if summary.RunID == "" {
		return errors.New("perfledger: run_id is required")
	}

	compressed, err := compressGzip(payload)
	if err != nil {
		return err
	}

	idx.mu.Lock()
	defer idx.mu.Unlock()

	if idx.runsDir != "" {
		if err := os.MkdirAll(idx.runsDir, 0o755); err != nil {
			return err
		}
		art := diskRunArtifact{
			Summary: summary,
			Payload: json.RawMessage(payload),
		}
		if !json.Valid(payload) {
			rawJSON, mErr := json.Marshal(string(payload))
			if mErr != nil {
				return mErr
			}
			art.Payload = rawJSON
		}
		artBytes, err := json.Marshal(art)
		if err != nil {
			return err
		}
		if err := writeAtomic(filepath.Join(idx.runsDir, summary.RunID+".json"), artBytes); err != nil {
			return err
		}
	}

	records, _ := idx.readIndexLocked()
	if records == nil {
		records = make(map[string]indexedRunRecord)
	}
	records[summary.RunID] = indexedRunRecord{
		Summary:           summary,
		CompressedPayload: compressed,
	}
	return idx.writeIndexLocked(records)
}

// Query returns matching run summaries ordered newest-first. If the index is
// missing or corrupted, it falls back to scanning runsDir on disk.
func (idx *RunsIndex) Query(filter RunFilter) ([]RunSummary, error) {
	idx.mu.Lock()
	defer idx.mu.Unlock()

	records, err := idx.readIndexLocked()
	if err != nil {
		idx.fallbackCount++
		records, err = idx.scanDiskLocked()
		if err != nil {
			return nil, err
		}
	}

	out := make([]RunSummary, 0, len(records))
	for _, rec := range records {
		if filter.Model != "" && rec.Summary.Model != filter.Model {
			continue
		}
		if filter.Status != "" && rec.Summary.Status != filter.Status {
			continue
		}
		out = append(out, rec.Summary)
	}

	sort.Slice(out, func(i, j int) bool {
		if out[i].CreatedUnixMS != out[j].CreatedUnixMS {
			return out[i].CreatedUnixMS > out[j].CreatedUnixMS
		}
		return out[i].RunID < out[j].RunID
	})

	if filter.Limit > 0 && len(out) > filter.Limit {
		out = out[:filter.Limit]
	}
	return out, nil
}

// LoadPayload returns the decompressed payload for runID, falling back to
// scanning runsDir if the index is missing or corrupted.
func (idx *RunsIndex) LoadPayload(runID string) ([]byte, error) {
	idx.mu.Lock()
	defer idx.mu.Unlock()

	records, err := idx.readIndexLocked()
	if err != nil {
		idx.fallbackCount++
		records, err = idx.scanDiskLocked()
		if err != nil {
			return nil, err
		}
	}

	rec, ok := records[runID]
	if !ok {
		return nil, ErrRunNotFound
	}
	return decompressGzip(rec.CompressedPayload)
}

// RebuildFromDisk scans runsDir and writes a fresh compressed index file,
// returning the number of indexed runs.
func (idx *RunsIndex) RebuildFromDisk() (int, error) {
	idx.mu.Lock()
	defer idx.mu.Unlock()

	records, err := idx.scanDiskLocked()
	if err != nil {
		return 0, err
	}
	if err := idx.writeIndexLocked(records); err != nil {
		return 0, err
	}
	return len(records), nil
}

func (idx *RunsIndex) readIndexLocked() (map[string]indexedRunRecord, error) {
	data, err := os.ReadFile(idx.indexPath)
	if err != nil {
		return nil, err
	}
	var records map[string]indexedRunRecord
	if err := json.Unmarshal(data, &records); err != nil {
		return nil, err
	}
	if records == nil {
		records = make(map[string]indexedRunRecord)
	}
	return records, nil
}

func (idx *RunsIndex) writeIndexLocked(records map[string]indexedRunRecord) error {
	if err := os.MkdirAll(filepath.Dir(idx.indexPath), 0o755); err != nil {
		return err
	}
	data, err := json.Marshal(records)
	if err != nil {
		return err
	}
	return writeAtomic(idx.indexPath, data)
}

func (idx *RunsIndex) scanDiskLocked() (map[string]indexedRunRecord, error) {
	out := make(map[string]indexedRunRecord)
	if idx.runsDir == "" {
		return out, nil
	}
	entries, err := os.ReadDir(idx.runsDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return out, nil
		}
		return nil, err
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(idx.runsDir, entry.Name()))
		if err != nil {
			continue
		}
		var art diskRunArtifact
		if err := json.Unmarshal(raw, &art); err != nil || art.Summary.RunID == "" {
			continue
		}
		compressed, err := compressGzip(art.Payload)
		if err != nil {
			continue
		}
		out[art.Summary.RunID] = indexedRunRecord{
			Summary:           art.Summary,
			CompressedPayload: compressed,
		}
	}
	return out, nil
}

func compressGzip(data []byte) ([]byte, error) {
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	if _, err := zw.Write(data); err != nil {
		_ = zw.Close()
		return nil, err
	}
	if err := zw.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func decompressGzip(data []byte) ([]byte, error) {
	if len(data) == 0 {
		return nil, nil
	}
	zr, err := gzip.NewReader(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	defer zr.Close()
	return io.ReadAll(zr)
}

func writeAtomic(path string, data []byte) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
