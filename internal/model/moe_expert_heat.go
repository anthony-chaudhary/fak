package model

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"
)

const (
	// MoEExpertHeatFileEnvVar names the heat file read at install and written by DumpMoEExpertHeat.
	MoEExpertHeatFileEnvVar = "FAK_MOE_EXPERT_HEAT_FILE"
	// MoEExpertHeatFileLegacyEnvVar is the legacy DS4.1 alias for MoEExpertHeatFileEnvVar.
	MoEExpertHeatFileLegacyEnvVar = "FAK_V41_EXPERT_HEAT_FILE"
)

// moeExpertHeatFileVersion is the only heat file format version this build reads or writes.
const moeExpertHeatFileVersion = 1

// ErrMoEExpertHeat marks every refusal from the heat counters and heat file.
var ErrMoEExpertHeat = errors.New("model: moe expert heat refused")

// moeExpertHeat counts routed picks per (layer, expert). It is safe for concurrent use.
type moeExpertHeat struct {
	mu     sync.Mutex
	counts map[[2]int]int64
}

func newMoEExpertHeat() *moeExpertHeat {
	return &moeExpertHeat{counts: make(map[[2]int]int64)}
}

func (h *moeExpertHeat) Record(layer int, experts []int) {
	if h == nil || len(experts) == 0 {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, e := range experts {
		if e < 0 {
			continue
		}
		h.counts[[2]int{layer, e}]++
	}
}

// Load adds the counts of recs to the live counters. Negative fields are refused before any add.
func (h *moeExpertHeat) Load(recs []MoEHotExpert) error {
	if h == nil {
		return fmt.Errorf("%w: nil heat counters", ErrMoEExpertHeat)
	}
	for _, r := range recs {
		if r.Layer < 0 || r.Expert < 0 || r.Count < 0 {
			return fmt.Errorf("%w: negative heat record layer=%d expert=%d count=%d", ErrMoEExpertHeat, r.Layer, r.Expert, r.Count)
		}
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, r := range recs {
		h.counts[[2]int{r.Layer, r.Expert}] += r.Count
	}
	return nil
}

// Snapshot returns the live counts as records sorted by layer then expert.
func (h *moeExpertHeat) Snapshot() []MoEHotExpert {
	if h == nil {
		return nil
	}
	h.mu.Lock()
	out := make([]MoEHotExpert, 0, len(h.counts))
	for k, c := range h.counts {
		out = append(out, MoEHotExpert{Layer: k[0], Expert: k[1], Count: c})
	}
	h.mu.Unlock()
	sortMoEHeatRecords(out)
	return out
}

func (h *moeExpertHeat) ToUsageHistogram() *ExpertUsageHistogram {
	out := NewExpertUsageHistogram()
	if h == nil {
		return out
	}
	for _, rec := range h.Snapshot() {
		if rec.Count > 0 {
			out.Observe(rec.Layer, rec.Expert, float64(rec.Count))
		}
	}
	return out
}

func MoEHotExpertsFromHistogram(h *ExpertUsageHistogram) []MoEHotExpert {
	if h == nil {
		return nil
	}
	counts := h.sortedCounts()
	out := make([]MoEHotExpert, 0, len(counts))
	for _, c := range counts {
		if c.Layer < 0 || c.Expert < 0 || c.Count <= 0 || math.IsNaN(c.Count) || math.IsInf(c.Count, 0) {
			continue
		}
		n := int64(math.Round(c.Count))
		if n <= 0 {
			continue
		}
		out = append(out, MoEHotExpert{Layer: c.Layer, Expert: c.Expert, Count: n})
	}
	sortMoEHeatRecords(out)
	return out
}

func sortMoEHeatRecords(recs []MoEHotExpert) {
	sort.Slice(recs, func(i, j int) bool {
		if recs[i].Layer != recs[j].Layer {
			return recs[i].Layer < recs[j].Layer
		}
		return recs[i].Expert < recs[j].Expert
	})
}

// moeExpertHeatFile is the JSON document layout of a heat file.
type moeExpertHeatFile struct {
	Version int              `json:"version"`
	Records []moeHeatRecJSON `json:"records"`
}

type moeHeatRecJSON struct {
	Layer  int   `json:"layer"`
	Expert int   `json:"expert"`
	Count  int64 `json:"count"`
}

func WriteMoEExpertHeat(w io.Writer, recs []MoEHotExpert) error {
	if w == nil {
		return fmt.Errorf("%w: nil writer", ErrMoEExpertHeat)
	}
	sorted := append([]MoEHotExpert(nil), recs...)
	sortMoEHeatRecords(sorted)
	doc := moeExpertHeatFile{Version: moeExpertHeatFileVersion, Records: make([]moeHeatRecJSON, 0, len(sorted))}
	for _, r := range sorted {
		if r.Layer < 0 || r.Expert < 0 || r.Count < 0 {
			return fmt.Errorf("%w: negative heat record layer=%d expert=%d count=%d", ErrMoEExpertHeat, r.Layer, r.Expert, r.Count)
		}
		doc.Records = append(doc.Records, moeHeatRecJSON{Layer: r.Layer, Expert: r.Expert, Count: r.Count})
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(doc)
}

func ReadMoEExpertHeat(r io.Reader) ([]MoEHotExpert, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil reader", ErrMoEExpertHeat)
	}
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	var doc moeExpertHeatFile
	if err := dec.Decode(&doc); err != nil {
		return nil, fmt.Errorf("%w: decode: %v", ErrMoEExpertHeat, err)
	}
	if dec.More() {
		return nil, fmt.Errorf("%w: trailing data after heat document", ErrMoEExpertHeat)
	}
	if doc.Version != moeExpertHeatFileVersion {
		return nil, fmt.Errorf("%w: version %d, want %d", ErrMoEExpertHeat, doc.Version, moeExpertHeatFileVersion)
	}
	out := make([]MoEHotExpert, 0, len(doc.Records))
	for _, rec := range doc.Records {
		if rec.Layer < 0 || rec.Expert < 0 || rec.Count < 0 {
			return nil, fmt.Errorf("%w: negative heat record layer=%d expert=%d count=%d", ErrMoEExpertHeat, rec.Layer, rec.Expert, rec.Count)
		}
		out = append(out, MoEHotExpert{Layer: rec.Layer, Expert: rec.Expert, Count: rec.Count})
	}
	return out, nil
}

func readMoEExpertHeatFile(path string) ([]MoEHotExpert, error) {
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("%w: open %s: %v", ErrMoEExpertHeat, path, err)
	}
	defer f.Close()
	return ReadMoEExpertHeat(f)
}

func writeMoEExpertHeatFile(path string, recs []MoEHotExpert) error {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, filepath.Base(path)+".tmp-*")
	if err != nil {
		return fmt.Errorf("%w: create temp in %s: %v", ErrMoEExpertHeat, dir, err)
	}
	tmpName := tmp.Name()
	if err := WriteMoEExpertHeat(tmp, recs); err != nil {
		tmp.Close()
		os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmpName)
		return fmt.Errorf("%w: close temp: %v", ErrMoEExpertHeat, err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		os.Remove(tmpName)
		return fmt.Errorf("%w: rename into %s: %v", ErrMoEExpertHeat, path, err)
	}
	return nil
}

func moeExpertHeatFromEnv() (*moeExpertHeat, error) {
	h := newMoEExpertHeat()
	path := moeEnvString(MoEExpertHeatFileEnvVar, MoEExpertHeatFileLegacyEnvVar)
	if path == "" {
		return h, nil
	}
	recs, err := readMoEExpertHeatFile(path)
	if err != nil {
		return nil, err
	}
	if err := h.Load(recs); err != nil {
		return nil, err
	}
	return h, nil
}

func (m *Model) DumpMoEExpertHeat() error {
	if m == nil || m.v41Hybrid == nil || m.v41Hybrid.heat == nil {
		return nil
	}
	path := moeEnvString(MoEExpertHeatFileEnvVar, MoEExpertHeatFileLegacyEnvVar)
	if path == "" {
		return nil
	}
	return writeMoEExpertHeatFile(path, m.v41Hybrid.heat.Snapshot())
}
