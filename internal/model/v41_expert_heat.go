package model

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"sync"
)

// v41_expert_heat.go: routing-frequency counters for hot-expert residency (ticket
// ds41-hot-expert-residency-20261202). Counts are per (layer, expert) routed picks. They are
// recorded only under FAK_V41_STATIC_PLACEMENT=1 from the decode hooks, seeded at install from
// FAK_V41_EXPERT_HEAT_FILE when that file exists, and written back by Model.DumpV41ExpertHeat.
//
// File format (JSON, version 1):
//
//	{"version":1,"records":[{"layer":3,"expert":17,"count":421},...]}
//
// Records are written sorted by layer then expert. Counts from a loaded file add to the live
// counts, so repeated runs accumulate routing frequency. Writes go to a temp file that is renamed
// into place, so a crash mid-dump never leaves a truncated heat file.

// V41ExpertHeatFileEnvVar names the heat file read at install and written by DumpV41ExpertHeat.
const V41ExpertHeatFileEnvVar = "FAK_V41_EXPERT_HEAT_FILE"

// v41ExpertHeatFileVersion is the only heat file format version this build reads or writes.
const v41ExpertHeatFileVersion = 1

// ErrV41ExpertHeat marks every refusal from the heat counters and heat file.
var ErrV41ExpertHeat = errors.New("model: v41 expert heat refused")

// v41ExpertHeat counts routed picks per (layer, expert). It is safe for concurrent use.
type v41ExpertHeat struct {
	mu     sync.Mutex
	counts map[[2]int]int64
}

func newV41ExpertHeat() *v41ExpertHeat {
	return &v41ExpertHeat{counts: make(map[[2]int]int64)}
}

// Record adds one pick for every routed expert of one layer call. Negative expert ids are
// padding and are not counted.
func (h *v41ExpertHeat) Record(layer int, experts []int) {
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
func (h *v41ExpertHeat) Load(recs []V41HotExpert) error {
	if h == nil {
		return fmt.Errorf("%w: nil heat counters", ErrV41ExpertHeat)
	}
	for _, r := range recs {
		if r.Layer < 0 || r.Expert < 0 || r.Count < 0 {
			return fmt.Errorf("%w: negative heat record layer=%d expert=%d count=%d", ErrV41ExpertHeat, r.Layer, r.Expert, r.Count)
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
func (h *v41ExpertHeat) Snapshot() []V41HotExpert {
	if h == nil {
		return nil
	}
	h.mu.Lock()
	out := make([]V41HotExpert, 0, len(h.counts))
	for k, c := range h.counts {
		out = append(out, V41HotExpert{Layer: k[0], Expert: k[1], Count: c})
	}
	h.mu.Unlock()
	sortV41HeatRecords(out)
	return out
}

func sortV41HeatRecords(recs []V41HotExpert) {
	sort.Slice(recs, func(i, j int) bool {
		if recs[i].Layer != recs[j].Layer {
			return recs[i].Layer < recs[j].Layer
		}
		return recs[i].Expert < recs[j].Expert
	})
}

// v41ExpertHeatFile is the JSON document layout of a heat file.
type v41ExpertHeatFile struct {
	Version int              `json:"version"`
	Records []v41HeatRecJSON `json:"records"`
}

type v41HeatRecJSON struct {
	Layer  int   `json:"layer"`
	Expert int   `json:"expert"`
	Count  int64 `json:"count"`
}

// WriteV41ExpertHeat writes recs as a version-1 heat document. Records are sorted first, so the
// same counts always produce the same bytes.
func WriteV41ExpertHeat(w io.Writer, recs []V41HotExpert) error {
	if w == nil {
		return fmt.Errorf("%w: nil writer", ErrV41ExpertHeat)
	}
	sorted := append([]V41HotExpert(nil), recs...)
	sortV41HeatRecords(sorted)
	doc := v41ExpertHeatFile{Version: v41ExpertHeatFileVersion, Records: make([]v41HeatRecJSON, 0, len(sorted))}
	for _, r := range sorted {
		if r.Layer < 0 || r.Expert < 0 || r.Count < 0 {
			return fmt.Errorf("%w: negative heat record layer=%d expert=%d count=%d", ErrV41ExpertHeat, r.Layer, r.Expert, r.Count)
		}
		doc.Records = append(doc.Records, v41HeatRecJSON{Layer: r.Layer, Expert: r.Expert, Count: r.Count})
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(doc)
}

// ReadV41ExpertHeat parses a version-1 heat document. Unknown versions, negative fields and
// trailing data after the document are refused.
func ReadV41ExpertHeat(r io.Reader) ([]V41HotExpert, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil reader", ErrV41ExpertHeat)
	}
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	var doc v41ExpertHeatFile
	if err := dec.Decode(&doc); err != nil {
		return nil, fmt.Errorf("%w: decode: %v", ErrV41ExpertHeat, err)
	}
	if dec.More() {
		return nil, fmt.Errorf("%w: trailing data after heat document", ErrV41ExpertHeat)
	}
	if doc.Version != v41ExpertHeatFileVersion {
		return nil, fmt.Errorf("%w: version %d, want %d", ErrV41ExpertHeat, doc.Version, v41ExpertHeatFileVersion)
	}
	out := make([]V41HotExpert, 0, len(doc.Records))
	for _, rec := range doc.Records {
		if rec.Layer < 0 || rec.Expert < 0 || rec.Count < 0 {
			return nil, fmt.Errorf("%w: negative heat record layer=%d expert=%d count=%d", ErrV41ExpertHeat, rec.Layer, rec.Expert, rec.Count)
		}
		out = append(out, V41HotExpert{Layer: rec.Layer, Expert: rec.Expert, Count: rec.Count})
	}
	return out, nil
}

// readV41ExpertHeatFile reads a heat file. A missing file is not an error: it returns no records,
// so the first run of a fresh box starts from empty counts.
func readV41ExpertHeatFile(path string) ([]V41HotExpert, error) {
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("%w: open %s: %v", ErrV41ExpertHeat, path, err)
	}
	defer f.Close()
	return ReadV41ExpertHeat(f)
}

// writeV41ExpertHeatFile writes recs to path atomically: temp file in the same directory, then
// rename over the target.
func writeV41ExpertHeatFile(path string, recs []V41HotExpert) error {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, filepath.Base(path)+".tmp-*")
	if err != nil {
		return fmt.Errorf("%w: create temp in %s: %v", ErrV41ExpertHeat, dir, err)
	}
	tmpName := tmp.Name()
	if err := WriteV41ExpertHeat(tmp, recs); err != nil {
		tmp.Close()
		os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmpName)
		return fmt.Errorf("%w: close temp: %v", ErrV41ExpertHeat, err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		os.Remove(tmpName)
		return fmt.Errorf("%w: rename into %s: %v", ErrV41ExpertHeat, path, err)
	}
	return nil
}

// v41ExpertHeatFromEnv builds the install-time heat counters: empty counts, seeded from the file
// named by FAK_V41_EXPERT_HEAT_FILE when that file exists. An unreadable or malformed file fails
// closed rather than silently starting from empty counts.
func v41ExpertHeatFromEnv() (*v41ExpertHeat, error) {
	h := newV41ExpertHeat()
	path := os.Getenv(V41ExpertHeatFileEnvVar)
	if path == "" {
		return h, nil
	}
	recs, err := readV41ExpertHeatFile(path)
	if err != nil {
		return nil, err
	}
	if err := h.Load(recs); err != nil {
		return nil, err
	}
	return h, nil
}

// DumpV41ExpertHeat writes the live routing counts to FAK_V41_EXPERT_HEAT_FILE. It is a no-op when
// the env var is unset or no static placement is installed. Serve shutdown and the install path
// (before a re-install replaces the state) call it.
func (m *Model) DumpV41ExpertHeat() error {
	if m == nil || m.v41Hybrid == nil || m.v41Hybrid.heat == nil {
		return nil
	}
	path := os.Getenv(V41ExpertHeatFileEnvVar)
	if path == "" {
		return nil
	}
	return writeV41ExpertHeatFile(path, m.v41Hybrid.heat.Snapshot())
}
