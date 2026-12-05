package model

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
)

type hiddenTap struct {
	dir        string       // output directory (created on first write)
	logitsPath string       // sibling top-logit TSV for the selected position
	pos        int          // first absolute position whose forward to dump
	positions  map[int]bool // optional absolute-position set; nil preserves the single-pos contract
	ops        bool         // also dump the per-op GDN intermediates inside linear_attention layers
	steer      DirectionSteer
	promptIDs  []int // optional provenance carried into meta.json

	mu       sync.Mutex
	dirReady bool
	err      error // first write error, surfaced once to stderr; the forward never fails on it
}

func hiddenTapFromEnv() *hiddenTap {
	dir := os.Getenv("FAK_HIDDEN_TAP")
	if dir == "" {
		return nil
	}
	pos := 0
	positions := map[int]bool{}
	if v := os.Getenv("FAK_HIDDEN_TAP_POS"); v != "" {
		for _, raw := range strings.Split(v, ",") {
			if n, err := strconv.Atoi(strings.TrimSpace(raw)); err == nil {
				positions[n] = true
				if len(positions) == 1 {
					pos = n
				}
			}
		}
	}
	if len(positions) < 2 {
		positions = nil
	}
	ops := os.Getenv("FAK_HIDDEN_TAP_OPS") != "0"
	return &hiddenTap{dir: dir, logitsPath: dir + ".logits.tsv", pos: pos, positions: positions, ops: ops, steer: directionSteerFromEnv()}
}

var (
	envHiddenTapOnce sync.Once
	envHiddenTap     *hiddenTap
)

func envTap() *hiddenTap {
	envHiddenTapOnce.Do(func() { envHiddenTap = hiddenTapFromEnv() })
	return envHiddenTap
}

func (s *Session) activeTap() *hiddenTap {
	if s.tap != nil {
		return s.tap
	}
	return envTap()
}

func (t *hiddenTap) wants(pos int) bool {
	if t == nil {
		return false
	}
	if t.positions != nil {
		return t.positions[pos]
	}
	return pos == t.pos
}

func layerKindLabel(cfg Config, l int) string {
	if cfg.isLinearAttnLayer(l) {
		return "linear_attention"
	}
	if cfg.IsQwen35Hybrid() {
		return "full_attention"
	}
	return "attention"
}

func (t *hiddenTap) ensureDir() {
	if t.dirReady {
		return
	}
	if err := os.MkdirAll(t.dir, 0o755); err != nil {
		t.reportErr(err)
	}
	t.dirReady = true
}

func (t *hiddenTap) reportErr(err error) {
	if t.err == nil {
		t.err = err
		fmt.Fprintf(os.Stderr, "FAK_HIDDEN_TAP: %v\n", err)
	}
}

func (t *hiddenTap) writeF32(name string, v []float32) {
	t.ensureDir()
	b := make([]byte, len(v)*4)
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(f))
	}
	if err := os.WriteFile(filepath.Join(t.dir, name), b, 0o644); err != nil {
		t.reportErr(err)
	}
}

func (t *hiddenTap) dumpLayer(l int, kind string, x []float32) {
	t.writeF32(fmt.Sprintf("layer_%02d.f32", l), x)
}

func (t *hiddenTap) dumpLogits(pos int, logits []float32) {
	if t == nil || t.logitsPath == "" || len(logits) == 0 {
		return
	}
	type ranked struct {
		id    int
		logit float32
	}
	const topN = 10
	top := make([]ranked, 0, topN)
	for id, value := range logits {
		at := len(top)
		for i := range top {
			if value > top[i].logit || value == top[i].logit && id < top[i].id {
				at = i
				break
			}
		}
		if at >= topN {
			continue
		}
		top = append(top, ranked{})
		copy(top[at+1:], top[at:])
		top[at] = ranked{id: id, logit: value}
		if len(top) > topN {
			top = top[:topN]
		}
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	f, err := os.OpenFile(t.logitsPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		t.reportErr(err)
		return
	}
	defer f.Close()
	for rank, item := range top {
		if _, err := fmt.Fprintf(f, "%d\t%d\t%d\t%.9g\n", pos, rank+1, item.id, item.logit); err != nil {
			t.reportErr(err)
			return
		}
	}
}

func (t *hiddenTap) dumpOp(l int, op string, v []float32) {
	t.writeF32(fmt.Sprintf("layer_%02d_op_%s.f32", l, op), v)
}

func (t *hiddenTap) applySteer(layer, position int, hidden []float32) {
	if t != nil {
		t.steer.Apply(layer, position, hidden)
	}
}

type hiddenTapLayerMeta struct {
	Index int    `json:"index"`
	Kind  string `json:"kind"`
}

type hiddenTapMeta struct {
	Hidden     int                  `json:"hidden"`
	DecodeStep int                  `json:"decode_step"`
	PromptIDs  []int                `json:"prompt_ids,omitempty"`
	Layers     []hiddenTapLayerMeta `json:"layers"`
}

func (t *hiddenTap) writeMeta(cfg Config, hidden, step int) {
	layers := make([]hiddenTapLayerMeta, 0, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		layers = append(layers, hiddenTapLayerMeta{Index: l, Kind: layerKindLabel(cfg, l)})
	}
	m := hiddenTapMeta{Hidden: hidden, DecodeStep: step, PromptIDs: t.promptIDs, Layers: layers}
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		t.reportErr(err)
		return
	}
	t.ensureDir()
	if err := os.WriteFile(filepath.Join(t.dir, "meta.json"), b, 0o644); err != nil {
		t.reportErr(err)
	}
}
