package model

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

type cohereRoutingRow struct {
	name     string
	rowElems int
}

func cohereRoutingFixture(t *testing.T) (Config, map[string]tensorMeta, []byte) {
	t.Helper()
	cfg := cohereOracleCfg(true) // use_qk_norm on: q_norm/k_norm join the rotary axis
	if err := cfg.deriveConfigAxes(configJSONHints{}); err != nil {
		t.Fatalf("deriveConfigAxes: %v", err)
	}
	man, raw := synthBuildRaw(cohereOracleTensors(cfg), func(name string, next func() float32) float32 {
		if isCPUOracleNormWeight(name) {
			return 1 + 0.25*next()
		}
		return synthMatmulFill(name, next)
	})
	return cfg, man, raw
}

func cohereRoutingValues(t *testing.T, man map[string]tensorMeta, raw []byte, name string) []float32 {
	t.Helper()
	meta, ok := man[name]
	if !ok {
		t.Fatalf("fixture tensor %q missing from manifest", name)
	}
	n := meta.Nbytes / 4
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[meta.Offset+i*4:]))
	}
	return out
}

func cohereRoutingHalfSplit(src []float32, hd, rowElems int) []float32 {
	out := make([]float32, len(src))
	half := hd / 2
	groups := len(src) / rowElems / hd
	for g := 0; g < groups; g++ {
		base := g * hd
		for j := 0; j < half; j++ {
			lo := (base + j) * rowElems
			hi := (base + half + j) * rowElems
			copy(out[lo:lo+rowElems], src[(base+2*j)*rowElems:(base+2*j+1)*rowElems])
			copy(out[hi:hi+rowElems], src[(base+2*j+1)*rowElems:(base+2*j+2)*rowElems])
		}
	}
	return out
}

func cohereRoutingRotaryRoster(cfg Config) []cohereRoutingRow {
	var rows []cohereRoutingRow
	for l := 0; l < cfg.NumLayers; l++ {
		rows = append(rows,
			cohereRoutingRow{layerName(l, "self_attn.q_proj.weight"), cfg.HiddenSize},
			cohereRoutingRow{layerName(l, "self_attn.k_proj.weight"), cfg.HiddenSize},
			cohereRoutingRow{layerName(l, "self_attn.q_norm.weight"), 1},
			cohereRoutingRow{layerName(l, "self_attn.k_norm.weight"), 1},
		)
	}
	return rows
}

func cohereRoutingSTTensors(t *testing.T, cfg Config, man map[string]tensorMeta, hf []byte) []stTensor {
	t.Helper()
	var out []stTensor
	for _, st := range cohereOracleTensors(cfg) {
		out = append(out, stTensor{st.name, st.shape, cohereRoutingValues(t, man, hf, st.name)})
	}
	return out
}

func assertCohereRotaryRelayout(t *testing.T, got *Model, cfg Config, man map[string]tensorMeta, hf []byte) {
	t.Helper()
	hd := cfg.HeadDim
	moved := 0
	for _, row := range cohereRoutingRotaryRoster(cfg) {
		if _, ok := man[row.name]; !ok {
			continue
		}
		src := cohereRoutingValues(t, man, hf, row.name)
		want := cohereRoutingHalfSplit(src, hd, row.rowElems)
		if !cohereRoutingSameF32(want, src) {
			moved++
		}
		if !got.has(row.name) {
			t.Fatalf("%s: loaded model has no %s", t.Name(), row.name)
		}
		have := got.tensor(row.name)
		if cohereRoutingSameF32(have, want) {
			continue
		}
		if cohereRoutingSameF32(have, src) {
			t.Fatalf("%s is byte-identical to the HuggingFace checkpoint: the loader did NOT apply the "+
				"Cohere rotary re-layout, so this entry point is calling newModel instead of "+
				"newHFCheckpointModel (cohere_rotary.go). Every position past 0 would rotate q/k with "+
				"the wrong component pairs.", row.name)
		}
		i, a, b := cohereRoutingFirstDiff(have, want)
		t.Fatalf("%s is in neither the half-split nor the checkpoint layout: first difference vs the "+
			"expected half-split order at element %d (have %v, want %v)", row.name, i, a, b)
	}
	if moved == 0 {
		t.Fatal("the re-layout is a no-op on every fixture tensor — this witness cannot distinguish " +
			"newHFCheckpointModel from newModel and is vacuous")
	}
}

func assertCohereRoutingLogits(t *testing.T, got *Model, cfg Config, man map[string]tensorMeta, hf []byte) {
	t.Helper()
	wantMan := make(map[string]tensorMeta, len(man))
	for k, v := range man {
		wantMan[k] = v
	}
	want, err := newHFCheckpointModel(cfg, wantMan, append([]byte(nil), hf...))
	if err != nil {
		t.Fatalf("newHFCheckpointModel(reference): %v", err)
	}
	ids := cohereOracleIDs
	wantLogits := want.Forward(ids)
	haveLogits := got.Forward(ids)
	for pos := range ids {
		if d := cpuOracleMaxAbsDiff(haveLogits.Logits[pos], wantLogits.Logits[pos]); d > 1e-6 {
			t.Fatalf("logits at position %d differ from the newHFCheckpointModel reference by %.3e — "+
				"this entry point is not routed through the HF-checkpoint constructor", pos, d)
		}
	}
}

func cohereRoutingSameF32(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func cohereRoutingFirstDiff(a, b []float32) (int, float32, float32) {
	for i := range a {
		if i >= len(b) {
			return i, a[i], 0
		}
		if a[i] != b[i] {
			return i, a[i], b[i]
		}
	}
	return len(a), 0, 0
}

func cohereRoutingWriteExportDir(t *testing.T, cfg Config, man map[string]tensorMeta, hf []byte) string {
	t.Helper()
	dir := t.TempDir()
	cb, err := json.Marshal(cfg)
	if err != nil {
		t.Fatalf("marshal config: %v", err)
	}
	mb, err := json.Marshal(man)
	if err != nil {
		t.Fatalf("marshal manifest: %v", err)
	}
	for name, body := range map[string][]byte{
		"config.json":   cb,
		"manifest.json": mb,
		"weights.f32":   hf,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), body, 0o644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}
	return dir
}

func cohereRoutingWriteShardedDir(t *testing.T, tensors []stTensor) string {
	t.Helper()
	dir := t.TempDir()
	const shard1, shard2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
	cut := len(tensors) / 2
	if cut == 0 || cut == len(tensors) {
		t.Fatalf("fixture has %d tensors, too few to shard", len(tensors))
	}
	weightMap := map[string]string{}
	for _, part := range []struct {
		file string
		ts   []stTensor
	}{{shard1, tensors[:cut]}, {shard2, tensors[cut:]}} {
		writeSafetensorsShard(t, filepath.Join(dir, part.file), part.ts)
		for _, ts := range part.ts {
			weightMap[ts.name] = part.file
		}
	}
	ib, err := json.Marshal(map[string]any{
		"metadata":   map[string]any{"total_size": 0},
		"weight_map": weightMap,
	})
	if err != nil {
		t.Fatalf("marshal index: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), ib, 0o644); err != nil {
		t.Fatalf("write index: %v", err)
	}
	return dir
}

func TestCohereHFLoadersRouteThroughHFCheckpointModel(t *testing.T) {
	cfg, man, hf := cohereRoutingFixture(t)
	if !cfg.usesCohereInterleavedRope() {
		t.Fatal("fixture config is not on the Cohere interleaved-rope lineage; the witness would be vacuous")
	}
	tensors := cohereRoutingSTTensors(t, cfg, man, hf)

	for _, tc := range []struct {
		name string
		load func(t *testing.T) *Model
	}{
		{
			name: "LoadSafetensors",
			load: func(t *testing.T) *Model {
				path := filepath.Join(t.TempDir(), "model.safetensors")
				writeSafetensorsShard(t, path, tensors)
				m, err := LoadSafetensors(path, cfg)
				if err != nil {
					t.Fatalf("LoadSafetensors: %v", err)
				}
				return m
			},
		},
		{
			name: "LoadSafetensorsDir",
			load: func(t *testing.T) *Model {
				m, err := LoadSafetensorsDir(cohereRoutingWriteShardedDir(t, tensors), cfg)
				if err != nil {
					t.Fatalf("LoadSafetensorsDir: %v", err)
				}
				return m
			},
		},
		{
			name: "Load",
			load: func(t *testing.T) *Model {
				m, err := Load(cohereRoutingWriteExportDir(t, cfg, man, hf))
				if err != nil {
					t.Fatalf("Load: %v", err)
				}
				if m.Cfg.HeadDim != cfg.HeadDim || m.Cfg.NumHeads != cfg.NumHeads ||
					m.Cfg.NumKVHeads != cfg.NumKVHeads || m.Cfg.QKNorm != cfg.QKNorm ||
					m.Cfg.QKNormPerHeadWeight != cfg.QKNormPerHeadWeight ||
					m.Cfg.LayerNorm != cfg.LayerNorm || m.Cfg.LogitScale != cfg.LogitScale ||
					m.Cfg.BlockTopology != cfg.BlockTopology {
					t.Fatalf("Load decoded a different config than the fixture: got %+v", m.Cfg)
				}
				return m
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := tc.load(t)
			assertCohereRotaryRelayout(t, m, cfg, man, hf)
			assertCohereRoutingLogits(t, m, cfg, man, hf)
		})
	}
}
