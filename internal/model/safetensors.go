package model

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// This file closes an honesty gap the adversarial review caught: weights.go reads a
// torch-DECODED weights.f32, so the bf16->f32 decode is done in Python, not Go —
// "Go diffs torch's decode against itself" is a tautology. Here is a pure-Go
// safetensors reader + bf16/f16->f32 decoder, so the WEIGHTS are Go-authored too.
// Its witness (safetensors_test.go) is bitwise equality to the torch export: bf16->f32
// is a lossless 16-bit widening, and f16->f32 is the exact IEEE-754 half widening
// production fp16 checkpoints need.

type stEntry struct {
	Dtype       string `json:"dtype"`
	Shape       []int  `json:"shape"`
	DataOffsets []int  `json:"data_offsets"` // [start, end) into the data buffer
}

type safetensorsFile struct {
	r        io.ReaderAt
	closer   io.Closer
	hdr      map[string]json.RawMessage
	dataBase int64
	size     int64
	// data is the read-only memory-mapped file bytes when the file was opened via mmap, else
	// nil. When set, tensorBytes returns a zero-copy slice into it instead of a per-tensor
	// heap ReadAt, so a single-file checkpoint is never fully resident in the process heap.
	data []byte
}

// unmarshalUniqueJSON preserves encoding/json's syntax, depth and destination
// checks, but rejects repeated object keys before map decoding can hide them.
// The key walk is shared by tensor headers, shard indices and quantization
// metadata. It retains only keys of currently open objects, not a decoded tree.
func unmarshalUniqueJSON(raw []byte, dst any) error {
	if !json.Valid(raw) {
		return json.Unmarshal(raw, dst)
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	// Numbers in ignored metadata need not fit in float64. Only the destination
	// decoder may impose a numeric type/range, as it did before this key check.
	d.UseNumber()
	var value func() error
	value = func() error {
		token, err := d.Token()
		if err != nil {
			return err
		}
		switch token {
		case json.Delim('{'):
			seen := map[string]bool{}
			for d.More() {
				key, err := d.Token()
				if err != nil {
					return err
				}
				name, ok := key.(string)
				if !ok || seen[name] {
					return fmt.Errorf("duplicate or invalid field %v", key)
				}
				seen[name] = true
				if err := value(); err != nil {
					return err
				}
			}
			_, err = d.Token()
			return err
		case json.Delim('['):
			for d.More() {
				if err := value(); err != nil {
					return err
				}
			}
			_, err = d.Token()
			return err
		}
		return nil
	}
	if err := value(); err != nil {
		return err
	}
	return json.Unmarshal(raw, dst)
}

// openSafetensorsFile opens a single-file safetensors checkpoint, preferring a read-only
// memory map (zero-copy per-tensor slices, the whole file never resident in the process heap)
// and falling back to os.Open + per-tensor ReadAt where mmap is unavailable or fails. Both
// paths produce a byte-identical decode (TestLoadSafetensorsMmapMatchesReadFile).
func openSafetensorsFile(path string) (*safetensorsFile, error) {
	if sf, err := openSafetensorsFileMmap(path); err == nil {
		return sf, nil
	}
	return openSafetensorsFileReadAt(path)
}

// openSafetensorsFileMmap forces the memory-mapped path; it returns errMmapUnsupported (or a
// header-parse error) when the file cannot be mapped/parsed, never silently falling back.
func openSafetensorsFileMmap(path string) (*safetensorsFile, error) {
	data, closer, err := mmapOpen(path)
	if err != nil {
		return nil, err
	}
	return newSafetensorsFileMmap(data, closer)
}

// openSafetensorsFileReadAt forces the portable os.Open + ReadAt path (one transient tensor
// buffer at a time, never the whole file). This is the fallback used on platforms without an
// mmap impl and the historical behaviour the mmap path is proven byte-identical against.
func openSafetensorsFileReadAt(path string) (*safetensorsFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	return newSafetensorsFile(f, st.Size(), f)
}

// newSafetensorsFileMmap parses the header out of the mapped bytes and records them so
// tensorBytes can return zero-copy slices. closer munmaps the region; newSafetensorsFile
// closes it on a header-parse error, so there is no leak on the error path.
func newSafetensorsFileMmap(data []byte, closer io.Closer) (*safetensorsFile, error) {
	sf, err := newSafetensorsFile(bytes.NewReader(data), int64(len(data)), closer)
	if err != nil {
		return nil, err
	}
	sf.data = data
	return sf, nil
}

func newSafetensorsFile(r io.ReaderAt, size int64, closer io.Closer) (*safetensorsFile, error) {
	if size < 8 {
		if closer != nil {
			_ = closer.Close()
		}
		return nil, fmt.Errorf("safetensors: short file")
	}
	var lenBuf [8]byte
	if _, err := r.ReadAt(lenBuf[:], 0); err != nil {
		if closer != nil {
			_ = closer.Close()
		}
		return nil, fmt.Errorf("safetensors: header length: %w", err)
	}
	hlen := binary.LittleEndian.Uint64(lenBuf[:])
	if hlen > uint64(size-8) {
		if closer != nil {
			_ = closer.Close()
		}
		return nil, fmt.Errorf("safetensors: header overruns file")
	}
	maxInt := int64(^uint(0) >> 1)
	if int64(hlen) > maxInt {
		if closer != nil {
			_ = closer.Close()
		}
		return nil, fmt.Errorf("safetensors: header too large")
	}
	header := make([]byte, int(hlen))
	if _, err := r.ReadAt(header, 8); err != nil {
		if closer != nil {
			_ = closer.Close()
		}
		return nil, fmt.Errorf("safetensors: header read: %w", err)
	}
	var hdr map[string]json.RawMessage
	if err := unmarshalUniqueJSON(header, &hdr); err != nil {
		if closer != nil {
			_ = closer.Close()
		}
		return nil, fmt.Errorf("safetensors: header json: %w", err)
	}
	return &safetensorsFile{r: r, closer: closer, hdr: hdr, dataBase: 8 + int64(hlen), size: size}, nil
}

// Close releases the underlying file or memory map (munmap on the mmap path, file
// close otherwise); it is a no-op when the file holds no closer.
func (sf *safetensorsFile) Close() error {
	if sf.closer == nil {
		return nil
	}
	return sf.closer.Close()
}

func (sf *safetensorsFile) tensorBytes(e stEntry) ([]byte, error) {
	start, end, err := safetensorsDataBounds(sf.dataBase, sf.size, e)
	if err != nil {
		return nil, err
	}
	n := end - start
	maxInt := int64(^uint(0) >> 1)
	if n > maxInt {
		return nil, fmt.Errorf("safetensors: tensor too large")
	}
	if sf.data != nil {
		// Zero-copy: slice directly into the read-only mmap. safetensorsDataBounds already
		// proved [start,end) is within the file, so len(sf.data)==sf.size makes this in-range.
		// The three-index cap stops any downstream append from scribbling past this tensor
		// into the next one's bytes. Every consumer only READS this slice (decoding/quantizing
		// into freshly-allocated owned memory) before the next tensor, so the source is freed
		// before the next — the single-file analogue of LoadSafetensorsQuantDir's per-shard free.
		return sf.data[start:end:end], nil
	}
	b := make([]byte, int(n))
	if _, err := sf.r.ReadAt(b, start); err != nil {
		return nil, fmt.Errorf("safetensors: tensor read: %w", err)
	}
	return b, nil
}

func parseSafetensorsHeader(buf []byte) (map[string]json.RawMessage, int, error) {
	if len(buf) < 8 {
		return nil, 0, fmt.Errorf("safetensors: short file")
	}
	hlen := binary.LittleEndian.Uint64(buf[:8])
	if hlen > uint64(len(buf)-8) {
		return nil, 0, fmt.Errorf("safetensors: header overruns file")
	}
	maxInt := int64(^uint(0) >> 1)
	if int64(hlen) > maxInt {
		return nil, 0, fmt.Errorf("safetensors: header too large")
	}
	var hdr map[string]json.RawMessage
	if err := unmarshalUniqueJSON(buf[8:8+int(hlen)], &hdr); err != nil {
		return nil, 0, fmt.Errorf("safetensors: header json: %w", err)
	}
	return hdr, 8 + int(hlen), nil
}

func safetensorsTensorNames(hdr map[string]json.RawMessage) []string {
	names := make([]string, 0, len(hdr))
	for name := range hdr {
		if name == "__metadata__" {
			continue
		}
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func safetensorsTiedHeader(hdr map[string]json.RawMessage) bool {
	_, hasHead := hdr["lm_head.weight"]
	return !hasHead
}

func safetensorsDataBounds(dataBase, fileSize int64, e stEntry) (int64, int64, error) {
	if len(e.DataOffsets) != 2 {
		return 0, 0, fmt.Errorf("safetensors: malformed data_offsets")
	}
	relStart, relEnd := int64(e.DataOffsets[0]), int64(e.DataOffsets[1])
	if relStart < 0 || relEnd < relStart {
		return 0, 0, fmt.Errorf("safetensors: malformed data_offsets")
	}
	dataLen := fileSize - dataBase
	if relEnd > dataLen {
		return 0, 0, fmt.Errorf("safetensors: tensor data overruns file")
	}
	return dataBase + relStart, dataBase + relEnd, nil
}

func safetensorsBufferBytes(buf []byte, dataBase int, e stEntry) ([]byte, error) {
	start, end, err := safetensorsDataBounds(int64(dataBase), int64(len(buf)), e)
	if err != nil {
		return nil, err
	}
	return buf[int(start):int(end)], nil
}

func decodeSafetensorF32(name string, e stEntry, src []byte) ([]byte, error) {
	switch e.Dtype {
	case "BF16":
		if len(src)%2 != 0 {
			return nil, fmt.Errorf("safetensors: bf16 byte length is odd for %s", name)
		}
		return decodeBF16(src), nil
	case "F16":
		if len(src)%2 != 0 {
			return nil, fmt.Errorf("safetensors: f16 byte length is odd for %s", name)
		}
		return decodeF16(src), nil
	case "F32":
		if len(src)%4 != 0 {
			return nil, fmt.Errorf("safetensors: f32 byte length is not divisible by 4 for %s", name)
		}
		return src, nil
	default:
		return nil, fmt.Errorf("safetensors: unsupported dtype %q for %s", e.Dtype, name)
	}
}

// LoadSafetensors reads a HuggingFace .safetensors file in Go (header + bf16 decode),
// streaming one source tensor at a time into the resident f32 Model. No torch in the loop.
// Tied embeddings are handled by Model.lmHead (no lm_head tensor in the file).
func LoadSafetensors(path string, cfg Config) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	sf, err := openSafetensorsFile(path)
	if err != nil {
		return nil, err
	}
	defer sf.Close()
	return loadSafetensorsFile(sf, cfg)
}

// LoadSafetensorsDir loads a HuggingFace snapshot directory. If the directory has a
// model.safetensors.index.json weight map, each shard is streamed into the same packed f32
// Model representation as LoadSafetensors; otherwise it falls back to model.safetensors.
func LoadSafetensorsDir(dir string, cfg Config) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	if raw := strings.TrimSpace(os.Getenv("FAK_MODEL_DRAFT_SHARD_FILTER")); raw != "" {
		var wanted []string
		for _, part := range strings.Split(raw, ",") {
			if p := strings.TrimSpace(part); p != "" {
				wanted = append(wanted, p)
			}
		}
		if len(wanted) > 0 {
			return loadSafetensorsDirFiltered(dir, cfg, openSafetensorsFile, wanted)
		}
	}
	return loadSafetensorsDir(dir, cfg, openSafetensorsFile)
}

func LoadSafetensorsDirFiltered(dir string, cfg Config, wanted []string) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	return loadSafetensorsDirFiltered(dir, cfg, openSafetensorsFile, wanted)
}

// safetensorsIndexShards reads a model.safetensors.index.json at idxPath and returns the
// SORTED set of distinct shard files it references plus the raw name->shard weight map (so
// callers can derive whole-model properties such as the tied-head bit from the weight names).
// It is the shared index-discovery step for the f32 (loadSafetensorsDir) and quant
// (loadSafetensorsQuantDir) shard loaders.
func safetensorsIndexShards(idxPath string) (shards []string, weightMap map[string]string, err error) {
	ib, err := os.ReadFile(idxPath)
	if err != nil {
		return nil, nil, err
	}
	var index struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := unmarshalUniqueJSON(ib, &index); err != nil {
		return nil, nil, fmt.Errorf("safetensors index: %w", err)
	}
	shardSet := map[string]bool{}
	for _, shard := range index.WeightMap {
		shardSet[shard] = true
	}
	shards = make([]string, 0, len(shardSet))
	for shard := range shardSet {
		shards = append(shards, shard)
	}
	sort.Strings(shards)
	return shards, index.WeightMap, nil
}

// safetensorsShardSelection is the outcome of narrowing a safetensors index's weight map
// to the shards a partial load actually needs.
type safetensorsShardSelection struct {
	// Shards is the sorted, minimal set of shard files that hold at least one wanted key.
	Shards []string
	// Missing lists the wanted keys/prefixes that matched no index entry, sorted. A
	// non-empty Missing means the caller asked for weights the checkpoint does not carry;
	// the loader reports it rather than silently loading a model with holes.
	Missing []string
}

// selectSafetensorsShards narrows a safetensors index weight map (tensor name -> shard
// file) to the minimal set of shard files that hold a wanted key. A wanted entry matches
// an index key when it equals the key or is a prefix of it, so a draft's "mtp.0." prefix
// draft/MTP load opens only the shards holding draft keys instead of every shard of a
// large index, while the full-load path is untouched.
//
// An empty or nil wanted set selects EVERY shard, so the full-load path is byte-for-byte
// unchanged. Wanted entries that match no index key are returned in Missing rather than
// silently dropped.
func selectSafetensorsShards(weightMap map[string]string, wanted []string) safetensorsShardSelection {
	if len(wanted) == 0 {
		seen := make(map[string]bool, len(weightMap))
		shards := make([]string, 0, len(weightMap))
		for _, shard := range weightMap {
			if !seen[shard] {
				seen[shard] = true
				shards = append(shards, shard)
			}
		}
		sort.Strings(shards)
		return safetensorsShardSelection{Shards: shards}
	}
	shardSet := map[string]bool{}
	matched := make([]bool, len(wanted))
	for name, shard := range weightMap {
		for i, w := range wanted {
			if name == w || strings.HasPrefix(name, w) {
				shardSet[shard] = true
				matched[i] = true
			}
		}
	}
	shards := make([]string, 0, len(shardSet))
	for shard := range shardSet {
		shards = append(shards, shard)
	}
	sort.Strings(shards)
	var missing []string
	for i, w := range wanted {
		if !matched[i] {
			missing = append(missing, w)
		}
	}
	sort.Strings(missing)
	return safetensorsShardSelection{Shards: shards, Missing: missing}
}

func loadSafetensorsDir(dir string, cfg Config, open safetensorsFileOpener) (*Model, error) {
	return loadSafetensorsDirFiltered(dir, cfg, open, nil)
}

// loadSafetensorsDirFiltered is loadSafetensorsDir with a wanted-key filter. When wanted
// is non-empty only the shards holding a wanted key are opened (the draft/MTP load path),
// so a checkpoint whose draft keys concentrate in a few shards never opens the rest. A
// nil/empty wanted set opens every shard, so the full-load path is unchanged. The
// whole-model derivation still sees the full index; only the OPEN set is filtered.
func loadSafetensorsDirFiltered(dir string, cfg Config, open safetensorsFileOpener, wanted []string) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	if _, err := os.Stat(idxPath); err != nil {
		return loadSafetensorsFilePath(filepath.Join(dir, "model.safetensors"), cfg, open)
	}
	shards, weightMap, err := safetensorsIndexShards(idxPath)
	if err != nil {
		return nil, err
	}
	sel := selectSafetensorsShards(weightMap, wanted)
	if len(sel.Missing) > 0 {
		return nil, fmt.Errorf("safetensors: wanted keys absent from index: %s", strings.Join(sel.Missing, ", "))
	}
	shards = sel.Shards

	man := map[string]tensorMeta{}
	var raw []byte
	off := 0
	for _, shard := range shards {
		sf, err := open(filepath.Join(dir, shard))
		if err != nil {
			return nil, fmt.Errorf("shard %s: %w", shard, err)
		}
		err = func() error {
			defer sf.Close()
			return appendSafetensorsFileInto(sf, man, &raw, &off, cfg)
		}()
		if err != nil {
			return nil, fmt.Errorf("shard %s: %w", shard, err)
		}
	}
	// HF layout in, so the Cohere rotary re-layout applies here (cohere_rotary.go); the
	// GGUF loader calls newModel directly because ggufload already normalized its side.
	return newHFCheckpointModel(cfg, man, raw)
}

func loadSafetensorsFilePath(path string, cfg Config, open safetensorsFileOpener) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	sf, err := open(path)
	if err != nil {
		return nil, err
	}
	defer sf.Close()
	return loadSafetensorsFile(sf, cfg)
}

func loadSafetensorsFile(sf *safetensorsFile, cfg Config) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	// Decode every tensor into one packed f32 buffer + manifest, mirroring the torch
	// export's layout (offset = running byte position) so Model.tensor works as-is.
	man := map[string]tensorMeta{}
	var raw []byte
	off := 0
	if err := appendSafetensorsFileInto(sf, man, &raw, &off, cfg); err != nil {
		return nil, err
	}
	return newHFCheckpointModel(cfg, man, raw)
}

// RetainMTP is the GLM-5.2 self-speculation substrate scaffold flag (#3078/#3197). When false
// (the default) the load path DROPS the multi-token-prediction ("mtp.") head exactly as before,
// so every non-scaffold load is byte-identical. When set, the mtp head is RETAINED at load — its
// tensors survive skipLoadTensor / quantSourceTensorName so the spec-decode verify pass can reach
// them — while the vision tower is always still dropped. It is a package-level opt-in toggle
// (deliberately global, so both the safetensors and GGUF loaders read a single source of truth
// without a config.go struct change); tests set it and reset it with defer. Promote it to a
// per-load model.Config field once the forward wiring lands and config.go is in scope.
var RetainMTP bool

func init() {
	if strings.ToLower(strings.TrimSpace(os.Getenv("FAK_SPECULATIVE"))) == "mtp" || strings.ToLower(strings.TrimSpace(os.Getenv("SPECULATIVE"))) == "mtp" {
		RetainMTP = true
	}
}

// SetRetainMTP sets the package-level RetainMTP toggle.
func SetRetainMTP(retain bool) {
	RetainMTP = retain
}

// shouldRetainMTP reports whether MTP head tensors should be retained at load.
// It returns true if RetainMTP is true, or if strings.ToLower(strings.TrimSpace(os.Getenv("FAK_SPECULATIVE"))) == "mtp"
// or strings.ToLower(strings.TrimSpace(os.Getenv("SPECULATIVE"))) == "mtp".
func shouldRetainMTP(cfg Config) bool {
	if RetainMTP {
		return true
	}
	if strings.ToLower(strings.TrimSpace(os.Getenv("FAK_SPECULATIVE"))) == "mtp" || strings.ToLower(strings.TrimSpace(os.Getenv("SPECULATIVE"))) == "mtp" {
		RetainMTP = true
		return true
	}
	return false
}

// skipLoadTensor drops tensors the text forward never reads BEFORE they are decoded into
// the f32 buffer. For Qwen3.5/Qwen3-Next that is the vision tower ("model.visual.") and the
// multi-token-prediction head ("mtp."), which together would otherwise expand to several
// GB of f32 and OOM the load on a memory-tight box. The same two tensor families exist in
// GLM-5.2 (glm_moe_dsa): a multimodal vision encoder and an MTP head for speculative
// decoding, neither read by the text causal-LM forward pass, so the skip is generalized to
// any model whose config marks it mtp-bearing. No-op for a plain Llama/Qwen dense checkpoint.
// The vision tower is always dropped; the mtp head is dropped unless shouldRetainMTP retains it.
func skipLoadTensor(cfg Config, name string) bool {
	if !cfg.dropsMtpAndVisualAtLoad() {
		return false
	}
	if strings.HasPrefix(name, "model.visual.") {
		return true
	}
	if strings.HasPrefix(name, "mtp.") {
		return !shouldRetainMTP(cfg)
	}
	return false
}

// dropsMtpAndVisualAtLoad reports whether the load path should drop the vision tower and
// MTP-head tensors before decoding. True for Qwen3.5/Qwen3-Next hybrid checkpoints (the
// original OOM-avoidance gate), for GLM-family checkpoints, and for MiniMax-M3, which
// carry a multimodal vision encoder plus an MTP speculative-decoding head that the text
// forward never reads. False for every dense Llama/Qwen/Mistral/etc. checkpoint, so the
// load path there is unchanged.
func (c Config) dropsMtpAndVisualAtLoad() bool {
	return c.IsQwen35Hybrid() || c.isQwen35TextFamily() || c.isGLM() || c.isMiniMax() || c.HasMTPHead()
}

func appendSafetensorsFileInto(sf *safetensorsFile, man map[string]tensorMeta, raw *[]byte, off *int, cfg Config) error {
	names := safetensorsTensorNames(sf.hdr)
	// Pre-size the f32 buffer to the exact decoded total so the per-tensor appends never
	// reallocate. Without this, append's grow-and-copy transiently holds two copies of a
	// multi-GB buffer and OOMs the load on a memory-tight box: a dense Qwen2.5-1.5B
	// (~6.2 GB f32) reached 15.8 GB RSS and was OOM-killed under WSL's 15 GB. A header whose
	// total passes f32ExpansionLimit must alias data_offsets; it skips the pre-size and falls
	// back to append growth instead of reserving more than the file can decode to.
	if need, ok := safetensorsF32AppendBytes(sf, cfg, names, sf.f32ExpansionLimit()); ok &&
		need <= math.MaxInt-len(*raw) && cap(*raw)-len(*raw) < need {
		grown := make([]byte, len(*raw), len(*raw)+need)
		copy(grown, *raw)
		*raw = grown
	}
	consumed := map[string]bool{}
	for _, name := range names {
		if consumed[name] {
			continue
		}
		if skipLoadTensor(cfg, name) {
			continue
		}
		if _, ok := man[name]; ok {
			return fmt.Errorf("safetensors: duplicate tensor %s", name)
		}
		if strings.HasSuffix(name, "_blocks") {
			base := strings.TrimSuffix(name, "_blocks")
			scaleName := base + "_scales"
			scaleRaw, ok := sf.hdr[scaleName]
			if ok {
				var blockEntry, scaleEntry stEntry
				if err := json.Unmarshal(sf.hdr[name], &blockEntry); err != nil {
					return fmt.Errorf("safetensors: entry %s: %w", name, err)
				}
				if err := json.Unmarshal(scaleRaw, &scaleEntry); err != nil {
					return fmt.Errorf("safetensors: entry %s: %w", scaleName, err)
				}
				blocks, err := sf.tensorBytes(blockEntry)
				if err != nil {
					return fmt.Errorf("safetensors: tensor %s: %w", name, err)
				}
				scales, err := sf.tensorBytes(scaleEntry)
				if err != nil {
					return fmt.Errorf("safetensors: tensor %s: %w", scaleName, err)
				}
				f32, shape, err := decodeMXFP4Blocks(base, blockEntry, scaleEntry, blocks, scales)
				if err != nil {
					return err
				}
				if _, ok := man[base]; ok {
					return fmt.Errorf("safetensors: duplicate tensor %s", base)
				}
				man[base] = tensorMeta{Dtype: "f32", Shape: shape, Offset: *off, Nbytes: len(f32)}
				*raw = append(*raw, f32...)
				*off += len(f32)
				consumed[name] = true
				consumed[scaleName] = true
				continue
			}
		}
		// FP8 e4m3 128x128 block-scale weight paired with a `weight_scale_inv` companion —
		// the DeepSeek-V3/V4 / GLM-FP8 layout (#4360). Gate on the cheap map lookup for the
		// companion (no per-tensor unmarshal on the common non-fp8 path); only then confirm
		// the weight is F8_E4M3 and decode per-128x128 tile to f32, consuming the scale so it
		// is not loaded as a spurious standalone tensor. Sorted name order guarantees the
		// weight is visited before its `_scale_inv` companion, so the consume always lands.
		if scaleRaw, ok := sf.hdr[name+"_scale_inv"]; ok {
			var we stEntry
			if err := json.Unmarshal(sf.hdr[name], &we); err != nil {
				return fmt.Errorf("safetensors: entry %s: %w", name, err)
			}
			if we.Dtype == "F8_E4M3" {
				scaleName := name + "_scale_inv"
				var scaleEntry stEntry
				if err := json.Unmarshal(scaleRaw, &scaleEntry); err != nil {
					return fmt.Errorf("safetensors: entry %s: %w", scaleName, err)
				}
				weightBytes, err := sf.tensorBytes(we)
				if err != nil {
					return fmt.Errorf("safetensors: tensor %s: %w", name, err)
				}
				scaleBytes, err := sf.tensorBytes(scaleEntry)
				if err != nil {
					return fmt.Errorf("safetensors: tensor %s: %w", scaleName, err)
				}
				scaleF32, err := decodeSafetensorF32(scaleName, scaleEntry, scaleBytes)
				if err != nil {
					return err
				}
				f32, shape, err := decodeFP8BlockScaleTensor(name, we.Shape, weightBytes, scaleF32)
				if err != nil {
					return err
				}
				man[name] = tensorMeta{Dtype: "f32", Shape: shape, Offset: *off, Nbytes: len(f32)}
				*raw = append(*raw, f32...)
				*off += len(f32)
				consumed[scaleName] = true
				continue
			}
		}
		if skipped, err := decodeAppendF32Tensor(sf, name, man, raw, off); err != nil {
			return err
		} else if skipped {
			continue
		}
	}
	return nil
}

// safetensorsF32AppendBytes returns the f32 bytes appendSafetensorsFileInto's decode loop
// appends for sf, mirroring its skips and its MXFP4 (_blocks+_scales) and FP8
// (weight+_scale_inv) pairings. A tensor counts only when its in-file payload matches its
// declared geometry; a malformed tensor counts zero and the decode loop returns its error in
// tensor order (fak#12603). Per-tensor checks cannot see data_offsets that alias one span, so
// ok is false once the total passes limit and the caller skips the pre-size.
func safetensorsF32AppendBytes(sf *safetensorsFile, cfg Config, names []string, limit int) (int, bool) {
	total := 0
	consumed := map[string]bool{}
	for _, name := range names {
		if consumed[name] || skipLoadTensor(cfg, name) {
			continue
		}
		var e stEntry
		if json.Unmarshal(sf.hdr[name], &e) != nil {
			continue
		}
		n := 0
		scalesName := strings.TrimSuffix(name, "_blocks") + "_scales"
		_, mxfp4 := sf.hdr[scalesName]
		_, fp8 := sf.hdr[name+"_scale_inv"]
		switch {
		case strings.HasSuffix(name, "_blocks") && mxfp4:
			consumed[scalesName] = true
			var scales stEntry
			if json.Unmarshal(sf.hdr[scalesName], &scales) == nil {
				n = sf.mxfp4F32Bytes(e, scales)
			}
		case fp8 && e.Dtype == "F8_E4M3":
			consumed[name+"_scale_inv"] = true
			n = sf.fp8F32Bytes(e)
		case !skipSafetensorsTensor(name, e):
			n = sf.plainF32Bytes(e)
		}
		if n > limit-total {
			return 0, false
		}
		total += n
	}
	return total, true
}

// f32ExpansionLimit bounds the f32 bytes disjoint tensors can decode to: 8x the payload, the
// widest expansion (an MXFP4 byte holds two values that each become a 4-byte f32).
func (sf *safetensorsFile) f32ExpansionLimit() int {
	payload := sf.size - sf.dataBase
	if payload <= 0 {
		return 0
	}
	if payload > int64(math.MaxInt/8) {
		return math.MaxInt
	}
	return int(payload) * 8
}

// payloadLen is e's in-file payload byte count; false when tensorBytes would refuse it.
func (sf *safetensorsFile) payloadLen(e stEntry) (int, bool) {
	start, end, err := safetensorsDataBounds(sf.dataBase, sf.size, e)
	if err != nil || end-start > int64(math.MaxInt) {
		return 0, false
	}
	return int(end - start), true
}

func (sf *safetensorsFile) plainF32Bytes(e stEntry) int {
	want, ok := safetensorsShapeBytes(e)
	if got, inFile := sf.payloadLen(e); !ok || !inFile || got != want {
		return 0
	}
	elems, _ := checkedShapeProduct(e.Shape...)
	n, _ := checkedShapeProduct(elems, 4)
	return n
}

func (sf *safetensorsFile) mxfp4F32Bytes(blocks, scales stEntry) int {
	if blocks.Dtype != "U8" || scales.Dtype != "U8" || len(blocks.Shape) != 4 {
		return 0
	}
	for _, dim := range blocks.Shape {
		if dim <= 0 {
			return 0
		}
	}
	if !sameShape(scales.Shape, blocks.Shape[:3]) {
		return 0
	}
	blockElems, okB := checkedShapeProduct(blocks.Shape...)
	scaleElems, okS := checkedShapeProduct(blocks.Shape[:3]...)
	gotB, inB := sf.payloadLen(blocks)
	gotS, inS := sf.payloadLen(scales)
	if !okB || !okS || !inB || !inS || gotB != blockElems || gotS != scaleElems {
		return 0
	}
	n, _ := checkedShapeProduct(blockElems, 2, 4) // two E2M1 values per byte, f32 each
	return n
}

func (sf *safetensorsFile) fp8F32Bytes(w stEntry) int {
	if len(w.Shape) != 2 || w.Shape[0] <= 0 || w.Shape[1] <= 0 {
		return 0
	}
	elems, ok := checkedShapeProduct(w.Shape...)
	if got, inFile := sf.payloadLen(w); !ok || !inFile || got != elems {
		return 0
	}
	n, _ := checkedShapeProduct(elems, 4)
	return n
}

func skipSafetensorsTensor(name string, e stEntry) bool {
	return e.Dtype == "U8" &&
		strings.HasPrefix(name, "gpt_neox.layers.") &&
		strings.HasSuffix(name, ".attention.bias")
}

// decodeAppendF32Tensor parses tensor `name`'s safetensors entry, decodes its bytes
// to f32, and appends it into (man, raw, off) as a flat-f32 tensor — the common tail
// of the per-file load loops. It returns skipped=true (with no store) when the entry
// is one skipSafetensorsTensor drops, so the caller can `continue`.
func decodeAppendF32Tensor(sf *safetensorsFile, name string, man map[string]tensorMeta, raw *[]byte, off *int) (skipped bool, err error) {
	var e stEntry
	if err := json.Unmarshal(sf.hdr[name], &e); err != nil {
		return false, fmt.Errorf("safetensors: entry %s: %w", name, err)
	}
	if skipSafetensorsTensor(name, e) {
		return true, nil
	}
	src, err := sf.tensorBytes(e)
	if err != nil {
		return false, fmt.Errorf("safetensors: tensor %s: %w", name, err)
	}
	// Reject a tensor whose declared geometry disagrees with its payload length before it
	// is stored under the declared shape: a header can claim shape [16 32] F32 (2048 bytes)
	// while data_offsets cover only part of that, and decoding the short payload as the full
	// shape turns a malformed checkpoint into a later out-of-bounds index (fak#12603). Dtypes
	// this loader cannot size-check fall through to decodeSafetensorF32's dtype error.
	if safetensorsWidthKnown(e.Dtype) {
		want, ok := safetensorsShapeBytes(e)
		if !ok {
			return false, fmt.Errorf("safetensors: tensor %s shape %v overflows element count", name, e.Shape)
		}
		if len(src) != want {
			return false, fmt.Errorf("safetensors: tensor %s shape %v %s implies %d bytes, payload has %d", name, e.Shape, e.Dtype, want, len(src))
		}
	}
	f32, err := decodeSafetensorF32(name, e, src)
	if err != nil {
		return false, err
	}
	man[name] = tensorMeta{Dtype: "f32", Shape: append([]int(nil), e.Shape...), Offset: *off, Nbytes: len(f32)}
	*raw = append(*raw, f32...)
	*off += len(f32)
	return false, nil
}

// safetensorsWidthKnown reports whether dtype has a fixed element width this loader can
// size-check (BF16/F16/F32), distinguishing an unknown dtype from a shape that overflows.
func safetensorsWidthKnown(dtype string) bool {
	switch dtype {
	case "BF16", "F16", "F32":
		return true
	default:
		return false
	}
}

// safetensorsShapeBytes returns the payload byte count implied by a tensor entry's declared
// dtype and shape. ok is false when the shape product overflows int or the dtype has no fixed
// element width here (callers decide separately whether that is an error).
func safetensorsShapeBytes(e stEntry) (int, bool) {
	var width int
	switch e.Dtype {
	case "BF16", "F16":
		width = 2
	case "F32":
		width = 4
	default:
		return 0, false
	}
	elems, ok := checkedShapeProduct(e.Shape...)
	if !ok {
		return 0, false
	}
	return elems * width, true
}

var mxfp4Values = [16]float32{
	0, 0.5, 1, 1.5, 2, 3, 4, 6,
	float32(math.Copysign(0, -1)), -0.5, -1, -1.5, -2, -3, -4, -6,
}

func decodeMXFP4Blocks(name string, blocksEntry, scalesEntry stEntry, blocks, scales []byte) ([]byte, []int, error) {
	if blocksEntry.Dtype != "U8" {
		return nil, nil, fmt.Errorf("safetensors: MXFP4 blocks %s dtype %q, want U8", name, blocksEntry.Dtype)
	}
	if scalesEntry.Dtype != "U8" {
		return nil, nil, fmt.Errorf("safetensors: MXFP4 scales %s dtype %q, want U8", name, scalesEntry.Dtype)
	}
	if len(blocksEntry.Shape) != 4 {
		return nil, nil, fmt.Errorf("safetensors: MXFP4 blocks %s shape %v, want rank-4 [E,R,G,B]", name, blocksEntry.Shape)
	}
	E, R, G, B := blocksEntry.Shape[0], blocksEntry.Shape[1], blocksEntry.Shape[2], blocksEntry.Shape[3]
	for _, dim := range []int{E, R, G, B} {
		if dim <= 0 {
			return nil, nil, fmt.Errorf("safetensors: MXFP4 blocks %s shape %v has invalid dimension %d", name, blocksEntry.Shape, dim)
		}
	}
	if !sameShape(scalesEntry.Shape, []int{E, R, G}) {
		return nil, nil, fmt.Errorf("safetensors: MXFP4 scales %s shape %v, want %v", name, scalesEntry.Shape, []int{E, R, G})
	}
	blockElems, ok := checkedShapeProduct(E, R, G, B)
	if !ok {
		return nil, nil, fmt.Errorf("safetensors: MXFP4 blocks %s shape %v overflows element count", name, blocksEntry.Shape)
	}
	scaleElems, ok := checkedShapeProduct(E, R, G)
	if !ok {
		return nil, nil, fmt.Errorf("safetensors: MXFP4 scales %s shape %v overflows element count", name, scalesEntry.Shape)
	}
	if len(blocks) != blockElems {
		return nil, nil, fmt.Errorf("safetensors: MXFP4 blocks %s has %d bytes, shape implies %d", name, len(blocks), blockElems)
	}
	if len(scales) != scaleElems {
		return nil, nil, fmt.Errorf("safetensors: MXFP4 scales %s has %d bytes, shape implies %d", name, len(scales), scaleElems)
	}
	C, ok := checkedShapeProduct(G, B, 2)
	if !ok {
		return nil, nil, fmt.Errorf("safetensors: MXFP4 blocks %s decoded column count overflows", name)
	}
	outElems, ok := checkedShapeProduct(E, C, R)
	if !ok {
		return nil, nil, fmt.Errorf("safetensors: MXFP4 blocks %s decoded shape [%d %d %d] overflows element count", name, E, C, R)
	}
	outVals := make([]float32, outElems)
	for e := 0; e < E; e++ {
		for r := 0; r < R; r++ {
			for g := 0; g < G; g++ {
				exp := int(scales[(e*R+r)*G+g]) - 127
				for b := 0; b < B; b++ {
					packed := blocks[((e*R+r)*G+g)*B+b]
					c := g*B*2 + b*2
					outVals[(e*C+c)*R+r] = float32(math.Ldexp(float64(mxfp4Values[packed&0x0f]), exp))
					outVals[(e*C+c+1)*R+r] = float32(math.Ldexp(float64(mxfp4Values[packed>>4]), exp))
				}
			}
		}
	}
	out := make([]byte, len(outVals)*4)
	for i, v := range outVals {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out, []int{E, C, R}, nil
}

func checkedShapeProduct(dims ...int) (int, bool) {
	n := 1
	for _, d := range dims {
		if d <= 0 || n > int(^uint(0)>>1)/d {
			return 0, false
		}
		n *= d
	}
	return n, true
}

// decodeBF16 widens little-endian bf16 to little-endian f32. bf16 is the top 16 bits
// of an IEEE-754 f32, so the widening is lossless: f32bits = uint32(bf16) << 16. This
// is exactly what torch's .float() does, hence bitwise-identical (incl. inf/nan/subnormal).
func decodeBF16(b []byte) []byte {
	return decode16(b, func(u16 uint16) uint32 { return uint32(u16) << 16 })
}

// decode16 widens a little-endian 16-bit float slice to little-endian f32 using conv to
// turn each 16-bit pattern into its f32 bit pattern. The bf16 and f16 decoders differ only
// in conv (a shift vs the explicit f16 layout), so they share this loop.
func decode16(b []byte, conv func(uint16) uint32) []byte {
	n := len(b) / 2
	out := make([]byte, n*4)
	for i := 0; i < n; i++ {
		u16 := binary.LittleEndian.Uint16(b[i*2:])
		binary.LittleEndian.PutUint32(out[i*4:], conv(u16))
	}
	return out
}

// decodeF16 widens little-endian IEEE-754 binary16 to little-endian f32. Unlike bf16,
// f16 has a different exponent bias and subnormal layout, so the conversion is explicit
// instead of a shift.
func decodeF16(b []byte) []byte {
	return decode16(b, F16BitsToF32Bits)
}
