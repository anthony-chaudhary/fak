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
	data     []byte
}

func unmarshalUniqueJSON(raw []byte, dst any) error {
	hdrPtr, isRawMap := dst.(*map[string]json.RawMessage)
	s := uniqueJSONScanner{raw: raw}
	if isRawMap {
		m, ok, err := s.parseTopRawMap()
		if err != nil {
			return err
		}
		if ok {
			*hdrPtr = m
			return nil
		}
		return json.Unmarshal(raw, dst)
	}
	ok, err := s.validate()
	if err != nil {
		return err
	}
	if !ok {
		return json.Unmarshal(raw, dst)
	}
	return json.Unmarshal(raw, dst)
}

const jsonMaxNestingDepth = 10000

type uniqueJSONScanner struct {
	raw   []byte
	pos   int
	depth int
}

func (s *uniqueJSONScanner) skipWS() {
	for s.pos < len(s.raw) {
		switch s.raw[s.pos] {
		case ' ', '\t', '\n', '\r':
			s.pos++
		default:
			return
		}
	}
}

func (s *uniqueJSONScanner) parseTopRawMap() (map[string]json.RawMessage, bool, error) {
	s.skipWS()
	if s.pos >= len(s.raw) {
		return nil, false, nil
	}
	if s.raw[s.pos] == 'n' {
		if !s.scanLiteral("null") {
			return nil, false, nil
		}
		s.skipWS()
		if s.pos != len(s.raw) {
			return nil, false, nil
		}
		return nil, true, nil
	}
	if s.raw[s.pos] != '{' {
		return nil, false, nil
	}
	s.depth++
	if s.depth > jsonMaxNestingDepth {
		return nil, false, nil
	}
	s.pos++
	s.skipWS()
	m := make(map[string]json.RawMessage)
	if s.pos < len(s.raw) && s.raw[s.pos] == '}' {
		s.pos++
		s.depth--
		s.skipWS()
		if s.pos != len(s.raw) {
			return nil, false, nil
		}
		return m, true, nil
	}
	for {
		s.skipWS()
		key, ok := s.scanStringValue()
		if !ok {
			return nil, false, nil
		}
		if _, exists := m[key]; exists {
			return nil, false, fmt.Errorf("duplicate or invalid field %v", key)
		}
		s.skipWS()
		if s.pos >= len(s.raw) || s.raw[s.pos] != ':' {
			return nil, false, nil
		}
		s.pos++
		s.skipWS()
		valStart := s.pos
		ok, err := s.scanValue()
		if err != nil {
			return nil, false, err
		}
		if !ok {
			return nil, false, nil
		}
		m[key] = json.RawMessage(s.raw[valStart:s.pos])
		s.skipWS()
		if s.pos >= len(s.raw) {
			return nil, false, nil
		}
		switch s.raw[s.pos] {
		case ',':
			s.pos++
		case '}':
			s.pos++
			s.depth--
			s.skipWS()
			if s.pos != len(s.raw) {
				return nil, false, nil
			}
			return m, true, nil
		default:
			return nil, false, nil
		}
	}
}

func (s *uniqueJSONScanner) validate() (bool, error) {
	s.skipWS()
	ok, err := s.scanValue()
	if err != nil || !ok {
		return false, err
	}
	s.skipWS()
	if s.pos != len(s.raw) {
		return false, nil
	}
	return true, nil
}

func (s *uniqueJSONScanner) scanValue() (bool, error) {
	s.skipWS()
	if s.pos >= len(s.raw) {
		return false, nil
	}
	switch s.raw[s.pos] {
	case '{':
		return s.scanObject()
	case '[':
		return s.scanArray()
	case '"':
		return s.scanString(), nil
	case 't':
		return s.scanLiteral("true"), nil
	case 'f':
		return s.scanLiteral("false"), nil
	case 'n':
		return s.scanLiteral("null"), nil
	default:
		return s.scanNumber(), nil
	}
}

func (s *uniqueJSONScanner) scanObject() (bool, error) {
	s.depth++
	if s.depth > jsonMaxNestingDepth {
		return false, nil
	}
	s.pos++
	s.skipWS()
	if s.pos < len(s.raw) && s.raw[s.pos] == '}' {
		s.pos++
		s.depth--
		return true, nil
	}
	seen := make(map[string]struct{})
	for {
		s.skipWS()
		key, ok := s.scanStringValue()
		if !ok {
			return false, nil
		}
		if _, exists := seen[key]; exists {
			return false, fmt.Errorf("duplicate or invalid field %v", key)
		}
		seen[key] = struct{}{}
		s.skipWS()
		if s.pos >= len(s.raw) || s.raw[s.pos] != ':' {
			return false, nil
		}
		s.pos++
		ok, err := s.scanValue()
		if err != nil || !ok {
			return false, err
		}
		s.skipWS()
		if s.pos >= len(s.raw) {
			return false, nil
		}
		switch s.raw[s.pos] {
		case ',':
			s.pos++
		case '}':
			s.pos++
			s.depth--
			return true, nil
		default:
			return false, nil
		}
	}
}

func (s *uniqueJSONScanner) scanArray() (bool, error) {
	s.depth++
	if s.depth > jsonMaxNestingDepth {
		return false, nil
	}
	s.pos++
	s.skipWS()
	if s.pos < len(s.raw) && s.raw[s.pos] == ']' {
		s.pos++
		s.depth--
		return true, nil
	}
	for {
		ok, err := s.scanValue()
		if err != nil || !ok {
			return false, err
		}
		s.skipWS()
		if s.pos >= len(s.raw) {
			return false, nil
		}
		switch s.raw[s.pos] {
		case ',':
			s.pos++
		case ']':
			s.pos++
			s.depth--
			return true, nil
		default:
			return false, nil
		}
	}
}

func (s *uniqueJSONScanner) scanStringValue() (string, bool) {
	start := s.pos
	if !s.scanString() {
		return "", false
	}
	tok := s.raw[start:s.pos]
	if bytes.IndexByte(tok, '\\') < 0 {
		return string(tok[1 : len(tok)-1]), true
	}
	var out string
	if err := json.Unmarshal(tok, &out); err != nil {
		return "", false
	}
	return out, true
}

func (s *uniqueJSONScanner) scanString() bool {
	if s.pos >= len(s.raw) || s.raw[s.pos] != '"' {
		return false
	}
	s.pos++
	for s.pos < len(s.raw) {
		c := s.raw[s.pos]
		if c == '"' {
			s.pos++
			return true
		}
		if c == '\\' {
			s.pos++
			if s.pos >= len(s.raw) {
				return false
			}
			switch s.raw[s.pos] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
				s.pos++
			case 'u':
				if s.pos+5 > len(s.raw) {
					return false
				}
				for i := 1; i <= 4; i++ {
					if !isHexDigit(s.raw[s.pos+i]) {
						return false
					}
				}
				s.pos += 5
			default:
				return false
			}
			continue
		}
		if c < 0x20 {
			return false
		}
		s.pos++
	}
	return false
}

func isHexDigit(c byte) bool {
	return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')
}

func (s *uniqueJSONScanner) scanLiteral(lit string) bool {
	if s.pos+len(lit) > len(s.raw) {
		return false
	}
	for i := 0; i < len(lit); i++ {
		if s.raw[s.pos+i] != lit[i] {
			return false
		}
	}
	s.pos += len(lit)
	return true
}

func (s *uniqueJSONScanner) scanNumber() bool {
	start := s.pos
	if s.pos < len(s.raw) && s.raw[s.pos] == '-' {
		s.pos++
	}
	if s.pos >= len(s.raw) {
		return false
	}
	if s.raw[s.pos] == '0' {
		s.pos++
	} else if s.raw[s.pos] >= '1' && s.raw[s.pos] <= '9' {
		s.pos++
		for s.pos < len(s.raw) && s.raw[s.pos] >= '0' && s.raw[s.pos] <= '9' {
			s.pos++
		}
	} else {
		return false
	}
	if s.pos < len(s.raw) && s.raw[s.pos] == '.' {
		s.pos++
		if s.pos >= len(s.raw) || s.raw[s.pos] < '0' || s.raw[s.pos] > '9' {
			return false
		}
		for s.pos < len(s.raw) && s.raw[s.pos] >= '0' && s.raw[s.pos] <= '9' {
			s.pos++
		}
	}
	if s.pos < len(s.raw) && (s.raw[s.pos] == 'e' || s.raw[s.pos] == 'E') {
		s.pos++
		if s.pos < len(s.raw) && (s.raw[s.pos] == '+' || s.raw[s.pos] == '-') {
			s.pos++
		}
		if s.pos >= len(s.raw) || s.raw[s.pos] < '0' || s.raw[s.pos] > '9' {
			return false
		}
		for s.pos < len(s.raw) && s.raw[s.pos] >= '0' && s.raw[s.pos] <= '9' {
			s.pos++
		}
	}
	return s.pos > start
}

func openSafetensorsFile(path string) (*safetensorsFile, error) {
	if DefaultParallelSafetensorsEnabled(os.Getenv) {
		return openSafetensorsFileParallel(path, ActiveParallelLoadConfig(os.Getenv))
	}
	if sf, err := openSafetensorsFileMmap(path); err == nil {
		return sf, nil
	}
	return openSafetensorsFileReadAt(path)
}

func openSafetensorsFileMmap(path string) (*safetensorsFile, error) {
	data, closer, err := mmapOpen(path)
	if err != nil {
		return nil, err
	}
	_ = adviseMmapHugepage(data)
	_ = adviseMmapWillNeed(data)
	return newSafetensorsFileMmap(data, closer)
}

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

func LoadSafetensors(path string, cfg Config) (*Model, error) {
	return LoadSafetensorsWithStartupProfile(path, cfg, nil)
}

func LoadSafetensorsWithStartupProfile(path string, cfg Config, prof *StartupProfile) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	manSpan := prof.StartPhase(StartupPhaseManifestParse)
	sf, err := openSafetensorsFile(path)
	manSpan.End(0)
	if err != nil {
		return nil, err
	}
	defer sf.Close()
	return loadSafetensorsFileWithProfile(sf, cfg, prof)
}

func LoadSafetensorsDir(dir string, cfg Config) (*Model, error) {
	return LoadSafetensorsDirWithStartupProfile(dir, cfg, nil)
}

func LoadSafetensorsDirWithStartupProfile(dir string, cfg Config, prof *StartupProfile) (*Model, error) {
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
			return loadSafetensorsDirFilteredWithProfile(dir, cfg, openSafetensorsFile, wanted, prof)
		}
	}
	return loadSafetensorsDirFilteredWithProfile(dir, cfg, openSafetensorsFile, nil, prof)
}

func LoadSafetensorsDirFiltered(dir string, cfg Config, wanted []string) (*Model, error) {
	return LoadSafetensorsDirFilteredWithStartupProfile(dir, cfg, nil, wanted)
}

func LoadSafetensorsDirFilteredWithStartupProfile(dir string, cfg Config, prof *StartupProfile, wanted []string) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	return loadSafetensorsDirFilteredWithProfile(dir, cfg, openSafetensorsFile, wanted, prof)
}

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

type safetensorsShardSelection struct {
	// Shards is the sorted, minimal set of shard files that hold at least one wanted key.
	Shards  []string
	Missing []string
}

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
	return loadSafetensorsDirFilteredWithProfile(dir, cfg, open, nil, nil)
}

func loadSafetensorsDirFiltered(dir string, cfg Config, open safetensorsFileOpener, wanted []string) (*Model, error) {
	return loadSafetensorsDirFilteredWithProfile(dir, cfg, open, wanted, nil)
}

func loadSafetensorsDirFilteredWithProfile(dir string, cfg Config, open safetensorsFileOpener, wanted []string, prof *StartupProfile) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	if _, err := os.Stat(idxPath); err != nil {
		return loadSafetensorsFilePathWithProfile(filepath.Join(dir, "model.safetensors"), cfg, open, prof)
	}
	idxSpan := prof.StartPhase(StartupPhaseManifestParse)
	shards, weightMap, err := safetensorsIndexShards(idxPath)
	if err != nil {
		idxSpan.End(0)
		return nil, err
	}
	sel := selectSafetensorsShards(weightMap, wanted)
	idxSpan.End(0)
	if len(sel.Missing) > 0 {
		return nil, fmt.Errorf("safetensors: wanted keys absent from index: %s", strings.Join(sel.Missing, ", "))
	}
	shards = sel.Shards

	man := map[string]tensorMeta{}
	var raw []byte
	off := 0
	for _, shard := range shards {
		manSpan := prof.StartPhase(StartupPhaseManifestParse)
		sf, err := open(filepath.Join(dir, shard))
		manSpan.End(0)
		if err != nil {
			return nil, fmt.Errorf("shard %s: %w", shard, err)
		}
		err = func() error {
			defer sf.Close()
			before := len(raw)
			ioSpan := prof.StartPhase(StartupPhaseIORead)
			appendErr := appendSafetensorsFileInto(sf, man, &raw, &off, cfg)
			ioSpan.End(int64(len(raw) - before))
			return appendErr
		}()
		if err != nil {
			return nil, fmt.Errorf("shard %s: %w", shard, err)
		}
	}
	repackSpan := prof.StartPhase(StartupPhaseGPURepack)
	m, err := newHFCheckpointModel(cfg, man, raw)
	repackSpan.End(int64(len(raw)))
	if err == nil && m != nil {
		attachModelStartupProfile(m, prof)
	}
	return m, err
}

func loadSafetensorsFilePath(path string, cfg Config, open safetensorsFileOpener) (*Model, error) {
	return loadSafetensorsFilePathWithProfile(path, cfg, open, nil)
}

func loadSafetensorsFilePathWithProfile(path string, cfg Config, open safetensorsFileOpener, prof *StartupProfile) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	manSpan := prof.StartPhase(StartupPhaseManifestParse)
	sf, err := open(path)
	manSpan.End(0)
	if err != nil {
		return nil, err
	}
	defer sf.Close()
	return loadSafetensorsFileWithProfile(sf, cfg, prof)
}

func loadSafetensorsFile(sf *safetensorsFile, cfg Config) (*Model, error) {
	return loadSafetensorsFileWithProfile(sf, cfg, nil)
}

func loadSafetensorsFileWithProfile(sf *safetensorsFile, cfg Config, prof *StartupProfile) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	man := map[string]tensorMeta{}
	var raw []byte
	off := 0
	ioSpan := prof.StartPhase(StartupPhaseIORead)
	err := appendSafetensorsFileInto(sf, man, &raw, &off, cfg)
	ioSpan.End(int64(len(raw)))
	if err != nil {
		return nil, err
	}
	repackSpan := prof.StartPhase(StartupPhaseGPURepack)
	m, err := newHFCheckpointModel(cfg, man, raw)
	repackSpan.End(int64(len(raw)))
	if err == nil && m != nil {
		attachModelStartupProfile(m, prof)
	}
	return m, err
}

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

func (c Config) dropsMtpAndVisualAtLoad() bool {
	return c.IsQwen35Hybrid() || c.isQwen35TextFamily() || c.isGLM() || c.isMiniMax() || c.HasMTPHead()
}

func appendSafetensorsFileInto(sf *safetensorsFile, man map[string]tensorMeta, raw *[]byte, off *int, cfg Config) error {
	names := safetensorsTensorNames(sf.hdr)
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

func safetensorsWidthKnown(dtype string) bool {
	switch dtype {
	case "BF16", "F16", "F32":
		return true
	default:
		return false
	}
}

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

func decodeBF16(b []byte) []byte {
	return decode16(b, func(u16 uint16) uint32 { return uint32(u16) << 16 })
}

func decode16(b []byte, conv func(uint16) uint32) []byte {
	n := len(b) / 2
	out := make([]byte, n*4)
	for i := 0; i < n; i++ {
		u16 := binary.LittleEndian.Uint16(b[i*2:])
		binary.LittleEndian.PutUint32(out[i*4:], conv(u16))
	}
	return out
}

func decodeF16(b []byte) []byte {
	return decode16(b, F16BitsToF32Bits)
}
