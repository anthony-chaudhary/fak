package ggufload

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

type stTensorMeta struct {
	Dtype       string   `json:"dtype"`
	Shape       []int64  `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

type assembledTensor struct {
	info TensorInfo
	data []byte
}

func AssembleMXFP4GGUF(ctx context.Context, safetensorsPath, output string, lineage *quantprov.Record) (ConversionReport, error) {
	var report ConversionReport
	if safetensorsPath == "" || output == "" {
		return report, fmt.Errorf("gguf: input and output paths required")
	}
	if err := ctx.Err(); err != nil {
		return report, err
	}
	if _, err := os.Lstat(output); !errors.Is(err, os.ErrNotExist) {
		if err == nil {
			err = fmt.Errorf("gguf: output already exists")
		}
		return report, err
	}
	in, err := os.Open(safetensorsPath)
	if err != nil {
		return report, err
	}
	defer in.Close()
	stat, err := in.Stat()
	if err != nil {
		return report, err
	}
	var hdrLen uint64
	if err := binary.Read(in, binary.LittleEndian, &hdrLen); err != nil {
		return report, fmt.Errorf("gguf: read safetensors header len: %w", err)
	}
	if hdrLen == 0 || hdrLen > uint64(conversionHeaderLimit) || int64(8+hdrLen) > stat.Size() {
		return report, fmt.Errorf("gguf: invalid safetensors header len %d", hdrLen)
	}
	hdrBytes := make([]byte, hdrLen)
	if _, err := io.ReadFull(in, hdrBytes); err != nil {
		return report, err
	}
	rawMap := make(map[string]json.RawMessage)
	if err := json.Unmarshal(hdrBytes, &rawMap); err != nil {
		return report, fmt.Errorf("gguf: parse safetensors header: %w", err)
	}
	dataBase := int64(8 + hdrLen)
	entries := make(map[string]stTensorMeta)
	for k, v := range rawMap {
		if k == "__metadata__" {
			continue
		}
		var tm stTensorMeta
		if err := json.Unmarshal(v, &tm); err != nil {
			return report, fmt.Errorf("gguf: parse tensor %s: %w", k, err)
		}
		entries[k] = tm
	}
	names := make([]string, 0, len(entries))
	for k := range entries {
		names = append(names, k)
	}
	sort.Strings(names)

	var assembled []assembledTensor
	usedScales := make(map[string]bool)
	for _, name := range names {
		base, scaleKey, isMX := mxfp4PairKeys(name, entries)
		if !isMX {
			continue
		}
		usedScales[scaleKey] = true
		codes, err := readSafetensorsPayload(in, dataBase, entries[name])
		if err != nil {
			return report, err
		}
		scales, err := readSafetensorsPayload(in, dataBase, entries[scaleKey])
		if err != nil {
			return report, err
		}
		repacked, err := RepackMXFP4(codes, scales)
		if err != nil {
			return report, fmt.Errorf("gguf: %s: %w", base, err)
		}
		dims := mxfp4Dims(entries[name].Shape)
		assembled = append(assembled, assembledTensor{
			info: TensorInfo{Name: base, Dims: dims, Type: TensorMXFP4},
			data: repacked,
		})
		report.ConvertedTensors++
	}
	for _, name := range names {
		if usedScales[name] {
			continue
		}
		if _, _, isMX := mxfp4PairKeys(name, entries); isMX {
			continue
		}
		tm := entries[name]
		tt, ok := safetensorsDtypeToGGUF(tm.Dtype)
		if !ok {
			return report, fmt.Errorf("gguf: unsupported safetensors dtype %q for %s", tm.Dtype, name)
		}
		payload, err := readSafetensorsPayload(in, dataBase, tm)
		if err != nil {
			return report, err
		}
		dims := reverseShapeToGGUF(tm.Shape)
		assembled = append(assembled, assembledTensor{
			info: TensorInfo{Name: name, Dims: dims, Type: tt},
			data: payload,
		})
		report.PreservedTensors++
	}
	if len(assembled) == 0 {
		return report, fmt.Errorf("gguf: no tensors found in %s", safetensorsPath)
	}
	var extraStrings map[string]string
	if lineage != nil {
		enc, err := quantprov.EncodeRecord(*lineage)
		if err != nil {
			return report, err
		}
		extraStrings = map[string]string{quantprov.LineageMetadataKey: enc}
	}
	const align = 32
	var extent uint64
	for i := range assembled {
		extent = alignOffset(extent, align)
		assembled[i].info.Offset = extent
		extent += uint64(len(assembled[i].data))
	}
	hdr := buildSimpleGGUFHeader(assembledInfo(assembled), extraStrings, align)
	if err := os.MkdirAll(filepath.Dir(output), 0o755); err != nil {
		return report, err
	}
	tmp, err := os.CreateTemp(filepath.Dir(output), ".fak-mxfp4-*.gguf")
	if err != nil {
		return report, err
	}
	tmpPath := tmp.Name()
	defer func() { tmp.Close(); _ = os.Remove(tmpPath) }()
	if _, err := tmp.Write(hdr); err != nil {
		return report, err
	}
	pos := uint64(len(hdr))
	for _, t := range assembled {
		if err := ctx.Err(); err != nil {
			return report, err
		}
		want := uint64(len(hdr)) + t.info.Offset
		if want > pos {
			if _, err := tmp.Write(make([]byte, want-pos)); err != nil {
				return report, err
			}
			pos = want
		}
		if _, err := tmp.Write(t.data); err != nil {
			return report, err
		}
		pos += uint64(len(t.data))
	}
	if err := tmp.Close(); err != nil {
		return report, err
	}
	if err := os.Link(tmpPath, output); err != nil {
		return report, err
	}
	report.InputBytes = stat.Size()
	report.OutputBytes = int64(pos)
	report.Type = "mxfp4"
	return report, nil
}

func assembledInfo(items []assembledTensor) []TensorInfo {
	out := make([]TensorInfo, len(items))
	for i := range items {
		out[i] = items[i].info
	}
	return out
}

func mxfp4PairKeys(name string, entries map[string]stTensorMeta) (base, scaleKey string, ok bool) {
	for _, pair := range [][2]string{{"_blocks", "_scales"}, {".blocks", ".scales"}, {"_packed", "_scales"}} {
		if strings.HasSuffix(name, pair[0]) {
			base = strings.TrimSuffix(name, pair[0])
			scaleKey = base + pair[1]
			if _, exists := entries[scaleKey]; exists {
				return base, scaleKey, true
			}
		}
	}
	return "", "", false
}

func mxfp4Dims(shape []int64) []uint64 {
	if len(shape) == 0 {
		return []uint64{1}
	}
	dims := reverseShapeToGGUF(shape)
	dims[0] *= 2
	return dims
}

func reverseShapeToGGUF(shape []int64) []uint64 {
	if len(shape) == 0 {
		return []uint64{1}
	}
	dims := make([]uint64, len(shape))
	for i := range shape {
		dims[i] = uint64(shape[len(shape)-1-i])
	}
	return dims
}

func safetensorsDtypeToGGUF(dtype string) (TensorType, bool) {
	switch strings.ToUpper(dtype) {
	case "F32":
		return TensorF32, true
	case "F16":
		return TensorF16, true
	case "BF16":
		return TensorBF16, true
	default:
		return 0, false
	}
}

func readSafetensorsPayload(f *os.File, dataBase int64, tm stTensorMeta) ([]byte, error) {
	n := tm.DataOffsets[1] - tm.DataOffsets[0]
	if n < 0 {
		return nil, fmt.Errorf("gguf: invalid safetensors offsets")
	}
	buf := make([]byte, n)
	if _, err := f.ReadAt(buf, dataBase+tm.DataOffsets[0]); err != nil {
		return nil, err
	}
	return buf, nil
}

func buildSimpleGGUFHeader(tensors []TensorInfo, extraStrings map[string]string, align uint64) []byte {
	var keys []string
	for k := range extraStrings {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var hdr []byte
	hdr = append(hdr, 'G', 'G', 'U', 'F')
	hdr = binary.LittleEndian.AppendUint32(hdr, 3)
	hdr = binary.LittleEndian.AppendUint64(hdr, uint64(len(tensors)))
	hdr = binary.LittleEndian.AppendUint64(hdr, uint64(len(keys)))
	for _, k := range keys {
		v := extraStrings[k]
		hdr = binary.LittleEndian.AppendUint64(hdr, uint64(len(k)))
		hdr = append(hdr, k...)
		hdr = binary.LittleEndian.AppendUint32(hdr, uint32(TypeString))
		hdr = binary.LittleEndian.AppendUint64(hdr, uint64(len(v)))
		hdr = append(hdr, v...)
	}
	for _, t := range tensors {
		hdr = binary.LittleEndian.AppendUint64(hdr, uint64(len(t.Name)))
		hdr = append(hdr, t.Name...)
		hdr = binary.LittleEndian.AppendUint32(hdr, uint32(len(t.Dims)))
		for _, d := range t.Dims {
			hdr = binary.LittleEndian.AppendUint64(hdr, d)
		}
		hdr = binary.LittleEndian.AppendUint32(hdr, uint32(t.Type))
		hdr = binary.LittleEndian.AppendUint64(hdr, t.Offset)
	}
	for uint64(len(hdr))%align != 0 {
		hdr = append(hdr, 0)
	}
	return hdr
}
