package ggufload

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

const conversionHeaderLimit int64 = 64 << 20

// ConversionReport describes an opt-in local artifact conversion, not model
// quality or performance. The source and all noneligible payloads remain intact.
type ConversionReport struct {
	ConvertedTensors int    `json:"converted_tensors"`
	PreservedTensors int    `json:"preserved_tensors"`
	InputBytes       int64  `json:"input_bytes"`
	OutputBytes      int64  `json:"output_bytes"`
	Type             string `json:"type"`
}

type TensorRewritePlan struct {
	Type    TensorType
	Convert bool
}

type RewriteOptions struct {
	Target       *TensorType
	Lineage      *quantprov.Record
	PlanTensor   func(info TensorInfo) (TensorRewritePlan, error)
	StreamTensor func(ctx context.Context, info TensorInfo, dstType TensorType, r io.Reader, w io.Writer) error
}

type rewriteMode struct {
	strictConvert bool
	target        TensorType
	hasTarget     bool
	planTensor    func(info TensorInfo) (TensorRewritePlan, error)
	streamTensor  func(ctx context.Context, info TensorInfo, dstType TensorType, r io.Reader, w io.Writer) error
	extraStrings  map[string]string
}

func ConvertGGUF(ctx context.Context, input, output string, target TensorType) (report ConversionReport, err error) {
	if _, ok := kQuantFileType(target); !ok {
		return report, fmt.Errorf("gguf: conversion requires q4_k, q5_k or q6_k")
	}
	return rewriteGGUF(ctx, input, output, rewriteMode{
		strictConvert: true,
		target:        target,
		hasTarget:     true,
	})
}

func RewriteGGUF(ctx context.Context, input, output string, opts RewriteOptions) (ConversionReport, error) {
	if opts.PlanTensor != nil && opts.StreamTensor == nil {
		return ConversionReport{}, fmt.Errorf("gguf: rewrite PlanTensor requires StreamTensor")
	}
	mode := rewriteMode{
		planTensor:   opts.PlanTensor,
		streamTensor: opts.StreamTensor,
	}
	if opts.Target != nil {
		if opts.StreamTensor == nil {
			if _, ok := kQuantFileType(*opts.Target); !ok {
				return ConversionReport{}, fmt.Errorf("gguf: conversion requires q4_k, q5_k or q6_k")
			}
		}
		mode.target = *opts.Target
		mode.hasTarget = true
	}
	if opts.Lineage != nil {
		encoded, err := quantprov.EncodeRecord(*opts.Lineage)
		if err != nil {
			return ConversionReport{}, err
		}
		mode.extraStrings = map[string]string{
			quantprov.LineageMetadataKey: encoded,
		}
	}
	return rewriteGGUF(ctx, input, output, mode)
}

func kQuantFileType(target TensorType) (uint32, bool) {
	ft, ok := map[TensorType]uint32{TensorQ4_K: 14, TensorQ5_K: 16, TensorQ6_K: 18}[target]
	return ft, ok
}

func rewriteGGUF(ctx context.Context, input, output string, mode rewriteMode) (report ConversionReport, err error) {
	if input == "" || output == "" {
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
	in, err := os.Open(input)
	if err != nil {
		return report, err
	}
	defer in.Close()
	stat, err := in.Stat()
	if err != nil {
		return report, err
	}
	if !stat.Mode().IsRegular() {
		return report, fmt.Errorf("gguf: input must be a regular local file")
	}
	var layout ggufHeaderLayout
	header, err := readConversionHeader(in, stat.Size(), &layout)
	if err != nil {
		return report, err
	}
	if err := validateConversionLayout(header, stat.Size()); err != nil {
		return report, err
	}
	if mode.strictConvert {
		if err := validateConversionMetadata(layout); err != nil {
			return report, err
		}
	}
	tensors, converted, reloadMask, extent, err := planConvertedTensors(header, mode, &report)
	if err != nil {
		return report, err
	}
	var fileTypePtr *uint32
	if mode.hasTarget && report.ConvertedTensors > 0 {
		if ft, ok := kQuantFileType(mode.target); ok {
			fileTypePtr = &ft
		}
	}
	rawHeader, err := conversionHeader(in, layout, tensors, fileTypePtr, mode.extraStrings, header.Alignment)
	if err != nil {
		return report, err
	}
	if extent > math.MaxInt64-uint64(len(rawHeader)) {
		return report, fmt.Errorf("gguf: converted file extent overflow")
	}
	tmp, err := os.CreateTemp(filepath.Dir(output), ".fak-quantize-*.gguf")
	if err != nil {
		return report, err
	}
	tmpPath := tmp.Name()
	defer func() { tmp.Close(); os.Remove(tmpPath) }()
	if _, err := tmp.Write(rawHeader); err != nil {
		return report, err
	}
	position, err := writeConvertedTensors(ctx, in, tmp, header, tensors, converted, uint64(len(rawHeader)), mode)
	if err != nil {
		return report, err
	}
	if err := tmp.Sync(); err != nil {
		return report, err
	}
	if err := validateConvertedFile(ctx, tmp, tensors, reloadMask); err != nil {
		return report, err
	}
	if err := tmp.Close(); err != nil {
		return report, err
	}
	if err := ctx.Err(); err != nil {
		return report, err
	}
	if err := os.Link(tmpPath, output); err != nil {
		return report, fmt.Errorf("gguf: no-overwrite publication: %w", err)
	}
	report.InputBytes = stat.Size()
	report.OutputBytes = int64(position)
	switch {
	case mode.strictConvert || (mode.hasTarget && report.ConvertedTensors > 0 && mode.streamTensor == nil):
		report.Type = mode.target.String()
	case report.ConvertedTensors > 0:
		report.Type = "mixed"
	default:
		report.Type = "passthrough"
	}
	return report, nil
}

func validateConversionMetadata(layout ggufHeaderLayout) error {
	for _, m := range layout.metadata {
		key := strings.ToLower(m.key)
		if strings.HasPrefix(key, "split.") {
			return fmt.Errorf("gguf: conversion does not support split metadata")
		}
		if key == "general.file_type" || key == "general.quantization_version" {
			if m.typ != TypeUint32 {
				return fmt.Errorf("gguf: conversion recipe scalar %s must be UINT32", m.key)
			}
		} else if strings.Contains(key, "quantiz") || strings.Contains(key, "imatrix") {
			return fmt.Errorf("gguf: conversion refuses stale recipe metadata %s", m.key)
		}
	}
	return nil
}

func planConvertedTensors(header *File, mode rewriteMode, report *ConversionReport) ([]TensorInfo, []bool, []bool, uint64, error) {
	tensors := append([]TensorInfo(nil), header.Tensors...)
	converted := make([]bool, len(tensors))
	reloadMask := make([]bool, len(tensors))
	var extent uint64
	for i := range tensors {
		t := &tensors[i]
		if mode.planTensor != nil {
			plan, err := mode.planTensor(*t)
			if err != nil {
				return nil, nil, nil, 0, err
			}
			if plan.Convert {
				t.Type = plan.Type
				converted[i] = true
				report.ConvertedTensors++
			} else {
				report.PreservedTensors++
			}
		} else if mode.hasTarget && conversionEligible(*t) {
			if t.Dims[0] > maxTensorRowF32Bytes/4 {
				return nil, nil, nil, 0, fmt.Errorf("gguf: conversion row exceeds bounded reload envelope")
			}
			t.Type = mode.target
			converted[i] = true
			reloadMask[i] = true
			report.ConvertedTensors++
		} else {
			if mode.strictConvert && len(t.Dims) >= 2 && (t.Type != mode.target || t.Dims[0]%256 != 0) {
				return nil, nil, nil, 0, fmt.Errorf("gguf: preserved tensor %s prevents a truthful uniform K-quant recipe", t.Name)
			}
			report.PreservedTensors++
		}
		extent = alignOffset(extent, header.Alignment)
		t.Offset = extent
		size, err := tensorPayloadBytes(*t)
		if err != nil {
			return nil, nil, nil, 0, err
		}
		if size > math.MaxInt64 || extent > math.MaxInt64-size {
			return nil, nil, nil, 0, fmt.Errorf("gguf: converted payload extent overflow")
		}
		extent += size
	}
	if mode.strictConvert && report.ConvertedTensors == 0 {
		return nil, nil, nil, 0, fmt.Errorf("gguf: no eligible F32 matrices with row width divisible by 256")
	}
	return tensors, converted, reloadMask, extent, nil
}

func writeConvertedTensors(ctx context.Context, in, tmp *os.File, header *File, tensors []TensorInfo, converted []bool, rawHeaderLen uint64, mode rewriteMode) (uint64, error) {
	var f32 [256]float32
	var raw [1024]byte
	copyBuffer := make([]byte, 64<<10)
	position := rawHeaderLen
	for i, t := range tensors {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		want := rawHeaderLen + t.Offset
		if _, err := io.CopyN(tmp, zeroReader{}, int64(want-position)); err != nil {
			return 0, err
		}
		source := header.Tensors[i]
		size, _ := tensorPayloadBytes(source)
		r := io.NewSectionReader(in, source.FileOffset, int64(size))
		if !converted[i] {
			if _, err := io.CopyBuffer(tmp, conversionContextReader{ctx, r}, copyBuffer); err != nil {
				return 0, err
			}
		} else if mode.streamTensor != nil {
			wantOut, _ := tensorPayloadBytes(t)
			cw := &countingWriter{w: tmp}
			if err := mode.streamTensor(ctx, source, t.Type, conversionContextReader{ctx, r}, cw); err != nil {
				return 0, fmt.Errorf("gguf: tensor %s: %w", source.Name, err)
			}
			if cw.n != wantOut {
				return 0, fmt.Errorf("gguf: tensor %s wrote %d bytes, want %d", source.Name, cw.n, wantOut)
			}
		} else {
			for left := size; left > 0; left -= 1024 {
				if err := ctx.Err(); err != nil {
					return 0, err
				}
				if _, err := io.ReadFull(r, raw[:]); err != nil {
					return 0, err
				}
				for j := range f32 {
					f32[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[j*4:]))
				}
				var encoded []byte
				var err error
				if mode.target == TensorQ4_K {
					encoded, err = QuantizeQ4KWeighted(f32[:], nil)
				} else {
					encoded, err = quantizeKRow(f32[:], mode.target)
				}
				if err != nil {
					return 0, fmt.Errorf("gguf: tensor %s: %w", source.Name, err)
				}
				if _, err := tmp.Write(encoded); err != nil {
					return 0, err
				}
			}
		}
		n, _ := tensorPayloadBytes(t)
		position = want + n
	}
	return position, nil
}

func conversionEligible(t TensorInfo) bool {
	return t.Type == TensorF32 && len(t.Dims) == 2 && t.Dims[0]%256 == 0
}

func readConversionHeader(r io.ReaderAt, size int64, layout *ggufHeaderLayout) (*File, error) {
	if size < 24 {
		return nil, fmt.Errorf("gguf: truncated conversion input")
	}
	limit := min(size, conversionHeaderLimit)
	return readHeaderLayout(io.NewSectionReader(r, 0, limit), limit, layout)
}

func validateConversionLayout(f *File, size int64) error {
	if f.Alignment > 1<<20 {
		return fmt.Errorf("gguf: conversion alignment exceeds 1 MiB")
	}
	if f.TensorDataOffset > size {
		return fmt.Errorf("gguf: tensor directory overruns input")
	}
	tensors := append([]TensorInfo(nil), f.Tensors...)
	sort.Slice(tensors, func(i, j int) bool { return tensors[i].FileOffset < tensors[j].FileOffset })
	seen := map[string]bool{}
	end := f.TensorDataOffset
	for _, t := range tensors {
		if t.Name == "" || seen[t.Name] {
			return fmt.Errorf("gguf: empty or duplicate tensor name %q", t.Name)
		}
		seen[t.Name] = true
		n, err := tensorPayloadBytes(t)
		if err != nil {
			return err
		}
		if t.FileOffset < end || t.FileOffset > size || n > uint64(size-t.FileOffset) {
			return fmt.Errorf("gguf: tensor %s overlaps or exceeds input", t.Name)
		}
		end = t.FileOffset + int64(n)
	}
	return nil
}

func conversionHeader(in io.ReaderAt, l ggufHeaderLayout, tensors []TensorInfo, fileType *uint32, extraStrings map[string]string, alignment uint64) ([]byte, error) {
	var b bytes.Buffer
	write := func(v any) { _ = binary.Write(&b, binary.LittleEndian, v) }
	str := func(s string) { write(uint64(len(s))); b.WriteString(s) }
	seenType, seenVersion := false, false
	seenExtra := make(map[string]bool, len(extraStrings))
	for _, m := range l.metadata {
		seenType = seenType || m.key == "general.file_type"
		seenVersion = seenVersion || m.key == "general.quantization_version"
		if _, ok := extraStrings[m.key]; ok {
			seenExtra[m.key] = true
		}
	}
	count := uint64(len(l.metadata))
	if fileType != nil {
		if !seenType {
			count++
		}
		if !seenVersion {
			count++
		}
	}
	for k := range extraStrings {
		if !seenExtra[k] {
			count++
		}
	}
	b.WriteString(Magic)
	write(uint32(Version))
	write(uint64(len(tensors)))
	write(count)
	for _, m := range l.metadata {
		if val, ok := extraStrings[m.key]; ok {
			str(m.key)
			write(uint32(TypeString))
			str(val)
		} else if fileType != nil && (m.key == "general.file_type" || m.key == "general.quantization_version") {
			if m.typ != TypeUint32 {
				return nil, fmt.Errorf("gguf: conversion recipe scalar %s must be UINT32", m.key)
			}
			if _, err := io.Copy(&b, io.NewSectionReader(in, m.start, m.value-m.start)); err != nil {
				return nil, err
			}
			value := *fileType
			if m.key == "general.quantization_version" {
				value = 2
			}
			write(value)
		} else if _, err := io.Copy(&b, io.NewSectionReader(in, m.start, m.end-m.start)); err != nil {
			return nil, err
		}
	}
	if fileType != nil {
		if !seenType {
			str("general.file_type")
			write(uint32(TypeUint32))
			write(*fileType)
		}
		if !seenVersion {
			str("general.quantization_version")
			write(uint32(TypeUint32))
			write(uint32(2))
		}
	}
	if len(extraStrings) > 0 {
		keys := make([]string, 0, len(extraStrings))
		for k := range extraStrings {
			if !seenExtra[k] {
				keys = append(keys, k)
			}
		}
		sort.Strings(keys)
		for _, k := range keys {
			str(k)
			write(uint32(TypeString))
			str(extraStrings[k])
		}
	}
	for _, t := range tensors {
		str(t.Name)
		write(uint32(len(t.Dims)))
		for _, d := range t.Dims {
			write(d)
		}
		write(uint32(ggufWireType(t.Type)))
		write(t.Offset)
	}
	aligned := alignOffset(uint64(b.Len()), alignment)
	if aligned > uint64(conversionHeaderLimit) {
		return nil, fmt.Errorf("gguf: converted header exceeds 64 MiB")
	}
	b.Write(make([]byte, int(aligned)-b.Len()))
	return b.Bytes(), nil
}

func validateConvertedFile(ctx context.Context, f *os.File, want []TensorInfo, reloadMask []bool) error {
	stat, err := f.Stat()
	if err != nil {
		return err
	}
	var layout ggufHeaderLayout
	header, err := readConversionHeader(f, stat.Size(), &layout)
	if err != nil {
		return err
	}
	if err := validateConversionLayout(header, stat.Size()); err != nil {
		return err
	}
	if len(header.Tensors) != len(want) {
		return fmt.Errorf("gguf: converted tensor count mismatch")
	}
	ws, err := NewWeightSource(header, f, stat.Size())
	if err != nil {
		return err
	}
	defer ws.Close()
	for i, t := range header.Tensors {
		if t.Name != want[i].Name || t.Type != want[i].Type || t.Offset != want[i].Offset || !slices.Equal(t.Dims, want[i].Dims) {
			return fmt.Errorf("gguf: converted tensor directory mismatch")
		}
		if !reloadMask[i] {
			continue
		}
		// Reload every converted row through the existing consumer, never an entire
		// model or tensor allocation. The input plan has already bounded row width.
		if t.Dims[0] > maxTensorRowF32Bytes/4 {
			return fmt.Errorf("gguf: reload row exceeds budget")
		}
		for row := uint64(0); row < t.Dims[1]; row++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			values, _, err := ws.TensorRowF32(t.Name, int(row))
			if err != nil {
				return err
			}
			for _, v := range values {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					return fmt.Errorf("gguf: converted nonfinite reconstruction")
				}
			}
		}
	}
	return nil
}

type conversionContextReader struct {
	ctx context.Context
	r   io.Reader
}

func (r conversionContextReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	return r.r.Read(p)
}

type zeroReader struct{}

func (zeroReader) Read(p []byte) (int, error) { clear(p); return len(p), nil }

type countingWriter struct {
	w io.Writer
	n uint64
}

func (cw *countingWriter) Write(p []byte) (int, error) {
	n, err := cw.w.Write(p)
	cw.n += uint64(n)
	return n, err
}
