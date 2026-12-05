package ggufload

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

type IMatrixEntry struct {
	Name   string    `json:"name"`
	NCalls int       `json:"ncalls"`
	Values []float32 `json:"values"`
}

type ImportanceMatrix struct {
	Entries  map[string]IMatrixEntry `json:"entries"`
	Metadata map[string]string       `json:"metadata,omitempty"`
}

func NewImportanceMatrix() *ImportanceMatrix {
	return &ImportanceMatrix{
		Entries:  make(map[string]IMatrixEntry),
		Metadata: make(map[string]string),
	}
}

func (im *ImportanceMatrix) WeightsFor(name string, width int) []float32 {
	if im == nil || width <= 0 {
		return nil
	}
	e, ok := im.Entries[name]
	if !ok || len(e.Values) != width {
		return nil
	}
	out := make([]float32, width)
	scale := float32(1)
	if e.NCalls > 0 {
		scale = 1 / float32(e.NCalls)
	}
	for i, v := range e.Values {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v < 0 {
			return nil
		}
		out[i] = v * scale
	}
	return out
}

func (im *ImportanceMatrix) Accumulate(name string, row []float32) error {
	if name == "" || len(row) == 0 {
		return fmt.Errorf("imatrix: name and non-empty row required")
	}
	if im.Entries == nil {
		im.Entries = make(map[string]IMatrixEntry)
	}
	e, ok := im.Entries[name]
	if !ok {
		e = IMatrixEntry{Name: name, Values: make([]float32, len(row))}
	} else if len(e.Values) != len(row) {
		return fmt.Errorf("imatrix: tensor %s width %d != %d", name, len(row), len(e.Values))
	}
	for i, v := range row {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("imatrix: non-finite activation in %s", name)
		}
		e.Values[i] += v * v
	}
	e.NCalls++
	im.Entries[name] = e
	return nil
}

func SaveIMatrix(path string, im *ImportanceMatrix) error {
	if path == "" || im == nil {
		return fmt.Errorf("imatrix: path and matrix required")
	}
	if strings.HasSuffix(strings.ToLower(path), ".json") {
		raw, err := json.MarshalIndent(im, "", "  ")
		if err != nil {
			return err
		}
		return writeAtomicFile(path, raw)
	}
	names := make([]string, 0, len(im.Entries))
	for k := range im.Entries {
		names = append(names, k)
	}
	sort.Strings(names)
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, int32(len(names)))
	for _, name := range names {
		e := im.Entries[name]
		_ = binary.Write(&buf, binary.LittleEndian, int32(len(name)))
		buf.WriteString(name)
		ncalls := int32(e.NCalls)
		if ncalls <= 0 {
			ncalls = 1
		}
		_ = binary.Write(&buf, binary.LittleEndian, ncalls)
		_ = binary.Write(&buf, binary.LittleEndian, int32(len(e.Values)))
		for _, v := range e.Values {
			_ = binary.Write(&buf, binary.LittleEndian, v)
		}
	}
	return writeAtomicFile(path, buf.Bytes())
}

func LoadIMatrix(path string) (*ImportanceMatrix, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) > 0 && trimmed[0] == '{' {
		var im ImportanceMatrix
		if err := json.Unmarshal(trimmed, &im); err != nil {
			return nil, fmt.Errorf("imatrix: parse json: %w", err)
		}
		if im.Entries == nil {
			im.Entries = make(map[string]IMatrixEntry)
		}
		return &im, nil
	}
	r := bytes.NewReader(raw)
	var nEntries int32
	if err := binary.Read(r, binary.LittleEndian, &nEntries); err != nil || nEntries < 0 || nEntries > 1_000_000 {
		return nil, fmt.Errorf("imatrix: invalid binary header")
	}
	im := NewImportanceMatrix()
	for i := int32(0); i < nEntries; i++ {
		var nameLen int32
		if err := binary.Read(r, binary.LittleEndian, &nameLen); err != nil || nameLen <= 0 || nameLen > 4096 {
			return nil, fmt.Errorf("imatrix: invalid entry name length")
		}
		nameBytes := make([]byte, nameLen)
		if _, err := io.ReadFull(r, nameBytes); err != nil {
			return nil, fmt.Errorf("imatrix: truncated entry name: %w", err)
		}
		var ncalls, nval int32
		if err := binary.Read(r, binary.LittleEndian, &ncalls); err != nil {
			return nil, fmt.Errorf("imatrix: truncated ncalls: %w", err)
		}
		if err := binary.Read(r, binary.LittleEndian, &nval); err != nil || nval < 0 || nval > 64<<20 {
			return nil, fmt.Errorf("imatrix: invalid nval")
		}
		vals := make([]float32, nval)
		for j := int32(0); j < nval; j++ {
			if err := binary.Read(r, binary.LittleEndian, &vals[j]); err != nil {
				return nil, fmt.Errorf("imatrix: truncated values: %w", err)
			}
		}
		name := string(nameBytes)
		im.Entries[name] = IMatrixEntry{Name: name, NCalls: int(ncalls), Values: vals}
	}
	return im, nil
}

func writeAtomicFile(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".fak-tmp-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		tmp.Close()
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

type RecipeQuantizeOptions struct {
	Target  TensorType
	Recipe  string
	IMatrix *ImportanceMatrix
	Lineage *quantprov.Record
}

func q4KMTargetForTensor(t TensorInfo) (TensorType, bool) {
	if !conversionEligible(t) || t.Dims[0] > maxTensorRowF32Bytes/4 {
		return t.Type, false
	}
	lower := strings.ToLower(t.Name)
	switch {
	case strings.Contains(lower, "output.weight"),
		strings.Contains(lower, "token_embd.weight"),
		strings.Contains(lower, "attn_v.weight"),
		strings.Contains(lower, "ffn_down.weight"):
		return TensorQ6_K, true
	case strings.Contains(lower, ".ssm_out.weight"):
		return TensorQ5_K, true
	default:
		return TensorQ4_K, true
	}
}

func QuantizeGGUFWithRecipe(ctx context.Context, input, output string, opts RecipeQuantizeOptions) (ConversionReport, error) {
	isQ4KM := strings.EqualFold(opts.Recipe, "Q4_K_M")
	if !isQ4KM {
		if _, ok := kQuantFileType(opts.Target); !ok {
			return ConversionReport{}, fmt.Errorf("gguf: unsupported target type %v", opts.Target)
		}
	}
	rewriteOpts := RewriteOptions{
		Lineage: opts.Lineage,
		PlanTensor: func(t TensorInfo) (TensorRewritePlan, error) {
			if isQ4KM {
				tt, ok := q4KMTargetForTensor(t)
				if !ok {
					return TensorRewritePlan{}, nil
				}
				return TensorRewritePlan{Convert: true, Type: tt}, nil
			}
			if !conversionEligible(t) || t.Dims[0] > maxTensorRowF32Bytes/4 {
				return TensorRewritePlan{}, nil
			}
			return TensorRewritePlan{Convert: true, Type: opts.Target}, nil
		},
		StreamTensor: func(ctx context.Context, src TensorInfo, dstType TensorType, r io.Reader, w io.Writer) error {
			cols := int(src.Dims[0])
			rows := 1
			for _, d := range src.Dims[1:] {
				rows *= int(d)
			}
			weights := opts.IMatrix.WeightsFor(src.Name, cols)
			raw := make([]byte, cols*4)
			f32 := make([]float32, cols)
			for row := 0; row < rows; row++ {
				if err := ctx.Err(); err != nil {
					return err
				}
				if _, err := io.ReadFull(r, raw); err != nil {
					return err
				}
				for j := 0; j < cols; j++ {
					f32[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[j*4:]))
				}
				var encoded []byte
				var err error
				if dstType == TensorQ4_K {
					encoded, err = QuantizeQ4KWeighted(f32, weights)
				} else {
					encoded, err = quantizeKRow(f32, dstType)
				}
				if err != nil {
					return err
				}
				if _, err := w.Write(encoded); err != nil {
					return err
				}
			}
			return nil
		},
	}
	if !isQ4KM {
		tt := opts.Target
		rewriteOpts.Target = &tt
	}
	report, err := RewriteGGUF(ctx, input, output, rewriteOpts)
	if err != nil {
		return report, err
	}
	if isQ4KM {
		report.Type = "Q4_K_M"
	} else {
		report.Type = opts.Target.String()
	}
	return report, nil
}
