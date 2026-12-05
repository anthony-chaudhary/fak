package model

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

type BakeReport struct {
	BakedTensors     int    `json:"baked_tensors"`
	PreservedTensors int    `json:"preserved_tensors"`
	OutputPath       string `json:"output_path"`
}

func DequantizeQ8(q *q8Tensor) []float32 {
	if q == nil {
		return nil
	}
	out := make([]float32, q.out*q.in)
	for row := 0; row < q.out; row++ {
		for b := 0; b < q.nblk; b++ {
			scale := q.d[row*q.nblk+b]
			base := row*q.in + b*qBlk
			for j := 0; j < qBlk; j++ {
				out[base+j] = float32(q.q[base+j]) * scale
			}
		}
	}
	return out
}

func BakeLoRAIntoQ8(q *q8Tensor, adapters []*LoRAAdapter) error {
	if q == nil || len(adapters) == 0 {
		return nil
	}
	f32 := DequantizeQ8(q)
	for _, a := range adapters {
		if err := a.MergeInto(f32); err != nil {
			return err
		}
	}
	requant := quantizeQ8(f32, q.out, q.in)
	q.q = requant.q
	q.d = requant.d
	q.accelF32 = nil
	return nil
}

func BakeLoRASafetensors(ctx context.Context, basePath, adapterDir, outputPath string, lineage *quantprov.Record) (BakeReport, error) {
	var report BakeReport
	if basePath == "" || adapterDir == "" || outputPath == "" {
		return report, fmt.Errorf("bake: base, adapter, and output paths required")
	}
	if basePath == outputPath {
		return report, fmt.Errorf("bake: output path must not overwrite base path")
	}
	set, err := LoadLoRAAdapter(adapterDir)
	if err != nil {
		return report, err
	}
	sf, err := openSafetensorsFile(basePath)
	if err != nil {
		return report, err
	}
	defer func() { _ = sf.Close() }()

	names := safetensorsTensorNames(sf.hdr)
	sort.Strings(names)
	outTensors := make([]SafetensorsTensor, 0, len(names))
	for _, name := range names {
		var e stEntry
		if err := json.Unmarshal(sf.hdr[name], &e); err != nil {
			return report, err
		}
		raw, err := sf.tensorBytes(e)
		if err != nil {
			return report, err
		}
		adapters := set.activeFor(name)
		if len(adapters) > 0 {
			f32b, err := decodeSafetensorF32(name, e, raw)
			if err != nil {
				return report, err
			}
			f32 := f32sFromLE(f32b)
			if err := set.MergeInto(name, f32); err != nil {
				return report, err
			}
			encoded := encodeF32LE(f32)
			outTensors = append(outTensors, SafetensorsTensor{
				Name:  name,
				Dtype: "F32",
				Shape: e.Shape,
				Data:  encoded,
			})
			report.BakedTensors++
		} else {
			outTensors = append(outTensors, SafetensorsTensor{
				Name:  name,
				Dtype: e.Dtype,
				Shape: e.Shape,
				Data:  append([]byte(nil), raw...),
			})
			report.PreservedTensors++
		}
	}
	if _, err := os.Stat(outputPath); err == nil {
		return report, fmt.Errorf("bake: output already exists: %s", outputPath)
	}
	if err := WriteSafetensors(ctx, outputPath, outTensors, SafetensorsWriteOptions{Lineage: lineage}); err != nil {
		return report, err
	}
	report.OutputPath = outputPath
	return report, nil
}

func encodeF32LE(vals []float32) []byte {
	out := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}
