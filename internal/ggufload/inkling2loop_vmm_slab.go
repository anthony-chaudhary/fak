package ggufload

import (
	"crypto/sha256"
	"encoding/gob"
	"fmt"
	"io"
	"os"
	"sync"
	"time"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

const Inkling2SlabLayoutVersion uint32 = 1

type Inkling2SlabDeviceEntry struct {
	IsExpert    bool
	Role        string
	Layer       int
	CtrlIdx     int
	Typ         TensorType
	Dtype       compute.Dtype
	Layout      compute.Layout
	Rows        int
	Cols        int
	PadK        int
	Experts     int
	Offset      int64
	Bytes       int64
	ScaleOffset int64
	ScaleBytes  int64
	QuantBlock  int
}

type Inkling2SlabHostVec struct {
	Role   string
	Layer  int
	SubIdx int
	Offset int
	Len    int
}

type Inkling2SlabHostMat struct {
	Role       string
	Layer      int
	CtrlIdx    int
	Name       string
	Typ        TensorType
	Rows       int
	Cols       int
	RowBytes   int
	ShardPath  string
	FileOffset int64
	ByteLen    int64
	Raw        []byte
}

type Inkling2SlabManifest struct {
	Version            uint32
	GGUFPath           string
	GGUFSize           int64
	GGUFMtimeUnixNano  int64
	GGUFIdentitySHA256 [32]byte
	Arch               string
	HP                 model.Inkling2LoopHParams
	Placement          Inkling2DevicePlacement
	SlabBytes          int64
	Float32ArenaBytes  []byte
	HostVecs           []Inkling2SlabHostVec
	HostMats           []Inkling2SlabHostMat
	DeviceEntries      []Inkling2SlabDeviceEntry
	TokenizerBytes     []byte
}

func (m *Inkling2SlabManifest) Encode(w io.Writer) error {
	return gob.NewEncoder(w).Encode(m)
}

func DecodeInkling2SlabManifest(r io.Reader) (*Inkling2SlabManifest, error) {
	var m Inkling2SlabManifest
	if err := gob.NewDecoder(r).Decode(&m); err != nil {
		return nil, err
	}
	return &m, nil
}

func inkling2GGUFIdentity(path string) (size int64, mtime int64, sum [32]byte, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, sum, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return 0, 0, sum, err
	}
	size = st.Size()
	mtime = st.ModTime().UnixNano()
	h := sha256.New()
	var buf [65536]byte
	n, _ := io.ReadFull(f, buf[:])
	h.Write(buf[:n])
	if size > int64(len(buf)) {
		if _, err := f.Seek(-int64(len(buf)), io.SeekEnd); err == nil {
			n2, _ := io.ReadFull(f, buf[:])
			h.Write(buf[:n2])
		}
	}
	copy(sum[:], h.Sum(nil))
	return size, mtime, sum, nil
}

func ValidateInkling2SlabManifest(m *Inkling2SlabManifest, ggufPath string) error {
	if m == nil {
		return fmt.Errorf("inkling2 vmm slab: nil manifest")
	}
	if m.Version != Inkling2SlabLayoutVersion {
		return fmt.Errorf("inkling2 vmm slab: layout version %d != %d", m.Version, Inkling2SlabLayoutVersion)
	}
	if m.SlabBytes <= 0 {
		return fmt.Errorf("inkling2 vmm slab: invalid slab size %d", m.SlabBytes)
	}
	if ggufPath != "" {
		sz, mt, sum, err := inkling2GGUFIdentity(ggufPath)
		if err != nil {
			return fmt.Errorf("inkling2 vmm slab: stat %s: %w", ggufPath, err)
		}
		if sz != m.GGUFSize || mt != m.GGUFMtimeUnixNano || sum != m.GGUFIdentitySHA256 {
			return fmt.Errorf("inkling2 vmm slab: GGUF identity mismatch for %s", ggufPath)
		}
	}
	return nil
}

func align256(n int64) int64 {
	return (n + 255) &^ 255
}

type inkling2PreparedSlabPayload struct {
	entry      Inkling2SlabDeviceEntry
	mainBytes  []byte
	scaleBytes []byte
}

func prepareInkling2SlabPayload(typ TensorType, raw []byte, rows, cols int) (inkling2PreparedSlabPayload, error) {
	var out inkling2PreparedSlabPayload
	out.entry.Typ = typ
	out.entry.Rows = rows
	out.entry.Cols = cols
	out.entry.PadK = cols
	out.entry.Layout = compute.RowMajor
	switch typ {
	case TensorNVFP4:
		payload, packedBytes, err := repackInkling2NVFP4Payload(raw, rows, cols)
		if err != nil {
			return out, err
		}
		out.entry.Dtype = compute.NVFP4
		out.entry.QuantBlock = compute.NVFP4BlockSize
		out.mainBytes = payload[:packedBytes]
		out.scaleBytes = payload[packedBytes:]
		return out, nil
	case TensorQ8_0:
		const blk, blkBytes = 32, 34
		nblk := rows * cols / blk
		if cols%blk != 0 || len(raw) != nblk*blkBytes {
			return out, fmt.Errorf("inkling2_loop: Q8_0 [%d %d] payload of %d bytes", rows, cols, len(raw))
		}
		codes := make([]byte, rows*cols)
		scales := make([]byte, nblk*4)
		for b := 0; b < nblk; b++ {
			src := raw[b*blkBytes : (b+1)*blkBytes]
			s := f16At(src, 0)
			bits := *(*[4]byte)(unsafe.Pointer(&s))
			copy(scales[b*4:b*4+4], bits[:])
			copy(codes[b*blk:(b+1)*blk], src[2:])
		}
		out.entry.Dtype = compute.Q8_0
		out.entry.QuantBlock = blk
		out.mainBytes = codes
		out.scaleBytes = scales
		return out, nil
	case TensorQ3_K:
		out.entry.Dtype = compute.Q3_K
		out.mainBytes = raw
		return out, nil
	case TensorQ4_K:
		out.entry.Dtype = compute.Q4_K
		out.mainBytes = raw
		return out, nil
	case TensorQ5_K:
		out.entry.Dtype = compute.Q5_K
		out.mainBytes = raw
		return out, nil
	case TensorQ6_K:
		out.entry.Dtype = compute.Q6_K
		out.mainBytes = raw
		return out, nil
	case TensorIQ2_XXS, TensorIQ2_XS, TensorIQ2_S, TensorIQ1_M, TensorIQ3_XXS, TensorIQ3_S, TensorIQ4_XS:
		out.entry.Dtype = inkling2RawIQDtype[typ]
		out.mainBytes = raw
		return out, nil
	case TensorQ2_0, TensorQ2_0G64:
		codes, scales, blk, err := inkling2Q2_0Split(typ, raw, rows, cols)
		if err != nil {
			return out, err
		}
		out.entry.Dtype = compute.Q2_0
		out.entry.QuantBlock = blk
		out.mainBytes = codes
		if len(scales) > 0 {
			out.scaleBytes = unsafe.Slice((*byte)(unsafe.Pointer(&scales[0])), len(scales)*4)
		}
		return out, nil
	case TensorIQ4_NL:
		padded, padK := inkling2PadIQ4NL(raw, rows, cols)
		out.entry.Dtype = compute.IQ4_NL
		out.entry.PadK = padK
		out.mainBytes = padded
		return out, nil
	case TensorF32, TensorF16, TensorBF16:
		rb, err := inkling2RowBytes(typ, cols)
		if err != nil {
			return out, err
		}
		f := make([]float32, rows*cols)
		for r := 0; r < rows; r++ {
			if err := inkling2DequantRow(typ, raw[r*rb:(r+1)*rb], f[r*cols:(r+1)*cols]); err != nil {
				return out, err
			}
		}
		out.entry.Dtype = compute.F32
		out.mainBytes = unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4)
		return out, nil
	default:
		return out, &UnsupportedInkling2LoopTensorTypeError{Type: typ}
	}
}

func packHostVecs(w *model.Inkling2LoopWeights) ([]float32, []Inkling2SlabHostVec) {
	var arena []float32
	var descs []Inkling2SlabHostVec
	add := func(role string, layer, sub int, v []float32) {
		if len(v) == 0 {
			return
		}
		off := len(arena)
		arena = append(arena, v...)
		descs = append(descs, Inkling2SlabHostVec{Role: role, Layer: layer, SubIdx: sub, Offset: off, Len: len(v)})
	}
	add("tok_norm", -1, 0, w.TokNorm)
	add("output_norm", -1, 0, w.OutputNorm)
	add("output_res_query", -1, 0, w.OutputResQuery)
	for i := range w.Layers {
		lw := &w.Layers[i]
		add("attn_norm", i, 0, lw.AttnNorm)
		add("q_inp_norm", i, 0, lw.QInpNorm)
		add("k_inp_norm", i, 0, lw.KInpNorm)
		add("v_inp_norm", i, 0, lw.VInpNorm)
		add("q_clip", i, 0, lw.QClip)
		add("rel_bias", i, 0, lw.RelBias)
		add("rel_clip", i, 0, lw.RelClip)
		add("k_conv", i, 0, lw.KConv)
		add("v_conv", i, 0, lw.VConv)
		add("attn_post_conv", i, 0, lw.AttnPostConv)
		add("ffn_post_conv", i, 0, lw.FFNPostConv)
		for s, r := range lw.AttnResQuery {
			add("attn_res_query", i, s, r)
		}
		add("ffn_res_query", i, 0, lw.FFNResQuery)
		add("ffn_norm", i, 0, lw.FFNNorm)
		add("exp_probs_bias", i, 0, lw.ExpProbsBias)
		add("gate_up_scale", i, 0, lw.GateUpScale)
		add("down_scale", i, 0, lw.DownScale)
	}
	for i := range w.Controllers {
		cw := &w.Controllers[i]
		for c := range cw.MsgQuery {
			add("ctrl_msg_query", i, c, cw.MsgQuery[c])
		}
	}
	return arena, descs
}

func unpackHostVecs(w *model.Inkling2LoopWeights, arena []float32, descs []Inkling2SlabHostVec) {
	for _, d := range descs {
		v := make([]float32, d.Len)
		copy(v, arena[d.Offset:d.Offset+d.Len])
		switch d.Role {
		case "tok_norm":
			w.TokNorm = v
		case "output_norm":
			w.OutputNorm = v
		case "output_res_query":
			w.OutputResQuery = v
		case "attn_norm":
			w.Layers[d.Layer].AttnNorm = v
		case "q_inp_norm":
			w.Layers[d.Layer].QInpNorm = v
		case "k_inp_norm":
			w.Layers[d.Layer].KInpNorm = v
		case "v_inp_norm":
			w.Layers[d.Layer].VInpNorm = v
		case "q_clip":
			w.Layers[d.Layer].QClip = v
		case "rel_bias":
			w.Layers[d.Layer].RelBias = v
		case "rel_clip":
			w.Layers[d.Layer].RelClip = v
		case "k_conv":
			w.Layers[d.Layer].KConv = v
		case "v_conv":
			w.Layers[d.Layer].VConv = v
		case "attn_post_conv":
			w.Layers[d.Layer].AttnPostConv = v
		case "ffn_post_conv":
			w.Layers[d.Layer].FFNPostConv = v
		case "attn_res_query":
			lw := &w.Layers[d.Layer]
			if len(lw.AttnResQuery) <= d.SubIdx {
				grown := make([][]float32, d.SubIdx+1)
				copy(grown, lw.AttnResQuery)
				lw.AttnResQuery = grown
			}
			lw.AttnResQuery[d.SubIdx] = v
		case "ffn_res_query":
			w.Layers[d.Layer].FFNResQuery = v
		case "ffn_norm":
			w.Layers[d.Layer].FFNNorm = v
		case "exp_probs_bias":
			w.Layers[d.Layer].ExpProbsBias = v
		case "gate_up_scale":
			w.Layers[d.Layer].GateUpScale = v
		case "down_scale":
			w.Layers[d.Layer].DownScale = v
		case "ctrl_msg_query":
			w.Controllers[d.Layer].MsgQuery[d.SubIdx] = v
		}
	}
}

type inkling2VMMSlabCloser struct {
	vmm       compute.VMMSlabBackend
	base      unsafe.Pointer
	slabBytes int64
	next      io.Closer
}

func (c *inkling2VMMSlabCloser) Close() error {
	var first error
	if c.vmm != nil && c.base != nil {
		if err := c.vmm.ReleaseVMMSlab(c.base, c.slabBytes); err != nil {
			first = err
		}
		c.base = nil
	}
	if c.next != nil {
		if err := c.next.Close(); err != nil && first == nil {
			first = err
		}
	}
	return first
}

func OpenInkling2LoopDeviceToVMMSlab(path string, be compute.Backend) (*Inkling2LoopModel, int, unsafe.Pointer, int64, *Inkling2SlabManifest, error) {
	vmm, ok := be.(compute.VMMSlabBackend)
	if !ok || !vmm.VMMAvailable() {
		return nil, -1, nil, 0, nil, fmt.Errorf("inkling2 vmm slab: backend does not support CUDA VMM")
	}
	sz, mt, sum, err := inkling2GGUFIdentity(path)
	if err != nil {
		return nil, -1, nil, 0, nil, err
	}
	var mappedShards []inkling2MappedShard
	m, err := openInkling2Loop(path, func(shards []inkling2MappedShard, _ *File) io.Closer {
		mappedShards = shards
		return nil
	})
	if err != nil {
		return nil, -1, nil, 0, nil, err
	}
	defer func() {
		if m != nil && m.closer != nil && err != nil {
			_ = m.Close()
		}
	}()

	var payloads []inkling2PreparedSlabPayload
	var hostMats []Inkling2SlabHostMat

	if emb, ok := m.Weights.TokEmbd.(inkling2QuantEmbedding); ok && emb.m != nil && len(emb.m.raw) > 0 {
		hostMats = append(hostMats, makeInkling2SlabHostMat("tok_embd", -1, 0, emb.m, mappedShards))
	}

	var totalBytes int64
	addMat := func(role string, layer, ctrlIdx int, mat model.Inkling2LoopMatrix) error {
		if mat == nil {
			return nil
		}
		q, ok := mat.(*inkling2QuantMatrix)
		if !ok {
			return nil
		}
		if inkling2MatrixStaysHost(q) {
			hostMats = append(hostMats, makeInkling2SlabHostMat(role, layer, ctrlIdx, q, mappedShards))
			return nil
		}
		p, err := prepareInkling2SlabPayload(q.typ, q.raw, q.rows, q.cols)
		if err != nil {
			return err
		}
		p.entry.Role = role
		p.entry.Layer = layer
		p.entry.CtrlIdx = ctrlIdx
		p.entry.Offset = totalBytes
		p.entry.Bytes = int64(len(p.mainBytes))
		totalBytes = align256(totalBytes + p.entry.Bytes)
		if len(p.scaleBytes) > 0 {
			p.entry.ScaleOffset = totalBytes
			p.entry.ScaleBytes = int64(len(p.scaleBytes))
			totalBytes = align256(totalBytes + p.entry.ScaleBytes)
		}
		payloads = append(payloads, p)
		return nil
	}
	addExps := func(role string, layer int, exps model.Inkling2LoopExperts) error {
		if exps == nil {
			return nil
		}
		q, ok := exps.(*inkling2QuantExperts)
		if !ok {
			return nil
		}
		p, err := prepareInkling2SlabPayload(q.typ, q.raw, q.experts*q.rows, q.cols)
		if err != nil {
			return err
		}
		p.entry.IsExpert = true
		p.entry.Role = role
		p.entry.Layer = layer
		p.entry.Rows = q.rows
		p.entry.Cols = q.cols
		p.entry.Experts = q.experts
		p.entry.Offset = totalBytes
		p.entry.Bytes = int64(len(p.mainBytes))
		totalBytes = align256(totalBytes + p.entry.Bytes)
		if len(p.scaleBytes) > 0 {
			p.entry.ScaleOffset = totalBytes
			p.entry.ScaleBytes = int64(len(p.scaleBytes))
			totalBytes = align256(totalBytes + p.entry.ScaleBytes)
		}
		payloads = append(payloads, p)
		return nil
	}

	w := m.Weights
	if err = addMat("output", -1, 0, w.Output); err != nil {
		return nil, -1, nil, 0, nil, err
	}
	for i := range w.Layers {
		lw := &w.Layers[i]
		for _, spec := range []struct {
			role string
			mat  model.Inkling2LoopMatrix
		}{
			{"wq", lw.Wq}, {"wk", lw.Wk}, {"wv", lw.Wv}, {"wo", lw.Wo},
			{"gate", lw.Gate}, {"rel", lw.Rel}, {"sink_proj", lw.SinkProj},
			{"router", lw.Router}, {"k_conv_proj", lw.KConvProj}, {"v_conv_proj", lw.VConvProj},
		} {
			if err = addMat(spec.role, i, 0, spec.mat); err != nil {
				return nil, -1, nil, 0, nil, err
			}
		}
		if err = addExps("gate_up", i, lw.GateUp); err != nil {
			return nil, -1, nil, 0, nil, err
		}
		if err = addExps("down", i, lw.Down); err != nil {
			return nil, -1, nil, 0, nil, err
		}
	}
	for i := range w.Controllers {
		cw := &w.Controllers[i]
		for c := range cw.Down {
			if err = addMat("ctrl_down", i, c, cw.Down[c]); err != nil {
				return nil, -1, nil, 0, nil, err
			}
			if err = addMat("ctrl_gain", i, c, cw.Gain[c]); err != nil {
				return nil, -1, nil, 0, nil, err
			}
			if err = addMat("ctrl_forget", i, c, cw.Forget[c]); err != nil {
				return nil, -1, nil, 0, nil, err
			}
		}
	}

	base, alignedBytes, exportFD, err := vmm.CreateVMMSlab(totalBytes)
	if err != nil {
		return nil, -1, nil, 0, nil, err
	}
	for _, p := range payloads {
		if len(p.mainBytes) > 0 {
			if err = vmm.CopyToVMMSlab(unsafe.Add(base, int(p.entry.Offset)), p.mainBytes); err != nil {
				_ = vmm.ReleaseVMMSlab(base, alignedBytes)
				return nil, -1, nil, 0, nil, err
			}
		}
		if len(p.scaleBytes) > 0 {
			if err = vmm.CopyToVMMSlab(unsafe.Add(base, int(p.entry.ScaleOffset)), p.scaleBytes); err != nil {
				_ = vmm.ReleaseVMMSlab(base, alignedBytes)
				return nil, -1, nil, 0, nil, err
			}
		}
	}

	arena, vecDescs := packHostVecs(w)
	var arenaBytes []byte
	if len(arena) > 0 {
		arenaBytes = make([]byte, len(arena)*4)
		copy(arenaBytes, unsafe.Slice((*byte)(unsafe.Pointer(&arena[0])), len(arena)*4))
	}
	entries := make([]Inkling2SlabDeviceEntry, len(payloads))
	for i, p := range payloads {
		entries[i] = p.entry
	}
	manifest := &Inkling2SlabManifest{
		Version:            Inkling2SlabLayoutVersion,
		GGUFPath:           path,
		GGUFSize:           sz,
		GGUFMtimeUnixNano:  mt,
		GGUFIdentitySHA256: sum,
		Arch:               m.Arch,
		HP:                 m.HP,
		Placement:          Inkling2DevicePlacement{ResidentLayers: len(w.Layers)},
		SlabBytes:          alignedBytes,
		Float32ArenaBytes:  arenaBytes,
		HostVecs:           vecDescs,
		HostMats:           hostMats,
		DeviceEntries:      entries,
	}
	if err = bindInkling2SlabEntries(m, be, vmm, base, alignedBytes, entries); err != nil {
		_ = vmm.ReleaseVMMSlab(base, alignedBytes)
		return nil, -1, nil, 0, nil, err
	}
	m.SpecDefault = Inkling2CUDASpecDefault(be)
	return m, exportFD, base, alignedBytes, manifest, nil
}

func AttachInkling2LoopDeviceFromVMMSlab(be compute.Backend, importFD int, ggufPath string, manifest *Inkling2SlabManifest) (*Inkling2LoopModel, error) {
	if err := ValidateInkling2SlabManifest(manifest, ggufPath); err != nil {
		return nil, err
	}
	vmm, ok := be.(compute.VMMSlabBackend)
	if !ok || !vmm.VMMAvailable() {
		return nil, fmt.Errorf("inkling2 vmm slab: backend does not support CUDA VMM")
	}
	base, err := vmm.ImportVMMSlab(importFD, manifest.SlabBytes)
	if err != nil {
		return nil, err
	}

	w := &model.Inkling2LoopWeights{
		Layers:      make([]model.Inkling2LoopLayerWeights, manifest.HP.Layers),
		Controllers: make([]model.Inkling2LoopControllerWeights, len(manifest.HP.LocalLayer)),
	}
	if manifest.HP.CoreEnd > manifest.HP.CoreStart {
		w.Controllers = make([]model.Inkling2LoopControllerWeights, manifest.HP.CoreEnd-manifest.HP.CoreStart)
	} else {
		w.Controllers = nil
	}
	var arena []float32
	if len(manifest.Float32ArenaBytes) >= 4 {
		arena = unsafe.Slice((*float32)(unsafe.Pointer(&manifest.Float32ArenaBytes[0])), len(manifest.Float32ArenaBytes)/4)
	}
	unpackHostVecs(w, arena, manifest.HostVecs)

	mapped := make(map[string][]byte)
	var mmapClosers inkling2Closers
	for _, hm := range manifest.HostMats {
		raw := hm.Raw
		if len(raw) == 0 && hm.ShardPath != "" && hm.ByteLen > 0 {
			data, ok := mapped[hm.ShardPath]
			if !ok {
				var mc io.Closer
				data, mc, err = inkling2MapFile(hm.ShardPath)
				if err != nil {
					_ = mmapClosers.Close()
					_ = vmm.ReleaseVMMSlab(base, manifest.SlabBytes)
					return nil, fmt.Errorf("inkling2 vmm slab: map %s: %w", hm.ShardPath, err)
				}
				mapped[hm.ShardPath] = data
				mmapClosers = append(mmapClosers, mc)
			}
			if hm.FileOffset < 0 || hm.FileOffset+hm.ByteLen > int64(len(data)) {
				_ = mmapClosers.Close()
				_ = vmm.ReleaseVMMSlab(base, manifest.SlabBytes)
				return nil, fmt.Errorf("inkling2 vmm slab: host mat %s out of range", hm.Name)
			}
			raw = data[hm.FileOffset : hm.FileOffset+hm.ByteLen]
		}
		qm := &inkling2QuantMatrix{
			name: hm.Name, typ: hm.Typ, raw: raw,
			rows: hm.Rows, cols: hm.Cols, rowBytes: hm.RowBytes,
		}
		if hm.Role == "tok_embd" {
			w.TokEmbd = inkling2QuantEmbedding{m: qm}
		} else {
			assignInkling2Matrix(w, hm.Role, hm.Layer, hm.CtrlIdx, qm)
		}
	}

	m := &Inkling2LoopModel{
		HP:      manifest.HP,
		Arch:    manifest.Arch,
		path:    manifest.GGUFPath,
		Weights: w,
		closer:  mmapClosers,
	}
	if err := bindInkling2SlabEntries(m, be, vmm, base, manifest.SlabBytes, manifest.DeviceEntries); err != nil {
		_ = vmm.ReleaseVMMSlab(base, manifest.SlabBytes)
		return nil, err
	}
	m.SpecDefault = Inkling2CUDASpecDefault(be)
	return m, nil
}

func bindInkling2SlabEntries(m *Inkling2LoopModel, be compute.Backend, vmm compute.VMMSlabBackend, base unsafe.Pointer, slabBytes int64, entries []Inkling2SlabDeviceEntry) error {
	w := m.Weights
	for _, e := range entries {
		ptr := unsafe.Add(base, int(e.Offset))
		var scales unsafe.Pointer
		if e.ScaleBytes > 0 {
			scales = unsafe.Add(base, int(e.ScaleOffset))
		}
		var q *compute.QuantSpec
		switch e.Dtype {
		case compute.NVFP4:
			q = &compute.QuantSpec{Block: compute.NVFP4BlockSize, Axis: 2, Bits: 4, Symmetric: true, Scale: []float32{1}}
		case compute.Q8_0:
			q = &compute.QuantSpec{Block: e.QuantBlock, Axis: 2, Bits: 8, Symmetric: true}
		case compute.Q2_0:
			q = &compute.QuantSpec{Block: e.QuantBlock, Axis: 2, Bits: 2, Symmetric: true}
		}
		rows := e.Rows
		if e.IsExpert {
			rows = e.Experts * e.Rows
		}
		t := vmm.NewSlabTensor(ptr, int(e.Bytes), scales, int(e.ScaleBytes), []int{rows, e.PadK}, e.Dtype, e.Layout, q)
		if e.IsExpert {
			exps := &inkling2DeviceExperts{be: be, stack: t, w: make([]compute.Tensor, e.Experts), rows: e.Rows, cols: e.Cols, padK: e.PadK}
			for x := range exps.w {
				rv, err := compute.RowView(be, t, x*e.Rows, e.Rows)
				if err != nil {
					return fmt.Errorf("inkling2 vmm slab: expert %d %s: %w", x, e.Role, err)
				}
				exps.w[x] = rv
			}
			if e.Role == "gate_up" {
				w.Layers[e.Layer].GateUp = exps
			} else {
				w.Layers[e.Layer].Down = exps
			}
			continue
		}
		dm := &inkling2DeviceMatrix{be: be, w: t, rows: e.Rows, cols: e.Cols, padK: e.PadK}
		assignInkling2Matrix(w, e.Role, e.Layer, e.CtrlIdx, dm)
	}
	w.Batcher = &inkling2DeviceBatcher{be: be}
	m.closer = &inkling2VMMSlabCloser{vmm: vmm, base: base, slabBytes: slabBytes, next: m.closer}
	return nil
}

func makeInkling2SlabHostMat(role string, layer, ctrlIdx int, q *inkling2QuantMatrix, mappedShards []inkling2MappedShard) Inkling2SlabHostMat {
	hm := Inkling2SlabHostMat{
		Role: role, Layer: layer, CtrlIdx: ctrlIdx, Name: q.name,
		Typ: q.typ, Rows: q.rows, Cols: q.cols, RowBytes: q.rowBytes,
	}
	if len(q.raw) == 0 {
		return hm
	}
	p0 := uintptr(unsafe.Pointer(&q.raw[0]))
	for _, sh := range mappedShards {
		if len(sh.data) == 0 {
			continue
		}
		s0 := uintptr(unsafe.Pointer(&sh.data[0]))
		if p0 >= s0 && p0+uintptr(len(q.raw)) <= s0+uintptr(len(sh.data)) {
			hm.ShardPath = sh.path
			hm.FileOffset = int64(p0 - s0)
			hm.ByteLen = int64(len(q.raw))
			return hm
		}
	}
	rawCopy := make([]byte, len(q.raw))
	copy(rawCopy, q.raw)
	hm.Raw = rawCopy
	return hm
}

func assignInkling2Matrix(w *model.Inkling2LoopWeights, role string, layer, ctrlIdx int, mat model.Inkling2LoopMatrix) {
	switch role {
	case "output":
		w.Output = mat
	case "wq":
		w.Layers[layer].Wq = mat
	case "wk":
		w.Layers[layer].Wk = mat
	case "wv":
		w.Layers[layer].Wv = mat
	case "wo":
		w.Layers[layer].Wo = mat
	case "gate":
		w.Layers[layer].Gate = mat
	case "rel":
		w.Layers[layer].Rel = mat
	case "sink_proj":
		w.Layers[layer].SinkProj = mat
	case "router":
		w.Layers[layer].Router = mat
	case "k_conv_proj":
		w.Layers[layer].KConvProj = mat
	case "v_conv_proj":
		w.Layers[layer].VConvProj = mat
	case "ctrl_down":
		w.Controllers[layer].Down[ctrlIdx] = mat
	case "ctrl_gain":
		w.Controllers[layer].Gain[ctrlIdx] = mat
	case "ctrl_forget":
		w.Controllers[layer].Forget[ctrlIdx] = mat
	}
}

var inkling2WarmStandbyAttachMu sync.Mutex

func SetInkling2SlabTimingNote(start time.Time) time.Duration {
	return time.Since(start)
}
