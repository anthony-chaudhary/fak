package ggufload

import (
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

const Inkling2SlabLayoutVersion uint32 = TensorSlabLayoutVersion

type Inkling2SlabDeviceEntry = SlabDeviceEntry

type Inkling2SlabHostVec = SlabHostVec

type Inkling2SlabHostMat = SlabHostMat

type Inkling2SlabHostExperts = SlabHostExperts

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
	HostExperts        []Inkling2SlabHostExperts
	LRUEnabled         bool
	LRUAdmitThreshold  int
	LRUReserveBytes    int64
	FullLayers         int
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
	return GGUFIdentity(path)
}

func ValidateInkling2SlabManifest(m *Inkling2SlabManifest, ggufPath string) error {
	if m == nil {
		return fmt.Errorf("inkling2 vmm slab: nil manifest")
	}
	return ValidateTensorSlabManifest(m.ToGeneric(), ggufPath)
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
	p, err := PrepareSlabTensorPayload(typ, raw, rows, cols)
	return inkling2PreparedSlabPayload{
		entry:      p.Entry,
		mainBytes:  p.MainBytes,
		scaleBytes: p.ScaleBytes,
	}, err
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

func inkling2LayerVecSlot(lw *model.Inkling2LoopLayerWeights, role string) (*[]float32, bool) {
	switch role {
	case "attn_norm":
		return &lw.AttnNorm, true
	case "q_inp_norm":
		return &lw.QInpNorm, true
	case "k_inp_norm":
		return &lw.KInpNorm, true
	case "v_inp_norm":
		return &lw.VInpNorm, true
	case "q_clip":
		return &lw.QClip, true
	case "rel_bias":
		return &lw.RelBias, true
	case "rel_clip":
		return &lw.RelClip, true
	case "k_conv":
		return &lw.KConv, true
	case "v_conv":
		return &lw.VConv, true
	case "attn_post_conv":
		return &lw.AttnPostConv, true
	case "ffn_post_conv":
		return &lw.FFNPostConv, true
	case "ffn_res_query":
		return &lw.FFNResQuery, true
	case "ffn_norm":
		return &lw.FFNNorm, true
	case "exp_probs_bias":
		return &lw.ExpProbsBias, true
	case "gate_up_scale":
		return &lw.GateUpScale, true
	case "down_scale":
		return &lw.DownScale, true
	default:
		return nil, false
	}
}

func unpackHostVecs(w *model.Inkling2LoopWeights, arena []float32, descs []Inkling2SlabHostVec) error {
	for i, d := range descs {
		if d.Offset < 0 || d.Len < 0 || d.Offset > len(arena) || d.Len > len(arena)-d.Offset {
			return fmt.Errorf("inkling2 vmm slab: host vec %d (%s) out of arena bounds [%d+%d > %d]", i, d.Role, d.Offset, d.Len, len(arena))
		}
		v := make([]float32, d.Len)
		copy(v, arena[d.Offset:d.Offset+d.Len])
		switch d.Role {
		case "tok_norm":
			w.TokNorm = v
		case "output_norm":
			w.OutputNorm = v
		case "output_res_query":
			w.OutputResQuery = v
		case "attn_res_query":
			if d.Layer < 0 || d.Layer >= len(w.Layers) {
				return fmt.Errorf("inkling2 vmm slab: host vec %d (%s) layer %d out of range [0,%d)", i, d.Role, d.Layer, len(w.Layers))
			}
			if d.SubIdx < 0 || d.SubIdx >= 1024 {
				return fmt.Errorf("inkling2 vmm slab: host vec %d (%s) subidx %d out of range", i, d.Role, d.SubIdx)
			}
			lw := &w.Layers[d.Layer]
			if len(lw.AttnResQuery) <= d.SubIdx {
				grown := make([][]float32, d.SubIdx+1)
				copy(grown, lw.AttnResQuery)
				lw.AttnResQuery = grown
			}
			lw.AttnResQuery[d.SubIdx] = v
		case "ctrl_msg_query":
			if d.Layer < 0 || d.Layer >= len(w.Controllers) {
				return fmt.Errorf("inkling2 vmm slab: host vec %d (%s) controller layer %d out of range [0,%d)", i, d.Role, d.Layer, len(w.Controllers))
			}
			if d.SubIdx < 0 || d.SubIdx >= len(w.Controllers[d.Layer].MsgQuery) {
				return fmt.Errorf("inkling2 vmm slab: host vec %d (%s) controller subidx %d out of range [0,%d)", i, d.Role, d.SubIdx, len(w.Controllers[d.Layer].MsgQuery))
			}
			w.Controllers[d.Layer].MsgQuery[d.SubIdx] = v
		default:
			var probe model.Inkling2LoopLayerWeights
			if _, ok := inkling2LayerVecSlot(&probe, d.Role); !ok {
				continue
			}
			if d.Layer < 0 || d.Layer >= len(w.Layers) {
				return fmt.Errorf("inkling2 vmm slab: host vec %d (%s) layer %d out of range [0,%d)", i, d.Role, d.Layer, len(w.Layers))
			}
			slot, _ := inkling2LayerVecSlot(&w.Layers[d.Layer], d.Role)
			*slot = v
		}
	}
	return nil
}

type inkling2VMMSlabCloser struct {
	vmm       compute.VMMSlabBackend
	be        compute.Backend
	base      unsafe.Pointer
	slabBytes int64
	placement Inkling2DevicePlacement
	tensors   []compute.Tensor
	cleanup   []func()
	lruPools  []*ink2LayerLRUPool
	next      io.Closer
}

func (c *inkling2VMMSlabCloser) Close() error {
	var first error
	c.lruPools = nil
	for _, fn := range c.cleanup {
		fn()
	}
	c.cleanup = nil
	if c.be != nil {
		for _, t := range c.tensors {
			c.be.Free(t)
		}
	}
	c.tensors = nil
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

type inkling2SlabUploadItem struct {
	entry Inkling2SlabDeviceEntry
	mat   *inkling2QuantMatrix
	exps  *inkling2QuantExperts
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
	return openInkling2LoopModelToVMMSlab(m, mappedShards, path, sz, mt, sum, be, vmm)
}

type inkling2SlabPlan struct {
	items       []inkling2SlabUploadItem
	hostMats    []Inkling2SlabHostMat
	hostExperts []Inkling2SlabHostExperts
	totalBytes  int64
	denseBytes  int64
	fullLayers  int
	lruEnabled  bool
	lruAdmit    int
	lruReserve  int64
}

func openInkling2LoopModelToVMMSlab(m *Inkling2LoopModel, mappedShards []inkling2MappedShard, path string, sz, mt int64, sum [32]byte, be compute.Backend, vmm compute.VMMSlabBackend) (*Inkling2LoopModel, int, unsafe.Pointer, int64, *Inkling2SlabManifest, error) {
	plan, err := planInkling2VMMSlabLayout(m, mappedShards, be)
	if err != nil {
		return nil, -1, nil, 0, nil, err
	}
	base, alignedBytes, exportFD, err := vmm.CreateVMMSlab(plan.totalBytes)
	if err != nil {
		return nil, -1, nil, 0, nil, err
	}
	if err = uploadInkling2VMMSlabParallel(vmm, base, plan.items, mappedShards); err != nil {
		_ = vmm.ReleaseVMMSlab(base, alignedBytes)
		return nil, -1, nil, 0, nil, err
	}

	arena, vecDescs := packHostVecs(m.Weights)
	var arenaBytes []byte
	if len(arena) > 0 {
		arenaBytes = make([]byte, len(arena)*4)
		copy(arenaBytes, unsafe.Slice((*byte)(unsafe.Pointer(&arena[0])), len(arena)*4))
	}
	entries := make([]Inkling2SlabDeviceEntry, len(plan.items))
	for i, it := range plan.items {
		entries[i] = it.entry
	}
	placement := Inkling2DevicePlacement{
		ResidentLayers:   len(m.Weights.Layers),
		DenseBytes:       plan.denseBytes,
		ResidentBytes:    alignedBytes - plan.denseBytes,
		MappedHostStacks: len(plan.hostExperts),
	}
	manifest := &Inkling2SlabManifest{
		Version:            Inkling2SlabLayoutVersion,
		GGUFPath:           path,
		GGUFSize:           sz,
		GGUFMtimeUnixNano:  mt,
		GGUFIdentitySHA256: sum,
		Arch:               m.Arch,
		HP:                 m.HP,
		Placement:          placement,
		SlabBytes:          alignedBytes,
		Float32ArenaBytes:  arenaBytes,
		HostVecs:           vecDescs,
		HostMats:           plan.hostMats,
		HostExperts:        plan.hostExperts,
		LRUEnabled:         plan.lruEnabled,
		LRUAdmitThreshold:  plan.lruAdmit,
		LRUReserveBytes:    plan.lruReserve,
		FullLayers:         plan.fullLayers,
		DeviceEntries:      entries,
	}
	if err = bindInkling2SlabEntries(m, be, vmm, base, alignedBytes, entries, placement); err != nil {
		_ = m.Close()
		return nil, -1, nil, 0, nil, err
	}
	m.SpecDefault = Inkling2CUDASpecDefault(be)
	return m, exportFD, base, alignedBytes, manifest, nil
}

func planInkling2VMMSlabLayout(m *Inkling2LoopModel, mappedShards []inkling2MappedShard, be compute.Backend) (*inkling2SlabPlan, error) {
	plan := &inkling2SlabPlan{}
	if emb, ok := m.Weights.TokEmbd.(inkling2QuantEmbedding); ok && emb.m != nil && len(emb.m.raw) > 0 {
		plan.hostMats = append(plan.hostMats, makeInkling2SlabHostMat("tok_embd", -1, 0, emb.m, mappedShards))
	}
	addMat := func(role string, layer, ctrlIdx int, mat model.Inkling2LoopMatrix) error {
		q, ok := mat.(*inkling2QuantMatrix)
		if mat == nil || !ok {
			return nil
		}
		if inkling2MatrixStaysHost(q) {
			plan.hostMats = append(plan.hostMats, makeInkling2SlabHostMat(role, layer, ctrlIdx, q, mappedShards))
			return nil
		}
		p, err := prepareInkling2SlabPayload(q.typ, q.raw, q.rows, q.cols)
		if err != nil {
			return err
		}
		entry := p.entry
		entry.Role = role
		entry.Layer = layer
		entry.CtrlIdx = ctrlIdx
		entry.Offset = plan.totalBytes
		entry.Bytes = int64(len(p.mainBytes))
		plan.totalBytes = align256(plan.totalBytes + entry.Bytes)
		if len(p.scaleBytes) > 0 {
			entry.ScaleOffset = plan.totalBytes
			entry.ScaleBytes = int64(len(p.scaleBytes))
			plan.totalBytes = align256(plan.totalBytes + entry.ScaleBytes)
		}
		plan.items = append(plan.items, inkling2SlabUploadItem{entry: entry, mat: q})
		return nil
	}
	w := m.Weights
	if err := addMat("output", -1, 0, w.Output); err != nil {
		return nil, err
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
			if err := addMat(spec.role, i, 0, spec.mat); err != nil {
				return nil, err
			}
		}
	}
	for i := range w.Controllers {
		cw := &w.Controllers[i]
		for c := range cw.Down {
			if err := addMat("ctrl_down", i, c, cw.Down[c]); err != nil {
				return nil, err
			}
			if err := addMat("ctrl_gain", i, c, cw.Gain[c]); err != nil {
				return nil, err
			}
			if err := addMat("ctrl_forget", i, c, cw.Forget[c]); err != nil {
				return nil, err
			}
		}
	}
	plan.denseBytes = plan.totalBytes
	if err := planInkling2VMMSlabExperts(m, mappedShards, be, plan); err != nil {
		return nil, err
	}
	return plan, nil
}

func planInkling2VMMSlabExperts(m *Inkling2LoopModel, mappedShards []inkling2MappedShard, be compute.Backend, plan *inkling2SlabPlan) error {
	w := m.Weights
	numLayers := len(w.Layers)
	fullLayers := numLayers
	mode := inkling2ExpertLRUModeFor(os.LookupEnv)
	if numLayers > 0 && mode != inkling2ExpertLRUOff {
		var pairBytes int64
		for _, e := range []model.Inkling2LoopExperts{w.Layers[0].GateUp, w.Layers[0].Down} {
			if q, ok := e.(*inkling2QuantExperts); ok && q.experts > 0 {
				p, err := prepareInkling2SlabPayload(q.typ, q.raw, q.experts*q.rows, q.cols)
				if err != nil {
					return err
				}
				pairBytes += (int64(len(p.mainBytes)) + int64(len(p.scaleBytes))) / int64(q.experts)
			}
		}
		if pairBytes > 0 {
			totalVRAM, freeVRAM, vramKnown := compute.DeviceMemoryInfo(be)
			if !vramKnown || freeVRAM == compute.FreeUnknown || freeVRAM <= 0 {
				freeVRAM = totalVRAM
			}
			plan.lruReserve = inkling2LRUReserveBytesAuto(os.LookupEnv, freeVRAM, totalVRAM)
			availVRAM := freeVRAM - plan.denseBytes - plan.lruReserve
			if mode == inkling2ExpertLRUOn || (vramKnown && freeVRAM > 0) {
				fullLayers = inkling2LRUFullLayersAuto(os.LookupEnv, numLayers, m.HP.Experts, m.HP.ExpertsUsed, pairBytes, availVRAM, inkling2HostUsableRAM())
			}
		}
	}
	plan.fullLayers = fullLayers
	if fullLayers < numLayers {
		plan.lruEnabled = true
		plan.lruAdmit = inkling2ExpertLRUAdmitThreshold(os.LookupEnv)
	}
	addExps := func(role string, layer int, exps model.Inkling2LoopExperts) error {
		q, ok := exps.(*inkling2QuantExperts)
		if exps == nil || !ok {
			return nil
		}
		p, err := prepareInkling2SlabPayload(q.typ, q.raw, q.experts*q.rows, q.cols)
		if err != nil {
			return err
		}
		entry := p.entry
		entry.IsExpert = true
		entry.Role = role
		entry.Layer = layer
		entry.Rows = q.rows
		entry.Cols = q.cols
		entry.Experts = q.experts
		entry.Offset = plan.totalBytes
		entry.Bytes = int64(len(p.mainBytes))
		plan.totalBytes = align256(plan.totalBytes + entry.Bytes)
		if len(p.scaleBytes) > 0 {
			entry.ScaleOffset = plan.totalBytes
			entry.ScaleBytes = int64(len(p.scaleBytes))
			plan.totalBytes = align256(plan.totalBytes + entry.ScaleBytes)
		}
		plan.items = append(plan.items, inkling2SlabUploadItem{entry: entry, exps: q})
		return nil
	}
	for i := range w.Layers {
		lw := &w.Layers[i]
		if i < fullLayers {
			if err := addExps("gate_up", i, lw.GateUp); err != nil {
				return err
			}
			if err := addExps("down", i, lw.Down); err != nil {
				return err
			}
			continue
		}
		for _, spec := range []struct {
			role string
			exps model.Inkling2LoopExperts
		}{
			{"gate_up", lw.GateUp},
			{"down", lw.Down},
		} {
			if q, ok := spec.exps.(*inkling2QuantExperts); ok {
				plan.hostExperts = append(plan.hostExperts, makeInkling2SlabHostExperts(spec.role, i, q, mappedShards))
			}
		}
	}
	return nil
}

func AttachInkling2LoopDeviceFromVMMSlab(be compute.Backend, importFD int, ggufPath string, manifest *Inkling2SlabManifest) (*Inkling2LoopModel, error) {
	if err := ValidateTensorSlabManifest(manifest.ToGeneric(), ggufPath); err != nil {
		return nil, err
	}
	if manifest.HP.Layers < 0 {
		return nil, fmt.Errorf("inkling2 vmm slab: invalid layer count %d", manifest.HP.Layers)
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
	if err := unpackHostVecs(w, arena, manifest.HostVecs); err != nil {
		_ = vmm.ReleaseVMMSlab(base, manifest.SlabBytes)
		return nil, err
	}

	mapped := make(map[string][]byte)
	var mmapClosers inkling2Closers
	cleanupAttach := func() {
		_ = mmapClosers.Close()
		_ = vmm.ReleaseVMMSlab(base, manifest.SlabBytes)
	}
	loadShardSlice := func(shardPath string, offset, byteLen int64, raw []byte, label string) ([]byte, error) {
		if len(raw) > 0 {
			return raw, nil
		}
		if shardPath == "" || byteLen <= 0 {
			return nil, nil
		}
		data, ok := mapped[shardPath]
		if !ok {
			var mc io.Closer
			var merr error
			data, mc, merr = inkling2MapFile(shardPath)
			if merr != nil {
				return nil, fmt.Errorf("inkling2 vmm slab: map %s: %w", shardPath, merr)
			}
			mapped[shardPath] = data
			mmapClosers = append(mmapClosers, mc)
		}
		if offset < 0 || offset+byteLen > int64(len(data)) {
			return nil, fmt.Errorf("inkling2 vmm slab: %s out of range", label)
		}
		return data[offset : offset+byteLen], nil
	}

	for _, hm := range manifest.HostMats {
		raw, rerr := loadShardSlice(hm.ShardPath, hm.FileOffset, hm.ByteLen, hm.Raw, "host mat "+hm.Name)
		if rerr != nil {
			cleanupAttach()
			return nil, rerr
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
		closer:  &mmapClosers,
	}
	if err := bindInkling2SlabEntries(m, be, vmm, base, manifest.SlabBytes, manifest.DeviceEntries, manifest.Placement); err != nil {
		_ = m.Close()
		return nil, err
	}
	if len(manifest.HostExperts) > 0 {
		if err := attachInkling2SlabHostExperts(m, be, manifest, loadShardSlice); err != nil {
			_ = m.Close()
			return nil, err
		}
	}
	m.SpecDefault = Inkling2CUDASpecDefault(be)
	return m, nil
}

func bindInkling2SlabEntries(m *Inkling2LoopModel, be compute.Backend, vmm compute.VMMSlabBackend, base unsafe.Pointer, slabBytes int64, entries []Inkling2SlabDeviceEntry, placement Inkling2DevicePlacement) error {
	m.closer = &inkling2VMMSlabCloser{vmm: vmm, be: be, base: base, slabBytes: slabBytes, placement: placement, next: m.closer}
	w := m.Weights
	for _, e := range entries {
		ptr := unsafe.Add(base, e.Offset)
		var scales unsafe.Pointer
		if e.ScaleBytes > 0 {
			scales = unsafe.Add(base, e.ScaleOffset)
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
	return nil
}

type slabHostExpertLayerPair struct {
	layer  int
	gateUp *Inkling2SlabHostExperts
	down   *Inkling2SlabHostExperts
}

func attachInkling2SlabHostExperts(
	m *Inkling2LoopModel,
	be compute.Backend,
	manifest *Inkling2SlabManifest,
	loadShardSlice func(shardPath string, offset, byteLen int64, raw []byte, label string) ([]byte, error),
) error {
	uploader, okMap := be.(compute.MappedHostWeightUploader)
	ptrDev, okPtr := be.(compute.Inkling2ExpertPtrDevice)
	if !okPtr || (!okMap && !inkling2LRUDemandHostEnabled(os.LookupEnv)) {
		return fmt.Errorf("inkling2 vmm slab: hybrid host experts require MappedHostWeightUploader and Inkling2ExpertPtrDevice")
	}
	vc, _ := m.closer.(*inkling2VMMSlabCloser)
	if vc == nil {
		return fmt.Errorf("inkling2 vmm slab: missing slab closer")
	}
	byLayer, layerOrder := groupSlabHostExpertsByLayer(manifest.HostExperts)
	if len(layerOrder) == 0 {
		return nil
	}
	if applyStandbyPrewarmedHostExperts(m, vc, manifest, layerOrder) {
		return nil
	}
	numExperts, slotsPerLayer, err := computeSlabHostExpertSlotBudget(be, manifest, byLayer[layerOrder[0]], len(layerOrder), loadShardSlice)
	if err != nil {
		return err
	}
	admitThreshold := manifest.LRUAdmitThreshold
	if admitThreshold < 1 {
		admitThreshold = 1
	}
	demandHost := inkling2LRUDemandHostActive(os.LookupEnv, admitThreshold, slotsPerLayer, manifest.HP.ExpertsUsed)
	if !demandHost && !okMap {
		return fmt.Errorf("inkling2 vmm slab: hybrid host experts require MappedHostWeightUploader and Inkling2ExpertPtrDevice")
	}
	var totalMappedBytes, totalVRAMSlotsBytes int64
	for _, layerIdx := range layerOrder {
		lp := byLayer[layerIdx]
		pool := &ink2LayerLRUPool{
			lru:    newInk2ExpertLRULazy(numExperts, slotsPerLayer, admitThreshold),
			ptrDev: ptrDev,
		}
		for _, target := range []struct {
			he       *Inkling2SlabHostExperts
			isGateUp bool
		}{
			{lp.gateUp, true},
			{lp.down, false},
		} {
			mapped, vram, err := bindSlabHostExpertStack(m, be, vc, uploader, ptrDev, pool, target.he, layerIdx, slotsPerLayer, okMap, demandHost, target.isGateUp, loadShardSlice)
			if err != nil {
				return err
			}
			totalMappedBytes += mapped
			totalVRAMSlotsBytes += vram
		}
		vc.lruPools = append(vc.lruPools, pool)
	}
	vc.placement.MappedHostBytes = totalMappedBytes
	vc.placement.MappedHostStacks = len(layerOrder) * 2
	vc.placement.ResidentBytes += totalVRAMSlotsBytes
	return nil
}

func groupSlabHostExpertsByLayer(experts []Inkling2SlabHostExperts) (map[int]*slabHostExpertLayerPair, []int) {
	byLayer := make(map[int]*slabHostExpertLayerPair)
	var layerOrder []int
	for i := range experts {
		he := &experts[i]
		lp, exists := byLayer[he.Layer]
		if !exists {
			lp = &slabHostExpertLayerPair{layer: he.Layer}
			byLayer[he.Layer] = lp
			layerOrder = append(layerOrder, he.Layer)
		}
		if he.Role == "gate_up" {
			lp.gateUp = he
		} else {
			lp.down = he
		}
	}
	return byLayer, layerOrder
}

func applyStandbyPrewarmedHostExperts(m *Inkling2LoopModel, vc *inkling2VMMSlabCloser, manifest *Inkling2SlabManifest, layerOrder []int) bool {
	pre := takeStandbyPrewarmedHostExperts(manifest.GGUFPath, manifest.FullLayers, len(layerOrder))
	if pre == nil {
		return false
	}
	vc.tensors = append(vc.tensors, pre.tensors...)
	vc.cleanup = append(vc.cleanup, pre.cleanup...)
	for _, layerIdx := range layerOrder {
		hl, ok := pre.layers[layerIdx]
		if !ok {
			continue
		}
		if hl.gateUp != nil {
			m.Weights.Layers[layerIdx].GateUp = hl.gateUp
		}
		if hl.down != nil {
			m.Weights.Layers[layerIdx].Down = hl.down
		}
		if hl.pool != nil {
			vc.lruPools = append(vc.lruPools, hl.pool)
		}
	}
	vc.placement.MappedHostBytes = pre.mappedBytes
	vc.placement.MappedHostStacks = len(layerOrder) * 2
	vc.placement.ResidentBytes += pre.vramSlotsBytes
	return true
}

func buildSlabQuantExperts(
	he *Inkling2SlabHostExperts,
	loadShardSlice func(shardPath string, offset, byteLen int64, raw []byte, label string) ([]byte, error),
) (*inkling2QuantExperts, error) {
	raw, err := loadShardSlice(he.ShardPath, he.FileOffset, he.ByteLen, he.Raw, fmt.Sprintf("host experts L%d %s", he.Layer, he.Role))
	if err != nil {
		return nil, err
	}
	return &inkling2QuantExperts{
		typ:     he.Typ,
		raw:     raw,
		experts: he.Experts,
		rows:    he.Rows,
		cols:    he.Cols,
	}, nil
}

func computeSlabHostExpertSlotBudget(
	be compute.Backend,
	manifest *Inkling2SlabManifest,
	firstLP *slabHostExpertLayerPair,
	lruLayers int,
	loadShardSlice func(shardPath string, offset, byteLen int64, raw []byte, label string) ([]byte, error),
) (int, int, error) {
	var pairBytes int64
	numExperts := manifest.HP.Experts
	for _, he := range []*Inkling2SlabHostExperts{firstLP.gateUp, firstLP.down} {
		if he == nil {
			continue
		}
		q, err := buildSlabQuantExperts(he, loadShardSlice)
		if err != nil {
			return 0, 0, err
		}
		if numExperts == 0 {
			numExperts = q.experts
		}
		_, _, nbytes, err := inkling2MappedExpertSource(be, q)
		if err != nil {
			return 0, 0, err
		}
		if q.experts > 0 {
			pairBytes += int64(nbytes / q.experts)
		}
	}
	slotsPerLayer := numExperts / 4
	if manifest.HP.ExpertsUsed*2 > slotsPerLayer {
		slotsPerLayer = manifest.HP.ExpertsUsed * 2
	}
	_, freeVRAM, vramKnown := compute.DeviceMemoryInfo(be)
	if vramKnown && freeVRAM > 0 && freeVRAM != compute.FreeUnknown && pairBytes > 0 {
		availVRAM := freeVRAM - manifest.LRUReserveBytes
		if availVRAM > 0 {
			slotsPerLayer = int((availVRAM / int64(lruLayers)) / pairBytes)
		} else {
			slotsPerLayer = 1
		}
	}
	if slotsPerLayer < 1 {
		slotsPerLayer = 1
	}
	if numExperts > 0 && slotsPerLayer > numExperts {
		slotsPerLayer = numExperts
	}
	return numExperts, slotsPerLayer, nil
}

func bindSlabHostExpertStack(
	m *Inkling2LoopModel,
	be compute.Backend,
	vc *inkling2VMMSlabCloser,
	uploader compute.MappedHostWeightUploader,
	ptrDev compute.Inkling2ExpertPtrDevice,
	pool *ink2LayerLRUPool,
	he *Inkling2SlabHostExperts,
	layerIdx, slotsPerLayer int,
	okMap, demandHost, isGateUp bool,
	loadShardSlice func(shardPath string, offset, byteLen int64, raw []byte, label string) ([]byte, error),
) (int64, int64, error) {
	if he == nil {
		return 0, 0, nil
	}
	q, err := buildSlabQuantExperts(he, loadShardSlice)
	if err != nil {
		return 0, 0, err
	}
	source, padK, nbytes, err := inkling2MappedExpertSource(be, q)
	if err != nil {
		return 0, 0, err
	}
	expertBytes := nbytes / q.experts
	useDemand := demandHost && len(q.raw) == nbytes && len(q.raw) > 0
	var mappedRoot compute.Tensor
	var mappedBase unsafe.Pointer
	var hostRaw []byte
	if useDemand {
		hostRaw = q.raw
		mappedBase = unsafe.Pointer(&hostRaw[0])
	} else {
		if !okMap {
			return 0, 0, fmt.Errorf("inkling2 vmm slab: mapped-host backend required for layer %d format %v", layerIdx, q.typ)
		}
		var mapped bool
		mappedRoot, mapped, err = uploader.UploadMappedHostWeight(source, source.Dtype, int64(nbytes))
		if err != nil {
			return 0, 0, err
		}
		if !mapped {
			return 0, 0, fmt.Errorf("inkling2 vmm slab: mapped-host allocation declined layer %d (%d bytes)", layerIdx, nbytes)
		}
		vc.tensors = append(vc.tensors, mappedRoot)
		mappedBase = ptrDev.Ink2TensorBasePtr(mappedRoot)
	}

	slotShape := []int{slotsPerLayer * q.rows, padK}
	zeroRaw := make([]byte, slotsPerLayer*expertBytes)
	var slotHost compute.Tensor
	if q.typ == TensorQ3_K {
		slotHost = compute.NewQ3K(be, slotShape, zeroRaw)
	} else {
		slotHost = compute.NewRawIQ(be, source.Dtype, slotShape, zeroRaw)
	}
	vramPool := be.Upload(slotHost, source.Dtype)
	vc.tensors = append(vc.tensors, vramPool)

	devPtrs, err := ptrDev.Ink2PtrTableAlloc(q.experts)
	if err != nil {
		return 0, 0, err
	}
	vc.cleanup = append(vc.cleanup, func() { ptrDev.Ink2PtrTableFree(devPtrs) })

	vramBase := ptrDev.Ink2TensorBasePtr(vramPool)
	st := &ink2ExpertBufStack{
		devPtrs:     devPtrs,
		hostPtrs:    make([]unsafe.Pointer, q.experts),
		mappedBase:  mappedBase,
		hostRaw:     hostRaw,
		demandHost:  useDemand,
		vramBase:    vramBase,
		vramStack:   vramPool,
		expertBytes: expertBytes,
	}
	for e := 0; e < q.experts; e++ {
		st.hostPtrs[e] = st.uncachedPtr(e)
	}
	if err := ptrDev.Ink2PtrTableWrite(devPtrs, st.hostPtrs); err != nil {
		return 0, 0, err
	}
	if isGateUp {
		pool.gateUp = st
	} else {
		pool.down = st
	}
	stackTensor := mappedRoot
	if useDemand {
		stackTensor = vramPool
		stackTensor.Shape = []int{q.experts * q.rows, padK}
	}
	exps := &inkling2DeviceExperts{
		be:      be,
		stack:   stackTensor,
		devPtrs: devPtrs,
		pool:    pool,
		rows:    q.rows,
		cols:    q.cols,
		padK:    padK,
	}
	if isGateUp {
		m.Weights.Layers[layerIdx].GateUp = exps
	} else {
		m.Weights.Layers[layerIdx].Down = exps
	}
	return int64(nbytes), int64(slotsPerLayer * expertBytes), nil
}

func locateInMappedShards(raw []byte, mappedShards []inkling2MappedShard) (string, int64, int64, bool) {
	if len(raw) == 0 {
		return "", 0, 0, false
	}
	p0 := uintptr(unsafe.Pointer(&raw[0]))
	for _, sh := range mappedShards {
		if len(sh.data) == 0 {
			continue
		}
		s0 := uintptr(unsafe.Pointer(&sh.data[0]))
		if p0 >= s0 && p0+uintptr(len(raw)) <= s0+uintptr(len(sh.data)) {
			return sh.path, int64(p0 - s0), int64(len(raw)), true
		}
	}
	return "", 0, 0, false
}

func makeInkling2SlabHostMat(role string, layer, ctrlIdx int, q *inkling2QuantMatrix, mappedShards []inkling2MappedShard) Inkling2SlabHostMat {
	hm := Inkling2SlabHostMat{
		Role: role, Layer: layer, CtrlIdx: ctrlIdx, Name: q.name,
		Typ: q.typ, Rows: q.rows, Cols: q.cols, RowBytes: q.rowBytes,
	}
	if len(q.raw) == 0 {
		return hm
	}
	if sp, off, blen, ok := locateInMappedShards(q.raw, mappedShards); ok {
		hm.ShardPath = sp
		hm.FileOffset = off
		hm.ByteLen = blen
		return hm
	}
	rawCopy := make([]byte, len(q.raw))
	copy(rawCopy, q.raw)
	hm.Raw = rawCopy
	return hm
}

func makeInkling2SlabHostExperts(role string, layer int, q *inkling2QuantExperts, mappedShards []inkling2MappedShard) Inkling2SlabHostExperts {
	he := Inkling2SlabHostExperts{
		Role: role, Layer: layer, Typ: q.typ,
		Rows: q.rows, Cols: q.cols, Experts: q.experts,
	}
	if len(q.raw) == 0 {
		return he
	}
	if sp, off, blen, ok := locateInMappedShards(q.raw, mappedShards); ok {
		he.ShardPath = sp
		he.FileOffset = off
		he.ByteLen = blen
		return he
	}
	rawCopy := make([]byte, len(q.raw))
	copy(rawCopy, q.raw)
	he.Raw = rawCopy
	return he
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

type inkling2PrewarmedHostLayer struct {
	pool   *ink2LayerLRUPool
	gateUp *inkling2DeviceExperts
	down   *inkling2DeviceExperts
}

type inkling2PrewarmedStandbyHostExperts struct {
	ggufPath       string
	fullLayers     int
	tensors        []compute.Tensor
	cleanup        []func()
	layers         map[int]inkling2PrewarmedHostLayer
	mappedBytes    int64
	vramSlotsBytes int64
}

var (
	standbyPrewarmMu sync.Mutex
	standbyPrewarm   *inkling2PrewarmedStandbyHostExperts
)

func takeStandbyPrewarmedHostExperts(ggufPath string, fullLayers, lruLayers int) *inkling2PrewarmedStandbyHostExperts {
	standbyPrewarmMu.Lock()
	defer standbyPrewarmMu.Unlock()
	p := standbyPrewarm
	if p == nil || p.ggufPath != ggufPath || p.fullLayers != fullLayers || len(p.layers) != lruLayers {
		return nil
	}
	standbyPrewarm = nil
	return p
}

func PrewarmInkling2StandbyHostExperts(ggufPath string, be compute.Backend) error {
	if ggufPath == "" || be == nil || be.Name() != "cuda" || !inkling2ExpertLRUEnabled(os.LookupEnv) {
		return nil
	}
	if inkling2LRUDemandHostEnabled(os.LookupEnv) && inkling2ExpertLRUAdmitThreshold(os.LookupEnv) == 1 {
		return nil
	}
	uploader, okMap := be.(compute.MappedHostWeightUploader)
	ptrDev, okPtr := be.(compute.Inkling2ExpertPtrDevice)
	if !okMap || !okPtr {
		return nil
	}
	m, err := openInkling2Loop(ggufPath, nil)
	if err != nil {
		return err
	}
	defer func() { _ = m.Close() }()

	w := m.Weights
	numLayers := len(w.Layers)
	if numLayers == 0 {
		return nil
	}
	var pairBytes int64
	for _, exps := range []model.Inkling2LoopExperts{w.Layers[0].GateUp, w.Layers[0].Down} {
		q, ok := exps.(*inkling2QuantExperts)
		if !ok || q.experts <= 0 {
			continue
		}
		_, _, nbytes, err := inkling2MappedExpertSource(be, q)
		if err != nil {
			return err
		}
		pairBytes += int64(nbytes / q.experts)
	}
	_, freeVRAM, vramKnown := compute.DeviceMemoryInfo(be)
	if !vramKnown || freeVRAM == compute.FreeUnknown || freeVRAM <= 0 {
		freeVRAM = 0
	}
	reserve := inkling2LRUReserveBytesAuto(os.LookupEnv, freeVRAM, freeVRAM)
	availVRAM := freeVRAM - reserve
	if availVRAM < 0 {
		availVRAM = 0
	}
	fullLayers := numLayers
	if v, ok := os.LookupEnv(inkling2ExpertLRUFullEnv); ok && v != "" {
		fullLayers = inkling2LRUFullLayers(os.LookupEnv, numLayers)
	} else {
		fullLayers = inkling2LRUFullLayersAuto(os.LookupEnv, numLayers, m.HP.Experts, m.HP.ExpertsUsed, pairBytes, availVRAM, inkling2HostUsableRAM())
	}
	if fullLayers >= numLayers {
		return nil
	}

	lruLayers := numLayers - fullLayers
	numExperts := m.HP.Experts
	slotsPerLayer := numExperts / 4
	if m.HP.ExpertsUsed*2 > slotsPerLayer {
		slotsPerLayer = m.HP.ExpertsUsed * 2
	}
	if availVRAM > 0 && pairBytes > 0 {
		slotsPerLayer = int((availVRAM / int64(lruLayers)) / pairBytes)
	}
	if slotsPerLayer < 1 {
		slotsPerLayer = 1
	}
	if numExperts > 0 && slotsPerLayer > numExperts {
		slotsPerLayer = numExperts
	}
	admitThreshold := inkling2ExpertLRUAdmitThreshold(os.LookupEnv)

	pre := &inkling2PrewarmedStandbyHostExperts{
		ggufPath:   ggufPath,
		fullLayers: fullLayers,
		layers:     make(map[int]inkling2PrewarmedHostLayer, lruLayers),
	}
	cleanupPre := func() {
		for _, fn := range pre.cleanup {
			fn()
		}
		for _, t := range pre.tensors {
			be.Free(t)
		}
	}

	for layerIdx := fullLayers; layerIdx < numLayers; layerIdx++ {
		lw := &w.Layers[layerIdx]
		lru := newInk2ExpertLRULazy(numExperts, slotsPerLayer, admitThreshold)
		pool := &ink2LayerLRUPool{lru: lru, ptrDev: ptrDev}
		hl := inkling2PrewarmedHostLayer{pool: pool}

		bindOne := func(exps model.Inkling2LoopExperts, isGateUp bool) (*inkling2DeviceExperts, error) {
			q, ok := exps.(*inkling2QuantExperts)
			if !ok {
				return nil, nil
			}
			source, padK, nbytes, err := inkling2MappedExpertSource(be, q)
			if err != nil {
				return nil, err
			}
			expertBytes := nbytes / q.experts
			mappedRoot, ok, err := uploader.UploadMappedHostWeight(source, source.Dtype, int64(nbytes))
			if err != nil {
				return nil, err
			}
			if !ok {
				return nil, fmt.Errorf("inkling2 standby prewarm: mapped-host allocation declined layer %d (%d bytes)", layerIdx, nbytes)
			}
			pre.tensors = append(pre.tensors, mappedRoot)
			pre.mappedBytes += int64(nbytes)

			slotShape := []int{slotsPerLayer * q.rows, padK}
			zeroRaw := make([]byte, slotsPerLayer*expertBytes)
			var slotHost compute.Tensor
			if q.typ == TensorQ3_K {
				slotHost = compute.NewQ3K(be, slotShape, zeroRaw)
			} else {
				slotHost = compute.NewRawIQ(be, source.Dtype, slotShape, zeroRaw)
			}
			vramPool := be.Upload(slotHost, source.Dtype)
			pre.tensors = append(pre.tensors, vramPool)
			pre.vramSlotsBytes += int64(slotsPerLayer * expertBytes)

			devPtrs, err := ptrDev.Ink2PtrTableAlloc(q.experts)
			if err != nil {
				return nil, err
			}
			pre.cleanup = append(pre.cleanup, func() { ptrDev.Ink2PtrTableFree(devPtrs) })

			mappedBase := ptrDev.Ink2TensorBasePtr(mappedRoot)
			vramBase := ptrDev.Ink2TensorBasePtr(vramPool)
			st := &ink2ExpertBufStack{
				devPtrs:     devPtrs,
				hostPtrs:    make([]unsafe.Pointer, q.experts),
				mappedBase:  mappedBase,
				vramBase:    vramBase,
				expertBytes: expertBytes,
			}
			for e := 0; e < q.experts; e++ {
				st.hostPtrs[e] = st.mappedPtr(e)
			}
			if err := ptrDev.Ink2PtrTableWrite(devPtrs, st.hostPtrs); err != nil {
				return nil, err
			}
			if isGateUp {
				pool.gateUp = st
			} else {
				pool.down = st
			}
			return &inkling2DeviceExperts{
				be:      be,
				stack:   mappedRoot,
				devPtrs: devPtrs,
				pool:    pool,
				rows:    q.rows,
				cols:    q.cols,
				padK:    padK,
			}, nil
		}

		var berr error
		if hl.gateUp, berr = bindOne(lw.GateUp, true); berr != nil {
			cleanupPre()
			return berr
		}
		if hl.down, berr = bindOne(lw.Down, false); berr != nil {
			cleanupPre()
			return berr
		}
		pre.layers[layerIdx] = hl
	}

	standbyPrewarmMu.Lock()
	old := standbyPrewarm
	standbyPrewarm = pre
	standbyPrewarmMu.Unlock()
	if old != nil {
		for _, fn := range old.cleanup {
			fn()
		}
		for _, t := range old.tensors {
			be.Free(t)
		}
	}
	return nil
}

func SetInkling2SlabTimingNote(start time.Time) time.Duration {
	return time.Since(start)
}
