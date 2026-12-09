package ggufload

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/gob"
	"fmt"
	"io"
	"os"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

const TensorSlabLayoutVersion uint32 = 2

type SlabDeviceEntry struct {
	IsExpert    bool
	Role        string
	TensorName  string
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

type SlabHostVec struct {
	Role   string
	Layer  int
	SubIdx int
	Offset int
	Len    int
}

type SlabHostMat struct {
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

type SlabHostExperts struct {
	Role       string
	Layer      int
	Typ        TensorType
	Rows       int
	Cols       int
	Experts    int
	ShardPath  string
	FileOffset int64
	ByteLen    int64
	Raw        []byte
}

type TensorSlabHParams struct {
	Arch        string
	ModelFamily string
	Layers      int
	HiddenDim   int
	Heads       int
	KVHeads     int
	HeadDim     int
	VocabSize   int
	Experts     int
	ExpertsUsed int
	CoreStart   int
	CoreEnd     int
	Passes      int
	Inkling2    *model.Inkling2LoopHParams
}

type GGUFTensorSlabManifest struct {
	Version            uint32
	ModelFamily        string
	Arch               string
	GGUFPath           string
	GGUFSize           int64
	GGUFMtimeUnixNano  int64
	GGUFIdentitySHA256 [32]byte
	HParams            TensorSlabHParams
	Placement          Inkling2DevicePlacement
	SlabBytes          int64
	Float32ArenaBytes  []byte
	HostVecs           []SlabHostVec
	HostMats           []SlabHostMat
	HostExperts        []SlabHostExperts
	LRUEnabled         bool
	LRUAdmitThreshold  int
	LRUReserveBytes    int64
	FullLayers         int
	DeviceEntries      []SlabDeviceEntry
	TokenizerBytes     []byte
}

func (m *GGUFTensorSlabManifest) Encode(w io.Writer) error {
	return gob.NewEncoder(w).Encode(m)
}

func DecodeTensorSlabManifest(r io.Reader) (*GGUFTensorSlabManifest, error) {
	var m GGUFTensorSlabManifest
	if err := gob.NewDecoder(r).Decode(&m); err != nil {
		return nil, err
	}
	return &m, nil
}

func GGUFIdentity(path string) (size int64, mtime int64, sum [32]byte, err error) {
	paths := []string{path}
	if count, ok := shardPathCount(path); ok && count > 1 {
		first, ferr := firstShardPath(path)
		if ferr != nil {
			return 0, 0, sum, ferr
		}
		all, serr := shardPaths(first, count)
		if serr != nil {
			return 0, 0, sum, serr
		}
		paths = all
	}
	h := sha256.New()
	var buf [65536]byte
	var szBuf [8]byte
	for _, p := range paths {
		f, err := os.Open(p)
		if err != nil {
			return 0, 0, sum, err
		}
		st, err := f.Stat()
		if err != nil {
			_ = f.Close()
			return 0, 0, sum, err
		}
		fsz := st.Size()
		fmtTime := st.ModTime().UnixNano()
		size += fsz
		if fmtTime > mtime {
			mtime = fmtTime
		}
		binary.LittleEndian.PutUint64(szBuf[:], uint64(fsz))
		_, _ = h.Write(szBuf[:])
		n, _ := io.ReadFull(f, buf[:])
		_, _ = h.Write(buf[:n])
		if fsz > int64(len(buf)) {
			if _, err := f.Seek(-int64(len(buf)), io.SeekEnd); err == nil {
				n2, _ := io.ReadFull(f, buf[:])
				_, _ = h.Write(buf[:n2])
			}
		}
		_ = f.Close()
	}
	copy(sum[:], h.Sum(nil))
	return size, mtime, sum, nil
}

func ValidateTensorSlabManifest(m *GGUFTensorSlabManifest, ggufPath string) error {
	if m == nil {
		return fmt.Errorf("vmm slab: nil manifest")
	}
	if m.Version != TensorSlabLayoutVersion {
		return fmt.Errorf("vmm slab: layout version %d != %d", m.Version, TensorSlabLayoutVersion)
	}
	if m.SlabBytes <= 0 {
		return fmt.Errorf("vmm slab: invalid slab size %d", m.SlabBytes)
	}
	for i, e := range m.DeviceEntries {
		if e.Offset < 0 || e.Bytes < 0 || e.Offset > m.SlabBytes || e.Bytes > m.SlabBytes-e.Offset {
			return fmt.Errorf("vmm slab: entry %d (%s) out of slab bounds [%d+%d > %d]", i, e.Role, e.Offset, e.Bytes, m.SlabBytes)
		}
		if e.ScaleBytes < 0 || e.ScaleOffset < 0 || e.ScaleOffset > m.SlabBytes || e.ScaleBytes > m.SlabBytes-e.ScaleOffset {
			return fmt.Errorf("vmm slab: entry %d (%s) scale out of slab bounds [%d+%d > %d]", i, e.Role, e.ScaleOffset, e.ScaleBytes, m.SlabBytes)
		}
	}
	if ggufPath != "" {
		sz, mt, sum, err := GGUFIdentity(ggufPath)
		if err != nil {
			return fmt.Errorf("vmm slab: stat %s: %w", ggufPath, err)
		}
		if sz != m.GGUFSize || mt != m.GGUFMtimeUnixNano || sum != m.GGUFIdentitySHA256 {
			return fmt.Errorf("vmm slab: GGUF identity mismatch for %s", ggufPath)
		}
	}
	return nil
}

type PreparedSlabPayload struct {
	Entry      SlabDeviceEntry
	MainBytes  []byte
	ScaleBytes []byte
}

func PrepareSlabTensorPayload(typ TensorType, raw []byte, rows, cols int) (PreparedSlabPayload, error) {
	var out PreparedSlabPayload
	out.Entry.Typ = typ
	out.Entry.Rows = rows
	out.Entry.Cols = cols
	out.Entry.PadK = cols
	out.Entry.Layout = compute.RowMajor
	switch typ {
	case TensorNVFP4:
		payload, packedBytes, err := repackInkling2NVFP4Payload(raw, rows, cols)
		if err != nil {
			return out, err
		}
		out.Entry.Dtype = compute.NVFP4
		out.Entry.QuantBlock = compute.NVFP4BlockSize
		out.MainBytes = payload[:packedBytes]
		out.ScaleBytes = payload[packedBytes:]
		return out, nil
	case TensorQ8_0:
		const blk, blkBytes = 32, 34
		nblk := rows * cols / blk
		if cols%blk != 0 || len(raw) != nblk*blkBytes {
			return out, fmt.Errorf("vmm slab: Q8_0 [%d %d] payload of %d bytes", rows, cols, len(raw))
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
		out.Entry.Dtype = compute.Q8_0
		out.Entry.QuantBlock = blk
		out.MainBytes = codes
		out.ScaleBytes = scales
		return out, nil
	case TensorQ2_K:
		out.Entry.Dtype = compute.Q2_K
		out.MainBytes = raw
		return out, nil
	case TensorQ3_K:
		out.Entry.Dtype = compute.Q3_K
		out.MainBytes = raw
		return out, nil
	case TensorQ4_K:
		out.Entry.Dtype = compute.Q4_K
		out.MainBytes = raw
		return out, nil
	case TensorQ5_K:
		out.Entry.Dtype = compute.Q5_K
		out.MainBytes = raw
		return out, nil
	case TensorQ6_K:
		out.Entry.Dtype = compute.Q6_K
		out.MainBytes = raw
		return out, nil
	case TensorIQ2_XXS, TensorIQ2_XS, TensorIQ2_S, TensorIQ1_M, TensorIQ3_XXS, TensorIQ3_S, TensorIQ4_XS:
		out.Entry.Dtype = inkling2RawIQDtype[typ]
		out.MainBytes = raw
		return out, nil
	case TensorQ2_0, TensorQ2_0G64:
		codes, scales, blk, err := inkling2Q2_0Split(typ, raw, rows, cols)
		if err != nil {
			return out, err
		}
		out.Entry.Dtype = compute.Q2_0
		out.Entry.QuantBlock = blk
		out.MainBytes = codes
		if len(scales) > 0 {
			out.ScaleBytes = unsafe.Slice((*byte)(unsafe.Pointer(&scales[0])), len(scales)*4)
		}
		return out, nil
	case TensorIQ4_NL:
		padded, padK := inkling2PadIQ4NL(raw, rows, cols)
		out.Entry.Dtype = compute.IQ4_NL
		out.Entry.PadK = padK
		out.MainBytes = padded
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
		out.Entry.Dtype = compute.F32
		out.MainBytes = unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4)
		return out, nil
	default:
		return out, &UnsupportedInkling2LoopTensorTypeError{Type: typ}
	}
}

type LoadedSlabModel struct {
	Manifest     *GGUFTensorSlabManifest
	ModelFamily  string
	Arch         string
	Inkling2     *Inkling2LoopModel
	Tensors      map[string]compute.Tensor
	LayerTensors []map[string]compute.Tensor
	HostVecs     map[string][]float32
	HostMats     map[string]*inkling2QuantMatrix
	HostExperts  []SlabHostExperts
	closer       io.Closer
}

func (m *LoadedSlabModel) Close() error {
	if m == nil {
		return nil
	}
	if m.Inkling2 != nil {
		return m.Inkling2.Close()
	}
	if m.closer != nil {
		return m.closer.Close()
	}
	return nil
}

func slabEntryKey(e SlabDeviceEntry) string {
	if e.TensorName != "" {
		return e.TensorName
	}
	if e.Layer >= 0 {
		return fmt.Sprintf("L%d.%s", e.Layer, e.Role)
	}
	return e.Role
}

func slabHostVecKey(v SlabHostVec) string {
	if v.Layer >= 0 {
		return fmt.Sprintf("L%d.%s.%d", v.Layer, v.Role, v.SubIdx)
	}
	return v.Role
}

func slabQuantSpecForEntry(e SlabDeviceEntry) *compute.QuantSpec {
	switch e.Dtype {
	case compute.NVFP4:
		return &compute.QuantSpec{Block: compute.NVFP4BlockSize, Axis: 2, Bits: 4, Symmetric: true, Scale: []float32{1}}
	case compute.Q8_0:
		return &compute.QuantSpec{Block: e.QuantBlock, Axis: 2, Bits: 8, Symmetric: true}
	case compute.Q2_0:
		return &compute.QuantSpec{Block: e.QuantBlock, Axis: 2, Bits: 2, Symmetric: true}
	default:
		return nil
	}
}

func AttachModelFromVMMSlab(be compute.Backend, importFD int, ggufPath string, manifest *GGUFTensorSlabManifest) (*LoadedSlabModel, error) {
	if err := ValidateTensorSlabManifest(manifest, ggufPath); err != nil {
		return nil, err
	}
	if manifest.Arch == "inkling2_loop" || manifest.ModelFamily == "inkling2" {
		if manifest.HParams.Inkling2 != nil || len(manifest.HostVecs) > 0 || len(manifest.DeviceEntries) == 0 {
			ink2, err := AttachInkling2LoopDeviceFromVMMSlab(be, importFD, ggufPath, manifest.ToInkling2())
			if err != nil {
				return nil, err
			}
			return &LoadedSlabModel{
				Manifest:    manifest,
				ModelFamily: manifest.ModelFamily,
				Arch:        manifest.Arch,
				Inkling2:    ink2,
			}, nil
		}
	}
	vmm, ok := be.(compute.VMMSlabBackend)
	if !ok || !vmm.VMMAvailable() {
		return nil, fmt.Errorf("vmm slab: backend does not support CUDA VMM")
	}
	base, err := vmm.ImportVMMSlab(importFD, manifest.SlabBytes)
	if err != nil {
		return nil, err
	}
	var mmapClosers inkling2Closers
	closer := &inkling2VMMSlabCloser{
		vmm:       vmm,
		be:        be,
		base:      base,
		slabBytes: manifest.SlabBytes,
		placement: manifest.Placement,
		next:      &mmapClosers,
	}
	tensors := make(map[string]compute.Tensor, len(manifest.DeviceEntries))
	var layerTensors []map[string]compute.Tensor
	if manifest.HParams.Layers > 0 {
		layerTensors = make([]map[string]compute.Tensor, manifest.HParams.Layers)
	}
	for _, e := range manifest.DeviceEntries {
		ptr := unsafe.Add(base, e.Offset)
		var scales unsafe.Pointer
		if e.ScaleBytes > 0 {
			scales = unsafe.Add(base, e.ScaleOffset)
		}
		rows := e.Rows
		if e.IsExpert && e.Experts > 0 {
			rows = e.Experts * e.Rows
		}
		t := vmm.NewSlabTensor(ptr, int(e.Bytes), scales, int(e.ScaleBytes), []int{rows, e.PadK}, e.Dtype, e.Layout, slabQuantSpecForEntry(e))
		tensors[slabEntryKey(e)] = t
		if e.Layer >= 0 && e.Layer < len(layerTensors) {
			if layerTensors[e.Layer] == nil {
				layerTensors[e.Layer] = make(map[string]compute.Tensor)
			}
			layerTensors[e.Layer][e.Role] = t
		}
	}
	var arena []float32
	if len(manifest.Float32ArenaBytes) >= 4 {
		arena = unsafe.Slice((*float32)(unsafe.Pointer(&manifest.Float32ArenaBytes[0])), len(manifest.Float32ArenaBytes)/4)
	}
	hostVecs := make(map[string][]float32, len(manifest.HostVecs))
	for _, hv := range manifest.HostVecs {
		if hv.Offset < 0 || hv.Len < 0 || hv.Offset > len(arena) || hv.Len > len(arena)-hv.Offset {
			_ = closer.Close()
			return nil, fmt.Errorf("vmm slab: host vec %s out of arena bounds", hv.Role)
		}
		v := make([]float32, hv.Len)
		copy(v, arena[hv.Offset:hv.Offset+hv.Len])
		hostVecs[slabHostVecKey(hv)] = v
	}
	mapped := make(map[string][]byte)
	hostMats := make(map[string]*inkling2QuantMatrix, len(manifest.HostMats))
	for _, hm := range manifest.HostMats {
		raw := hm.Raw
		if len(raw) == 0 && hm.ShardPath != "" && hm.ByteLen > 0 {
			data, ok := mapped[hm.ShardPath]
			if !ok {
				var mc io.Closer
				var merr error
				data, mc, merr = inkling2MapFile(hm.ShardPath)
				if merr != nil {
					_ = closer.Close()
					return nil, fmt.Errorf("vmm slab: map %s: %w", hm.ShardPath, merr)
				}
				mapped[hm.ShardPath] = data
				mmapClosers = append(mmapClosers, mc)
			}
			if hm.FileOffset < 0 || hm.ByteLen < 0 || hm.FileOffset > int64(len(data)) || hm.ByteLen > int64(len(data))-hm.FileOffset {
				_ = closer.Close()
				return nil, fmt.Errorf("vmm slab: host mat %s out of range", hm.Name)
			}
			raw = data[hm.FileOffset : hm.FileOffset+hm.ByteLen]
		}
		key := hm.Name
		if key == "" {
			key = hm.Role
		}
		hostMats[key] = &inkling2QuantMatrix{
			name: hm.Name, typ: hm.Typ, raw: raw,
			rows: hm.Rows, cols: hm.Cols, rowBytes: hm.RowBytes,
		}
	}
	return &LoadedSlabModel{
		Manifest:     manifest,
		ModelFamily:  manifest.ModelFamily,
		Arch:         manifest.Arch,
		Tensors:      tensors,
		LayerTensors: layerTensors,
		HostVecs:     hostVecs,
		HostMats:     hostMats,
		HostExperts:  append([]SlabHostExperts(nil), manifest.HostExperts...),
		closer:       closer,
	}, nil
}

func (m *Inkling2SlabManifest) ToGeneric() *GGUFTensorSlabManifest {
	if m == nil {
		return nil
	}
	hp := m.HP
	return &GGUFTensorSlabManifest{
		Version:            m.Version,
		ModelFamily:        "inkling2",
		Arch:               m.Arch,
		GGUFPath:           m.GGUFPath,
		GGUFSize:           m.GGUFSize,
		GGUFMtimeUnixNano:  m.GGUFMtimeUnixNano,
		GGUFIdentitySHA256: m.GGUFIdentitySHA256,
		HParams: TensorSlabHParams{
			Arch:        m.Arch,
			ModelFamily: "inkling2",
			Layers:      hp.Layers,
			HiddenDim:   hp.Hidden,
			Heads:       hp.Heads,
			KVHeads:     hp.KVHeads,
			HeadDim:     hp.HeadDim,
			VocabSize:   hp.VocabUnpadded,
			Experts:     hp.Experts,
			ExpertsUsed: hp.ExpertsUsed,
			CoreStart:   hp.CoreStart,
			CoreEnd:     hp.CoreEnd,
			Passes:      hp.Passes,
			Inkling2:    &hp,
		},
		Placement:         m.Placement,
		SlabBytes:         m.SlabBytes,
		Float32ArenaBytes: m.Float32ArenaBytes,
		HostVecs:          m.HostVecs,
		HostMats:          m.HostMats,
		HostExperts:       m.HostExperts,
		LRUEnabled:        m.LRUEnabled,
		LRUAdmitThreshold: m.LRUAdmitThreshold,
		LRUReserveBytes:   m.LRUReserveBytes,
		FullLayers:        m.FullLayers,
		DeviceEntries:     m.DeviceEntries,
		TokenizerBytes:    m.TokenizerBytes,
	}
}

func (m *GGUFTensorSlabManifest) ToInkling2() *Inkling2SlabManifest {
	if m == nil {
		return nil
	}
	var hp model.Inkling2LoopHParams
	if m.HParams.Inkling2 != nil {
		hp = *m.HParams.Inkling2
	} else {
		hp = model.Inkling2LoopHParams{
			Layers:        m.HParams.Layers,
			Hidden:        m.HParams.HiddenDim,
			Heads:         m.HParams.Heads,
			KVHeads:       m.HParams.KVHeads,
			HeadDim:       m.HParams.HeadDim,
			VocabUnpadded: m.HParams.VocabSize,
			Experts:       m.HParams.Experts,
			ExpertsUsed:   m.HParams.ExpertsUsed,
			CoreStart:     m.HParams.CoreStart,
			CoreEnd:       m.HParams.CoreEnd,
			Passes:        m.HParams.Passes,
		}
	}
	return &Inkling2SlabManifest{
		Version:            m.Version,
		GGUFPath:           m.GGUFPath,
		GGUFSize:           m.GGUFSize,
		GGUFMtimeUnixNano:  m.GGUFMtimeUnixNano,
		GGUFIdentitySHA256: m.GGUFIdentitySHA256,
		Arch:               m.Arch,
		HP:                 hp,
		Placement:          m.Placement,
		SlabBytes:          m.SlabBytes,
		Float32ArenaBytes:  m.Float32ArenaBytes,
		HostVecs:           m.HostVecs,
		HostMats:           m.HostMats,
		HostExperts:        m.HostExperts,
		LRUEnabled:         m.LRUEnabled,
		LRUAdmitThreshold:  m.LRUAdmitThreshold,
		LRUReserveBytes:    m.LRUReserveBytes,
		FullLayers:         m.FullLayers,
		DeviceEntries:      m.DeviceEntries,
		TokenizerBytes:     m.TokenizerBytes,
	}
}
