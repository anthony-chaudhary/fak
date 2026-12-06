package cubinelf

import (
	"encoding/binary"
	"errors"
	"fmt"
	"iter"
)

type NVInfoFormat uint8

const (
	EIFMT_ERROR NVInfoFormat = 0x00
	EIFMT_NVAL  NVInfoFormat = 0x01
	EIFMT_BVAL  NVInfoFormat = 0x02
	EIFMT_HVAL  NVInfoFormat = 0x03
	EIFMT_SVAL  NVInfoFormat = 0x04
)

type NVInfoAttr uint8

const (
	EIATTR_ERROR                         NVInfoAttr = 0x00
	EIATTR_PAD                           NVInfoAttr = 0x01
	EIATTR_IMAGE_SLOT                    NVInfoAttr = 0x02
	EIATTR_JUMPTABLE_RELOCS              NVInfoAttr = 0x03
	EIATTR_CTAIDZ_USED                   NVInfoAttr = 0x04
	EIATTR_MAX_THREADS                   NVInfoAttr = 0x05
	EIATTR_IMAGE_OFFSET                  NVInfoAttr = 0x06
	EIATTR_IMAGE_SIZE                    NVInfoAttr = 0x07
	EIATTR_TEXTURE_NORMALIZED            NVInfoAttr = 0x08
	EIATTR_SAMPLER_INIT                  NVInfoAttr = 0x09
	EIATTR_PARAM_CBANK                   NVInfoAttr = 0x0a
	EIATTR_SMEM_PARAM_OFFSETS            NVInfoAttr = 0x0b
	EIATTR_CBANK_PARAM_OFFSETS           NVInfoAttr = 0x0c
	EIATTR_SYNC_STACK                    NVInfoAttr = 0x0d
	EIATTR_TEXID_SAMPID_MAP              NVInfoAttr = 0x0e
	EIATTR_EXTERNS                       NVInfoAttr = 0x0f
	EIATTR_REQNTID                       NVInfoAttr = 0x10
	EIATTR_FRAME_SIZE                    NVInfoAttr = 0x11
	EIATTR_MIN_STACK_SIZE                NVInfoAttr = 0x12
	EIATTR_SAMPLER_FORCE_UNNORMALIZED    NVInfoAttr = 0x13
	EIATTR_BINDLESS_IMAGE_OFFSETS        NVInfoAttr = 0x14
	EIATTR_BINDLESS_TEXTURE_BANK         NVInfoAttr = 0x15
	EIATTR_BINDLESS_SURFACE_BANK         NVInfoAttr = 0x16
	EIATTR_KPARAM_INFO                   NVInfoAttr = 0x17
	EIATTR_SMEM_PARAM_SIZE               NVInfoAttr = 0x18
	EIATTR_CBANK_PARAM_SIZE              NVInfoAttr = 0x19
	EIATTR_QUERY_NUMATTRIB               NVInfoAttr = 0x1a
	EIATTR_MAXREG_COUNT                  NVInfoAttr = 0x1b
	EIATTR_EXIT_INSTR_OFFSETS            NVInfoAttr = 0x1c
	EIATTR_S2RCTAID_INSTR_OFFSETS        NVInfoAttr = 0x1d
	EIATTR_CRS_STACK_SIZE                NVInfoAttr = 0x1e
	EIATTR_NEED_CNP_WRAPPER              NVInfoAttr = 0x1f
	EIATTR_NEED_CNP_PATCH                NVInfoAttr = 0x20
	EIATTR_EXPLICIT_CACHING              NVInfoAttr = 0x21
	EIATTR_ISTYPEP_USED                  NVInfoAttr = 0x22
	EIATTR_MAX_STACK_SIZE                NVInfoAttr = 0x23
	EIATTR_SUQ_USED                      NVInfoAttr = 0x24
	EIATTR_LD_CACHEMOD_INSTR_OFFSETS     NVInfoAttr = 0x25
	EIATTR_LOAD_CACHE_REQUEST            NVInfoAttr = 0x26
	EIATTR_ATOM_SYS_INSTR_OFFSETS        NVInfoAttr = 0x27
	EIATTR_COOP_GROUP_INSTR_OFFSETS      NVInfoAttr = 0x28
	EIATTR_COOP_GROUP_MASK_REGIDS        NVInfoAttr = 0x29
	EIATTR_SW1850030_WAR                 NVInfoAttr = 0x2a
	EIATTR_WMMA_USED                     NVInfoAttr = 0x2b
	EIATTR_HAS_PRE_V10_OBJECT            NVInfoAttr = 0x2c
	EIATTR_ATOMF16_EMUL_INSTR_OFFSETS    NVInfoAttr = 0x2d
	EIATTR_ATOM16_EMUL_INSTR_REG_MAP     NVInfoAttr = 0x2e
	EIATTR_REGCOUNT                      NVInfoAttr = 0x2f
	EIATTR_SW2393858_WAR                 NVInfoAttr = 0x30
	EIATTR_INT_WARP_WIDE_INSTR_OFFSETS   NVInfoAttr = 0x31
	EIATTR_SHARED_SCRATCH                NVInfoAttr = 0x32
	EIATTR_STATISTICS                    NVInfoAttr = 0x33
	EIATTR_INDIRECT_BRANCH_TARGETS       NVInfoAttr = 0x34
	EIATTR_SW2861232_WAR                 NVInfoAttr = 0x35
	EIATTR_SW_WAR                        NVInfoAttr = 0x36
	EIATTR_CUDA_API_VERSION              NVInfoAttr = 0x37
	EIATTR_NUM_MBARRIERS                 NVInfoAttr = 0x38
	EIATTR_MBARRIER_INSTR_OFFSETS        NVInfoAttr = 0x39
	EIATTR_COROUTINE_RESUME_ID_OFFSETS   NVInfoAttr = 0x3a
	EIATTR_SAM_REGION_STACK_SIZE         NVInfoAttr = 0x3b
	EIATTR_PER_REG_TARGET_PERF_STATS     NVInfoAttr = 0x3c
	EIATTR_CTA_PER_CLUSTER               NVInfoAttr = 0x3d
	EIATTR_EXPLICIT_CLUSTER              NVInfoAttr = 0x3e
	EIATTR_MAX_CLUSTER_RANK              NVInfoAttr = 0x3f
	EIATTR_INSTR_REG_MAP                 NVInfoAttr = 0x40
	EIATTR_RESERVED_SMEM_USED            NVInfoAttr = 0x41
	EIATTR_RESERVED_SMEM_0_SIZE          NVInfoAttr = 0x42
	EIATTR_UC_REGISTER_MAP               NVInfoAttr = 0x43
	EIATTR_MERCURY_ISA_VERSION           NVInfoAttr = 0x44
	EIATTR_WAT_INSTR_OFFSETS             NVInfoAttr = 0x45
	EIATTR_SPARSE_MMA_MASK               NVInfoAttr = 0x46
	EIATTR_TCGEN05_1CTA_USED             NVInfoAttr = 0x47
	EIATTR_TCGEN05_2CTA_USED             NVInfoAttr = 0x48
	EIATTR_TCGEN05_BARRIER_INSTR_OFFSETS NVInfoAttr = 0x49
	EIATTR_AT_ENTRY_FRAGMENTS            NVInfoAttr = 0x4a
	EIATTR_AT_EXIT_FRAGMENTS             NVInfoAttr = 0x4b
	EIATTR_NUM_BARRIERS                  NVInfoAttr = 0x4c
	EIATTR_MERCURY_FINALIZER_OPTIONS     NVInfoAttr = 0x4d
	EIATTR_SANITIZE                      NVInfoAttr = 0x4e
	EIATTR_STACK_CANARY_TRAP_OFFSETS     NVInfoAttr = 0x4f
	EIATTR_STG_DESC_INSTR_OFFSETS        NVInfoAttr = 0x50
	EIATTR_SW_WAR_MEMBAR_SYS_OFFSETS     NVInfoAttr = 0x51
)

const (
	ParamBasePreBlackwell uint16 = 0x160
	ParamBaseBlackwell    uint16 = 0x380
	BlackwellMinSM        uint32 = 100
)

var (
	ErrNVInfoTruncated     = errors.New("cubinelf/nvinfo: truncated TLV entry")
	ErrNVInfoUnknownFormat = errors.New("cubinelf/nvinfo: unknown format byte")
	ErrNVInfoInvalidEntry  = errors.New("cubinelf/nvinfo: invalid attribute payload")
	ErrNVInfoPayloadTooBig = errors.New("cubinelf/nvinfo: SVAL payload exceeds uint16 max")
)

var nvInfoAttrNames = map[NVInfoAttr]string{
	EIATTR_ERROR:                         "EIATTR_ERROR",
	EIATTR_PAD:                           "EIATTR_PAD",
	EIATTR_IMAGE_SLOT:                    "EIATTR_IMAGE_SLOT",
	EIATTR_JUMPTABLE_RELOCS:              "EIATTR_JUMPTABLE_RELOCS",
	EIATTR_CTAIDZ_USED:                   "EIATTR_CTAIDZ_USED",
	EIATTR_MAX_THREADS:                   "EIATTR_MAX_THREADS",
	EIATTR_IMAGE_OFFSET:                  "EIATTR_IMAGE_OFFSET",
	EIATTR_IMAGE_SIZE:                    "EIATTR_IMAGE_SIZE",
	EIATTR_TEXTURE_NORMALIZED:            "EIATTR_TEXTURE_NORMALIZED",
	EIATTR_SAMPLER_INIT:                  "EIATTR_SAMPLER_INIT",
	EIATTR_PARAM_CBANK:                   "EIATTR_PARAM_CBANK",
	EIATTR_SMEM_PARAM_OFFSETS:            "EIATTR_SMEM_PARAM_OFFSETS",
	EIATTR_CBANK_PARAM_OFFSETS:           "EIATTR_CBANK_PARAM_OFFSETS",
	EIATTR_SYNC_STACK:                    "EIATTR_SYNC_STACK",
	EIATTR_TEXID_SAMPID_MAP:              "EIATTR_TEXID_SAMPID_MAP",
	EIATTR_EXTERNS:                       "EIATTR_EXTERNS",
	EIATTR_REQNTID:                       "EIATTR_REQNTID",
	EIATTR_FRAME_SIZE:                    "EIATTR_FRAME_SIZE",
	EIATTR_MIN_STACK_SIZE:                "EIATTR_MIN_STACK_SIZE",
	EIATTR_SAMPLER_FORCE_UNNORMALIZED:    "EIATTR_SAMPLER_FORCE_UNNORMALIZED",
	EIATTR_BINDLESS_IMAGE_OFFSETS:        "EIATTR_BINDLESS_IMAGE_OFFSETS",
	EIATTR_BINDLESS_TEXTURE_BANK:         "EIATTR_BINDLESS_TEXTURE_BANK",
	EIATTR_BINDLESS_SURFACE_BANK:         "EIATTR_BINDLESS_SURFACE_BANK",
	EIATTR_KPARAM_INFO:                   "EIATTR_KPARAM_INFO",
	EIATTR_SMEM_PARAM_SIZE:               "EIATTR_SMEM_PARAM_SIZE",
	EIATTR_CBANK_PARAM_SIZE:              "EIATTR_CBANK_PARAM_SIZE",
	EIATTR_QUERY_NUMATTRIB:               "EIATTR_QUERY_NUMATTRIB",
	EIATTR_MAXREG_COUNT:                  "EIATTR_MAXREG_COUNT",
	EIATTR_EXIT_INSTR_OFFSETS:            "EIATTR_EXIT_INSTR_OFFSETS",
	EIATTR_S2RCTAID_INSTR_OFFSETS:        "EIATTR_S2RCTAID_INSTR_OFFSETS",
	EIATTR_CRS_STACK_SIZE:                "EIATTR_CRS_STACK_SIZE",
	EIATTR_NEED_CNP_WRAPPER:              "EIATTR_NEED_CNP_WRAPPER",
	EIATTR_NEED_CNP_PATCH:                "EIATTR_NEED_CNP_PATCH",
	EIATTR_EXPLICIT_CACHING:              "EIATTR_EXPLICIT_CACHING",
	EIATTR_ISTYPEP_USED:                  "EIATTR_ISTYPEP_USED",
	EIATTR_MAX_STACK_SIZE:                "EIATTR_MAX_STACK_SIZE",
	EIATTR_SUQ_USED:                      "EIATTR_SUQ_USED",
	EIATTR_LD_CACHEMOD_INSTR_OFFSETS:     "EIATTR_LD_CACHEMOD_INSTR_OFFSETS",
	EIATTR_LOAD_CACHE_REQUEST:            "EIATTR_LOAD_CACHE_REQUEST",
	EIATTR_ATOM_SYS_INSTR_OFFSETS:        "EIATTR_ATOM_SYS_INSTR_OFFSETS",
	EIATTR_COOP_GROUP_INSTR_OFFSETS:      "EIATTR_COOP_GROUP_INSTR_OFFSETS",
	EIATTR_COOP_GROUP_MASK_REGIDS:        "EIATTR_COOP_GROUP_MASK_REGIDS",
	EIATTR_SW1850030_WAR:                 "EIATTR_SW1850030_WAR",
	EIATTR_WMMA_USED:                     "EIATTR_WMMA_USED",
	EIATTR_HAS_PRE_V10_OBJECT:            "EIATTR_HAS_PRE_V10_OBJECT",
	EIATTR_ATOMF16_EMUL_INSTR_OFFSETS:    "EIATTR_ATOMF16_EMUL_INSTR_OFFSETS",
	EIATTR_ATOM16_EMUL_INSTR_REG_MAP:     "EIATTR_ATOM16_EMUL_INSTR_REG_MAP",
	EIATTR_REGCOUNT:                      "EIATTR_REGCOUNT",
	EIATTR_SW2393858_WAR:                 "EIATTR_SW2393858_WAR",
	EIATTR_INT_WARP_WIDE_INSTR_OFFSETS:   "EIATTR_INT_WARP_WIDE_INSTR_OFFSETS",
	EIATTR_SHARED_SCRATCH:                "EIATTR_SHARED_SCRATCH",
	EIATTR_STATISTICS:                    "EIATTR_STATISTICS",
	EIATTR_INDIRECT_BRANCH_TARGETS:       "EIATTR_INDIRECT_BRANCH_TARGETS",
	EIATTR_SW2861232_WAR:                 "EIATTR_SW2861232_WAR",
	EIATTR_SW_WAR:                        "EIATTR_SW_WAR",
	EIATTR_CUDA_API_VERSION:              "EIATTR_CUDA_API_VERSION",
	EIATTR_NUM_MBARRIERS:                 "EIATTR_NUM_MBARRIERS",
	EIATTR_MBARRIER_INSTR_OFFSETS:        "EIATTR_MBARRIER_INSTR_OFFSETS",
	EIATTR_COROUTINE_RESUME_ID_OFFSETS:   "EIATTR_COROUTINE_RESUME_ID_OFFSETS",
	EIATTR_SAM_REGION_STACK_SIZE:         "EIATTR_SAM_REGION_STACK_SIZE",
	EIATTR_PER_REG_TARGET_PERF_STATS:     "EIATTR_PER_REG_TARGET_PERF_STATS",
	EIATTR_CTA_PER_CLUSTER:               "EIATTR_CTA_PER_CLUSTER",
	EIATTR_EXPLICIT_CLUSTER:              "EIATTR_EXPLICIT_CLUSTER",
	EIATTR_MAX_CLUSTER_RANK:              "EIATTR_MAX_CLUSTER_RANK",
	EIATTR_INSTR_REG_MAP:                 "EIATTR_INSTR_REG_MAP",
	EIATTR_RESERVED_SMEM_USED:            "EIATTR_RESERVED_SMEM_USED",
	EIATTR_RESERVED_SMEM_0_SIZE:          "EIATTR_RESERVED_SMEM_0_SIZE",
	EIATTR_UC_REGISTER_MAP:               "EIATTR_UC_REGISTER_MAP",
	EIATTR_MERCURY_ISA_VERSION:           "EIATTR_MERCURY_ISA_VERSION",
	EIATTR_WAT_INSTR_OFFSETS:             "EIATTR_WAT_INSTR_OFFSETS",
	EIATTR_SPARSE_MMA_MASK:               "EIATTR_SPARSE_MMA_MASK",
	EIATTR_TCGEN05_1CTA_USED:             "EIATTR_TCGEN05_1CTA_USED",
	EIATTR_TCGEN05_2CTA_USED:             "EIATTR_TCGEN05_2CTA_USED",
	EIATTR_TCGEN05_BARRIER_INSTR_OFFSETS: "EIATTR_TCGEN05_BARRIER_INSTR_OFFSETS",
	EIATTR_AT_ENTRY_FRAGMENTS:            "EIATTR_AT_ENTRY_FRAGMENTS",
	EIATTR_AT_EXIT_FRAGMENTS:             "EIATTR_AT_EXIT_FRAGMENTS",
	EIATTR_NUM_BARRIERS:                  "EIATTR_NUM_BARRIERS",
	EIATTR_MERCURY_FINALIZER_OPTIONS:     "EIATTR_MERCURY_FINALIZER_OPTIONS",
	EIATTR_SANITIZE:                      "EIATTR_SANITIZE",
	EIATTR_STACK_CANARY_TRAP_OFFSETS:     "EIATTR_STACK_CANARY_TRAP_OFFSETS",
	EIATTR_STG_DESC_INSTR_OFFSETS:        "EIATTR_STG_DESC_INSTR_OFFSETS",
	EIATTR_SW_WAR_MEMBAR_SYS_OFFSETS:     "EIATTR_SW_WAR_MEMBAR_SYS_OFFSETS",
}

func (a NVInfoAttr) String() string {
	if name, ok := nvInfoAttrNames[a]; ok {
		return name
	}
	return fmt.Sprintf("EIATTR_UNKNOWN(0x%02x)", uint8(a))
}

func KnownNVInfoAttrCount() int {
	return len(nvInfoAttrNames)
}

func IsBlackwellSM(sm uint32) bool {
	return sm >= BlackwellMinSM
}

func ParamBaseForSM(sm uint32) uint16 {
	if IsBlackwellSM(sm) {
		return ParamBaseBlackwell
	}
	return ParamBasePreBlackwell
}

type NVInfoEntry struct {
	Format NVInfoFormat
	Attr   NVInfoAttr
	Byte   uint8
	Half   uint16
	Value  []byte
}

type KParamInfo struct {
	Index    uint32
	Ordinal  uint16
	Offset   uint16
	LogAlign uint8
	Space    uint8
	CBank    uint8
	IsCBank  bool
	Size     uint16
}

type ParamCBank struct {
	SymbolIndex uint32
	Offset      uint16
	Size        uint16
}

type RegCount struct {
	SymbolIndex uint32
	RegCount    uint32
}

func IterNVInfo(data []byte) iter.Seq2[NVInfoEntry, error] {
	return func(yield func(NVInfoEntry, error) bool) {
		pos := 0
		for pos < len(data) {
			if pos+4 > len(data) {
				yield(NVInfoEntry{}, fmt.Errorf("%w: offset=%d len=%d", ErrNVInfoTruncated, pos, len(data)))
				return
			}
			format := NVInfoFormat(data[pos])
			attr := NVInfoAttr(data[pos+1])
			switch format {
			case EIFMT_NVAL:
				pos += 4
				if !yield(NVInfoEntry{Format: format, Attr: attr}, nil) {
					return
				}
			case EIFMT_BVAL:
				b := data[pos+2]
				pos += 4
				if !yield(NVInfoEntry{Format: format, Attr: attr, Byte: b}, nil) {
					return
				}
			case EIFMT_HVAL:
				h := binary.LittleEndian.Uint16(data[pos+2 : pos+4])
				pos += 4
				if !yield(NVInfoEntry{Format: format, Attr: attr, Half: h}, nil) {
					return
				}
			case EIFMT_SVAL:
				size := int(binary.LittleEndian.Uint16(data[pos+2 : pos+4]))
				pos += 4
				if pos+size > len(data) {
					yield(NVInfoEntry{}, fmt.Errorf("%w: attr=%s want=%d rem=%d", ErrNVInfoTruncated, attr, size, len(data)-pos))
					return
				}
				val := make([]byte, size)
				copy(val, data[pos:pos+size])
				padded := (size + 3) &^ 3
				if pos+padded > len(data) {
					padded = size
				}
				pos += padded
				if !yield(NVInfoEntry{Format: format, Attr: attr, Value: val}, nil) {
					return
				}
			default:
				yield(NVInfoEntry{}, fmt.Errorf("%w: 0x%02x at offset %d", ErrNVInfoUnknownFormat, uint8(format), pos))
				return
			}
		}
	}
}

func ParseNVInfo(data []byte) ([]NVInfoEntry, error) {
	var out []NVInfoEntry
	for entry, err := range IterNVInfo(data) {
		if err != nil {
			return nil, err
		}
		out = append(out, entry)
	}
	return out, nil
}

func EncodeNVInfo(entries []NVInfoEntry) ([]byte, error) {
	var out []byte
	for _, e := range entries {
		switch e.Format {
		case EIFMT_NVAL:
			out = append(out, byte(e.Format), byte(e.Attr), 0, 0)
		case EIFMT_BVAL:
			out = append(out, byte(e.Format), byte(e.Attr), e.Byte, 0)
		case EIFMT_HVAL:
			var hdr [4]byte
			hdr[0] = byte(e.Format)
			hdr[1] = byte(e.Attr)
			binary.LittleEndian.PutUint16(hdr[2:4], e.Half)
			out = append(out, hdr[:]...)
		case EIFMT_SVAL:
			if len(e.Value) > 0xffff {
				return nil, fmt.Errorf("%w: %d bytes", ErrNVInfoPayloadTooBig, len(e.Value))
			}
			var hdr [4]byte
			hdr[0] = byte(e.Format)
			hdr[1] = byte(e.Attr)
			binary.LittleEndian.PutUint16(hdr[2:4], uint16(len(e.Value)))
			out = append(out, hdr[:]...)
			out = append(out, e.Value...)
			if pad := (4 - len(e.Value)%4) % 4; pad > 0 {
				var zeros [3]byte
				out = append(out, zeros[:pad]...)
			}
		default:
			return nil, fmt.Errorf("%w: 0x%02x", ErrNVInfoUnknownFormat, uint8(e.Format))
		}
	}
	return out, nil
}

func EncodeKParamInfo(p KParamInfo) NVInfoEntry {
	var buf [12]byte
	binary.LittleEndian.PutUint32(buf[0:4], p.Index)
	binary.LittleEndian.PutUint16(buf[4:6], p.Ordinal)
	binary.LittleEndian.PutUint16(buf[6:8], p.Offset)
	var isCBank uint32
	if p.IsCBank {
		isCBank = 1
	}
	flags := uint32(p.LogAlign) |
		(uint32(p.Space&0x0f) << 8) |
		(uint32(p.CBank&0x1f) << 12) |
		(isCBank << 17) |
		(uint32(p.Size&0x3fff) << 18)
	binary.LittleEndian.PutUint32(buf[8:12], flags)
	return NVInfoEntry{
		Format: EIFMT_SVAL,
		Attr:   EIATTR_KPARAM_INFO,
		Value:  buf[:],
	}
}

func DecodeKParamInfo(e NVInfoEntry) (KParamInfo, error) {
	if e.Format != EIFMT_SVAL || e.Attr != EIATTR_KPARAM_INFO || len(e.Value) != 12 {
		return KParamInfo{}, fmt.Errorf("%w: KPARAM_INFO format=0x%02x attr=%s len=%d",
			ErrNVInfoInvalidEntry, uint8(e.Format), e.Attr, len(e.Value))
	}
	flags := binary.LittleEndian.Uint32(e.Value[8:12])
	return KParamInfo{
		Index:    binary.LittleEndian.Uint32(e.Value[0:4]),
		Ordinal:  binary.LittleEndian.Uint16(e.Value[4:6]),
		Offset:   binary.LittleEndian.Uint16(e.Value[6:8]),
		LogAlign: uint8(flags & 0xff),
		Space:    uint8((flags >> 8) & 0x0f),
		CBank:    uint8((flags >> 12) & 0x1f),
		IsCBank:  (flags>>17)&1 != 0,
		Size:     uint16((flags >> 18) & 0x3fff),
	}, nil
}

func EncodeParamCBank(p ParamCBank) NVInfoEntry {
	var buf [8]byte
	binary.LittleEndian.PutUint32(buf[0:4], p.SymbolIndex)
	binary.LittleEndian.PutUint16(buf[4:6], p.Offset)
	binary.LittleEndian.PutUint16(buf[6:8], p.Size)
	return NVInfoEntry{
		Format: EIFMT_SVAL,
		Attr:   EIATTR_PARAM_CBANK,
		Value:  buf[:],
	}
}

func DecodeParamCBank(e NVInfoEntry) (ParamCBank, error) {
	if e.Format != EIFMT_SVAL || e.Attr != EIATTR_PARAM_CBANK || len(e.Value) != 8 {
		return ParamCBank{}, fmt.Errorf("%w: PARAM_CBANK format=0x%02x attr=%s len=%d",
			ErrNVInfoInvalidEntry, uint8(e.Format), e.Attr, len(e.Value))
	}
	return ParamCBank{
		SymbolIndex: binary.LittleEndian.Uint32(e.Value[0:4]),
		Offset:      binary.LittleEndian.Uint16(e.Value[4:6]),
		Size:        binary.LittleEndian.Uint16(e.Value[6:8]),
	}, nil
}

func EncodeRegCount(r RegCount) NVInfoEntry {
	var buf [8]byte
	binary.LittleEndian.PutUint32(buf[0:4], r.SymbolIndex)
	binary.LittleEndian.PutUint32(buf[4:8], r.RegCount)
	return NVInfoEntry{
		Format: EIFMT_SVAL,
		Attr:   EIATTR_REGCOUNT,
		Value:  buf[:],
	}
}

func DecodeRegCount(e NVInfoEntry) (RegCount, error) {
	if e.Format != EIFMT_SVAL || e.Attr != EIATTR_REGCOUNT || len(e.Value) != 8 {
		return RegCount{}, fmt.Errorf("%w: REGCOUNT format=0x%02x attr=%s len=%d",
			ErrNVInfoInvalidEntry, uint8(e.Format), e.Attr, len(e.Value))
	}
	return RegCount{
		SymbolIndex: binary.LittleEndian.Uint32(e.Value[0:4]),
		RegCount:    binary.LittleEndian.Uint32(e.Value[4:8]),
	}, nil
}
