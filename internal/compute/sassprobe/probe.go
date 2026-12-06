package sassprobe

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const (
	SASSProbeSchema      = "fak.sass.microarch/v1"
	ParamCBankLegacy     = uint32(0x160)
	ParamCBankBlackwell  = uint32(0x380)
	SASSInsnWidthBytes   = 16
	defaultSigningSecret = "fak.sassprobe.microarch.v1"
)

var (
	ErrPhysicalExecutionUnwitnessed = errors.New("sassprobe: physical execution witness not available: refusing analytical relabeling")
	ErrUnsupportedArch              = errors.New("sassprobe: unsupported CUDA target architecture")
)

type ArchCapabilities struct {
	Arch           string `json:"arch"`
	Major          int    `json:"major"`
	Minor          int    `json:"minor"`
	HasTMEM        bool   `json:"has_tmem"`
	HasTCGen05     bool   `json:"has_tcgen05"`
	MMAMode        string `json:"mma_mode"`
	ParamCBankBase uint32 `json:"param_cbank_base"`
	L2SizeBytes    int64  `json:"l2_size_bytes"`
	Coverage       string `json:"coverage"`
}

func LookupArchCapabilities(arch string) (ArchCapabilities, error) {
	switch arch {
	case "sm_100":
		return ArchCapabilities{
			Arch:           "sm_100",
			Major:          10,
			Minor:          0,
			HasTMEM:        true,
			HasTCGen05:     true,
			MMAMode:        "tcgen05.mma",
			ParamCBankBase: ParamCBankBlackwell,
			L2SizeBytes:    128 * 1024 * 1024,
			Coverage:       compute.ClassifyCUDAArch(10, 0).String(),
		}, nil
	case "sm_120":
		return ArchCapabilities{
			Arch:           "sm_120",
			Major:          12,
			Minor:          0,
			HasTMEM:        false,
			HasTCGen05:     false,
			MMAMode:        "mma.sync.aligned.kind::f8f6f4",
			ParamCBankBase: ParamCBankBlackwell,
			L2SizeBytes:    96 * 1024 * 1024,
			Coverage:       compute.ClassifyCUDAArch(12, 0).String(),
		}, nil
	case "sm_90":
		return ArchCapabilities{
			Arch:           "sm_90",
			Major:          9,
			Minor:          0,
			HasTMEM:        false,
			HasTCGen05:     false,
			MMAMode:        "wgmma.mma_async",
			ParamCBankBase: ParamCBankLegacy,
			L2SizeBytes:    50 * 1024 * 1024,
			Coverage:       compute.ClassifyCUDAArch(9, 0).String(),
		}, nil
	case "sm_89":
		return ArchCapabilities{
			Arch:           "sm_89",
			Major:          8,
			Minor:          9,
			HasTMEM:        false,
			HasTCGen05:     false,
			MMAMode:        "mma.sync.aligned",
			ParamCBankBase: ParamCBankLegacy,
			L2SizeBytes:    72 * 1024 * 1024,
			Coverage:       compute.ClassifyCUDAArch(8, 9).String(),
		}, nil
	case "sm_80":
		return ArchCapabilities{
			Arch:           "sm_80",
			Major:          8,
			Minor:          0,
			HasTMEM:        false,
			HasTCGen05:     false,
			MMAMode:        "mma.sync.aligned",
			ParamCBankBase: ParamCBankLegacy,
			L2SizeBytes:    40 * 1024 * 1024,
			Coverage:       compute.ClassifyCUDAArch(8, 0).String(),
		}, nil
	default:
		return ArchCapabilities{}, fmt.Errorf("%w: %q", ErrUnsupportedArch, arch)
	}
}

type SASSCtrlWord struct {
	Delay        uint8 `json:"delay"`
	Yield        bool  `json:"yield"`
	WriteBarrier uint8 `json:"write_barrier"`
	ReadBarrier  uint8 `json:"read_barrier"`
	WaitMask     uint8 `json:"wait_mask"`
	ReuseMask    uint8 `json:"reuse_mask"`
}

func DecodeCtrlWord(hi uint64) SASSCtrlWord {
	return SASSCtrlWord{
		Delay:        uint8((hi >> 41) & 0xf),
		Yield:        ((hi >> 45) & 0x1) != 0,
		WriteBarrier: uint8((hi >> 46) & 0x7),
		ReadBarrier:  uint8((hi >> 49) & 0x7),
		WaitMask:     uint8((hi >> 52) & 0x3f),
		ReuseMask:    uint8((hi >> 58) & 0xf),
	}
}

func EncodeCtrlWord(hi uint64, ctrl SASSCtrlWord) uint64 {
	const ctrlMask = uint64(0x1fffff) << 41
	hi &^= ctrlMask
	hi |= uint64(ctrl.Delay&0xf) << 41
	if ctrl.Yield {
		hi |= uint64(1) << 45
	}
	hi |= uint64(ctrl.WriteBarrier&0x7) << 46
	hi |= uint64(ctrl.ReadBarrier&0x7) << 49
	hi |= uint64(ctrl.WaitMask&0x3f) << 52
	hi |= uint64(ctrl.ReuseMask&0xf) << 58
	return hi
}

func PatchControlWord(textBytes []byte, insnIndex int, ctrl SASSCtrlWord) ([]byte, error) {
	if len(textBytes) == 0 || len(textBytes)%SASSInsnWidthBytes != 0 {
		return nil, fmt.Errorf("sassprobe: .text length %d must be a positive multiple of %d", len(textBytes), SASSInsnWidthBytes)
	}
	numInsns := len(textBytes) / SASSInsnWidthBytes
	if insnIndex < 0 || insnIndex >= numInsns {
		return nil, fmt.Errorf("sassprobe: instruction index %d out of range [0, %d)", insnIndex, numInsns)
	}
	out := make([]byte, len(textBytes))
	copy(out, textBytes)
	hiOff := insnIndex*SASSInsnWidthBytes + 8
	hi := binary.LittleEndian.Uint64(out[hiOff : hiOff+8])
	binary.LittleEndian.PutUint64(out[hiOff:hiOff+8], EncodeCtrlWord(hi, ctrl))
	return out, nil
}

type ALUPairLatency struct {
	Producer       string `json:"producer"`
	Consumer       string `json:"consumer"`
	MinDelayCycles int    `json:"min_delay_cycles"`
	Pipe           string `json:"pipe"`
}

type PipeThroughput struct {
	Opcode             string  `json:"opcode"`
	OpsPerSMPerCycle   float64 `json:"ops_per_sm_per_cycle"`
	LatencyCycles      int     `json:"latency_cycles"`
	InitiationInterval int     `json:"initiation_interval"`
}

type LoadWidthCeiling struct {
	Instruction   string  `json:"instruction"`
	WidthBits     int     `json:"width_bits"`
	BandwidthGBps float64 `json:"bandwidth_gbps"`
}

type MicroarchProfile struct {
	Schema            string                `json:"schema"`
	TargetArch        string                `json:"target_arch"`
	Capabilities      ArchCapabilities      `json:"capabilities"`
	ALUPairLatencies  []ALUPairLatency      `json:"alu_pair_latencies"`
	PipeThroughputs   []PipeThroughput      `json:"pipe_throughputs"`
	LoadWidthCeilings []LoadWidthCeiling    `json:"load_width_ceilings"`
	L2Distance        *SML2DistanceMatrix   `json:"l2_distance,omitempty"`
	L2FlushPlan       L2FlushPlan           `json:"l2_flush_plan"`
	SASSFoldChecks    []SASSFoldCheckResult `json:"sass_fold_checks,omitempty"`
	Timestamp         string                `json:"timestamp"`
	Simulated         bool                  `json:"simulated"`
	ExecutionWitness  string                `json:"execution_witness,omitempty"`
	Digest            string                `json:"digest,omitempty"`
	Signature         string                `json:"signature,omitempty"`
	Verified          bool                  `json:"verified"`
}

func (p *MicroarchProfile) ComputeDigest() (string, error) {
	clone := *p
	clone.Digest = ""
	clone.Signature = ""
	clone.Verified = false
	raw, err := json.Marshal(clone)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(raw)
	return fmt.Sprintf("sha256:%s", hex.EncodeToString(sum[:])), nil
}

func (p *MicroarchProfile) Sign(secret []byte) error {
	digest, err := p.ComputeDigest()
	if err != nil {
		return err
	}
	p.Digest = digest
	if len(secret) == 0 {
		secret = []byte(defaultSigningSecret)
	}
	mac := hmac.New(sha256.New, secret)
	mac.Write([]byte(digest))
	p.Signature = fmt.Sprintf("fak-sig:sha256:%s", hex.EncodeToString(mac.Sum(nil)))
	p.Verified = true
	return nil
}

func (p *MicroarchProfile) Verify() error {
	if p.Schema != SASSProbeSchema {
		return fmt.Errorf("sassprobe: invalid schema %q, want %q", p.Schema, SASSProbeSchema)
	}
	caps, err := LookupArchCapabilities(p.TargetArch)
	if err != nil {
		return err
	}
	if p.Capabilities.Arch != caps.Arch {
		return fmt.Errorf("sassprobe: capability arch %q != target %q", p.Capabilities.Arch, caps.Arch)
	}
	if p.Capabilities.HasTMEM != caps.HasTMEM || p.Capabilities.HasTCGen05 != caps.HasTCGen05 {
		return fmt.Errorf("sassprobe: arch %s TMEM/tcgen05 mismatch (got tmem=%v tcgen05=%v, want tmem=%v tcgen05=%v)",
			p.TargetArch, p.Capabilities.HasTMEM, p.Capabilities.HasTCGen05, caps.HasTMEM, caps.HasTCGen05)
	}
	if p.Capabilities.ParamCBankBase != caps.ParamCBankBase {
		return fmt.Errorf("sassprobe: arch %s param cbank base 0x%x != want 0x%x",
			p.TargetArch, p.Capabilities.ParamCBankBase, caps.ParamCBankBase)
	}
	if err := ValidateL2FlushPlan(p.L2FlushPlan); err != nil {
		return err
	}
	for _, fc := range p.SASSFoldChecks {
		if fc.Folded || fc.InstructionCount < MinMicrobenchSASSInsns {
			return fmt.Errorf("%w: kernel %q folded (%d insns)", ErrSASSFolded, fc.KernelName, fc.InstructionCount)
		}
	}
	if !p.Simulated && p.ExecutionWitness == "" {
		return errors.New("sassprobe: profile claims physical execution (simulated=false) but lacks execution witness")
	}
	if p.Digest == "" {
		return errors.New("sassprobe: missing verification digest")
	}
	expectedDigest, err := p.ComputeDigest()
	if err != nil {
		return fmt.Errorf("sassprobe: failed to compute digest: %w", err)
	}
	if p.Digest != expectedDigest {
		return fmt.Errorf("sassprobe: digest mismatch: got %s, want %s", p.Digest, expectedDigest)
	}
	if !p.Verified {
		return errors.New("sassprobe: profile not marked verified")
	}
	return nil
}

func (p *MicroarchProfile) JSON() ([]byte, error) {
	return json.MarshalIndent(p, "", "  ")
}

func BuildSimulatedProfile(arch string) (*MicroarchProfile, error) {
	caps, err := LookupArchCapabilities(arch)
	if err != nil {
		return nil, err
	}
	flushPlan, err := PlanL2ReadFlush(caps.L2SizeBytes)
	if err != nil {
		return nil, err
	}

	numSMs, numGPCs := 16, 4
	if arch == "sm_100" {
		numSMs, numGPCs = 16, 8
	}
	l2Matrix, err := BuildSyntheticSML2Matrix(arch, numSMs, numGPCs)
	if err != nil {
		return nil, err
	}

	aluPairs := []ALUPairLatency{
		{Producer: "FADD", Consumer: "FMUL", MinDelayCycles: 4, Pipe: "FMA"},
		{Producer: "FFMA", Consumer: "FFMA", MinDelayCycles: 4, Pipe: "FMA"},
		{Producer: "IADD3", Consumer: "IMAD", MinDelayCycles: 4, Pipe: "INT"},
		{Producer: "ISETP", Consumer: "BRA", MinDelayCycles: 13, Pipe: "CTRL"},
	}

	pipeTputs := []PipeThroughput{
		{Opcode: "FFMA", OpsPerSMPerCycle: 128, LatencyCycles: 4, InitiationInterval: 2},
		{Opcode: "HFMA2", OpsPerSMPerCycle: 256, LatencyCycles: 4, InitiationInterval: 1},
		{Opcode: "I2F.U32", OpsPerSMPerCycle: 64, LatencyCycles: 6, InitiationInterval: 2},
		{Opcode: "I2F.U64", OpsPerSMPerCycle: 16, LatencyCycles: 18, InitiationInterval: 8},
	}
	if arch == "sm_100" {
		pipeTputs = append(pipeTputs,
			PipeThroughput{Opcode: "tcgen05.mma", OpsPerSMPerCycle: 4096, LatencyCycles: 32, InitiationInterval: 8},
			PipeThroughput{Opcode: "tma2d_lat", OpsPerSMPerCycle: 1, LatencyCycles: 280, InitiationInterval: 16},
		)
	} else if arch == "sm_120" {
		pipeTputs = append(pipeTputs,
			PipeThroughput{Opcode: "mma.sync.aligned.kind::f8f6f4", OpsPerSMPerCycle: 2048, LatencyCycles: 16, InitiationInterval: 4},
		)
	}

	bwScale := 1.0
	if arch == "sm_100" {
		bwScale = 4.4
	}
	loadCeilings := []LoadWidthCeiling{
		{Instruction: "LDG.E.32", WidthBits: 32, BandwidthGBps: 420.0 * bwScale},
		{Instruction: "LDG.E.64", WidthBits: 64, BandwidthGBps: 980.0 * bwScale},
		{Instruction: "LDG.E.128", WidthBits: 128, BandwidthGBps: 1680.0 * bwScale},
	}

	profile := &MicroarchProfile{
		Schema:            SASSProbeSchema,
		TargetArch:        arch,
		Capabilities:      caps,
		ALUPairLatencies:  aluPairs,
		PipeThroughputs:   pipeTputs,
		LoadWidthCeilings: loadCeilings,
		L2Distance:        l2Matrix,
		L2FlushPlan:       flushPlan,
		Timestamp:         time.Now().UTC().Format(time.RFC3339),
		Simulated:         true,
	}

	if err := profile.Sign(nil); err != nil {
		return nil, fmt.Errorf("sassprobe: failed to sign profile: %w", err)
	}
	return profile, nil
}

func RunPhysicalProbe(ctx context.Context, arch string) (*MicroarchProfile, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if _, err := LookupArchCapabilities(arch); err != nil {
		return nil, err
	}
	return nil, ErrPhysicalExecutionUnwitnessed
}
