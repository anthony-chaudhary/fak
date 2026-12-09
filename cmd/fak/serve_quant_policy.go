package main

import (
	"fmt"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	"github.com/anthony-chaudhary/fak/internal/metalgemm"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

var serveMetalAvailable = metalgemm.Available

type q2kCapableBackend interface {
	SupportsQ2K() bool
}

type denseKQuantDecision struct {
	IsCUDA     bool
	DenseQ2K   bool
	DenseQ3K   bool
	DenseQ5K   bool
	DenseQ6K   bool
	IQResident []ggufload.TensorType
	IQPacked   []ggufload.TensorType
}

func (d denseKQuantDecision) retained(t ggufload.TensorType) bool {
	switch t {
	case ggufload.TensorQ2_K:
		return d.DenseQ2K
	case ggufload.TensorQ3_K:
		return d.DenseQ3K
	case ggufload.TensorQ5_K:
		return d.DenseQ5K
	case ggufload.TensorQ6_K:
		return d.DenseQ6K
	}
	for _, u := range d.IQResident {
		if u == t {
			return true
		}
	}
	return false
}

func denseKQuantOptions(d denseKQuantDecision) []ggufload.Q4KLoadOption {
	opts := []ggufload.Q4KLoadOption{ggufload.WithDenseKQuantResident(false)}
	if d.IsCUDA {
		opts = append(opts, ggufload.WithNativeLinearAttnRows(false), ggufload.WithQwen35NativeSSMOut(false))
	}
	if d.DenseQ2K {
		opts = append(opts, ggufload.WithDenseQ2KResident(true))
	}
	if d.DenseQ6K {
		opts = append(opts, ggufload.WithDenseQ6KResident(true))
	}
	if d.DenseQ5K {
		opts = append(opts, ggufload.WithDenseQ5KResident(true))
	}
	if d.DenseQ3K {
		opts = append(opts, ggufload.WithDenseQ3KResident(true))
	}
	if len(d.IQResident) > 0 {
		opts = append(opts, ggufload.WithDenseIQResident(d.IQResident...))
	}
	if len(d.IQPacked) > 0 {
		opts = append(opts, ggufload.WithDenseIQPacked(d.IQPacked...))
	}
	return opts
}

func denseKQuantDecisionOf(backend compute.Backend) denseKQuantDecision {
	var d denseKQuantDecision
	if backend == nil {
		return d
	}
	d.IsCUDA = backend.Name() == "cuda"
	if cap, ok := backend.(q2kCapableBackend); ok && cap.SupportsQ2K() && backend.Caps().UploadDtype {
		d.DenseQ2K = true
	}
	d.DenseQ6K = serveNativeDenseQ6K(backend)
	d.DenseQ5K = serveNativeDenseQ5K(backend)
	d.DenseQ3K = serveNativeDenseQ3K(backend)
	if backend.Caps().DeviceMemory && backend.Caps().UploadDtype {
		supports := func(dt compute.Dtype) bool { return compute.BackendSupportsDeviceWeightDtype(backend, dt) }
		if types := ggufload.NativeIQResidentTypes(supports); len(types) > 0 {
			if _, tiles := backend.(compute.Qwen35GDNTiledOutBackend); tiles {
				d.IQResident = types
			} else {
				d.IQPacked = types
			}
		}
	}
	return d
}

func serveDenseKQuantOptions(backend compute.Backend) []ggufload.Q4KLoadOption {
	if backend == nil {
		return nil
	}
	return denseKQuantOptions(denseKQuantDecisionOf(backend))
}

func serveNativeDenseQ6K(backend compute.Backend) bool {
	if backend == nil || !backend.Caps().DeviceMemory || !backend.Caps().UploadDtype ||
		!compute.BackendSupportsDeviceWeightDtype(backend, compute.Q6_K) {
		return false
	}
	if native, ok := backend.(compute.Qwen35MTPQ6KBackend); ok {
		return native.SupportsQ6KMatMul()
	}
	return true
}

func serveNativeDenseQ5K(backend compute.Backend) bool {
	if backend == nil || !backend.Caps().DeviceMemory || !backend.Caps().UploadDtype ||
		!compute.BackendSupportsDeviceWeightDtype(backend, compute.Q5_K) {
		return false
	}
	if native, ok := backend.(interface{ SupportsQ5KMatMul() bool }); ok {
		return native.SupportsQ5KMatMul()
	}
	return true
}

func serveNativeDenseQ3K(backend compute.Backend) bool {
	if backend == nil || !backend.Caps().DeviceMemory || !backend.Caps().UploadDtype ||
		!compute.BackendSupportsDeviceWeightDtype(backend, compute.Q3_K) {
		return false
	}
	native, ok := backend.(interface{ SupportsQ3KMatMul() bool })
	return ok && native.SupportsQ3KMatMul()
}

func serveArtifactNativeKQuant(backend compute.Backend, artifact ggufload.ArtifactQuant) bool {
	if backend == nil || os.Getenv("FAK_Q4K") == "0" ||
		!backend.Caps().DeviceMemory || !backend.Caps().UploadDtype {
		return false
	}
	var q2, q3, q6 bool
	switch artifact.Name {
	case "Q2_K":
		q2 = true
	case "Q3_K":
		q3 = true
	case "Q6_K":
		q6 = true
	case "mixed(Q2_K+Q3_K)":
		q2, q3 = true, true
	case "mixed(Q2_K+Q6_K)":
		q2, q6 = true, true
	case "mixed(Q3_K+Q6_K)":
		q3, q6 = true, true
	case "mixed(Q2_K+Q3_K+Q6_K)":
		q2, q3, q6 = true, true, true
	default:
		return false
	}
	if q2 {
		native, ok := backend.(q2kCapableBackend)
		if !ok || !native.SupportsQ2K() || !compute.BackendSupportsDeviceWeightDtype(backend, compute.Q2_K) {
			return false
		}
	}
	if q3 {
		native, ok := backend.(interface{ SupportsQ3KMatMul() bool })
		if !ok || !native.SupportsQ3KMatMul() || !compute.BackendSupportsDeviceWeightDtype(backend, compute.Q3_K) {
			return false
		}
	}
	return !q6 || serveNativeDenseQ6K(backend)
}

func serveArtifactMixedQuantHostFallback(backend compute.Backend, artifact ggufload.ArtifactQuant) bool {
	if backend == nil || os.Getenv("FAK_Q4K") == "0" ||
		!backend.Caps().DeviceMemory || !backend.Caps().UploadDtype {
		return false
	}
	q6 := false
	switch artifact.Name {
	case "mixed(Q2_K+Q3_K)":
	case "mixed(Q2_K+Q3_K+Q6_K)":
		q6 = true
	default:
		return false
	}
	native, ok := backend.(q2kCapableBackend)
	if !ok || !native.SupportsQ2K() || !compute.BackendSupportsDeviceWeightDtype(backend, compute.Q2_K) {
		return false
	}
	return !q6 || serveNativeDenseQ6K(backend)
}

func serveV41CUDAHostQ3Fallback(ws *ggufload.WeightSource, backend compute.Backend) bool {
	if ws == nil || backend == nil || backend.Name() != "cuda" ||
		!serveArtifactMixedQuantHostFallback(backend, ggufload.ClassifyTensorQuant(ws.File.Tensors)) {
		return false
	}
	cfg, err := ws.File.Config()
	if err != nil || !cfg.IsDeepSeekV41() {
		return false
	}
	return true
}

func serveV41CUDAHostQ3FallbackPath(path string, backend compute.Backend) bool {
	if backend == nil || backend.Name() != "cuda" {
		return false
	}
	ws, err := ggufload.OpenWeights(path)
	if err != nil {
		return false
	}
	defer ws.Close()
	return serveV41CUDAHostQ3Fallback(ws, backend)
}

type qwen35SequencePrefillMarker interface {
	Qwen35SequencePrefillPath() string
}

func serveQwen35SequencePrefillConfig(backend compute.Backend, ggufPath string) (fakmodel.Config, bool) {
	if backend == nil || ggufPath == "" {
		return fakmodel.Config{}, false
	}
	marker, ok := backend.(qwen35SequencePrefillMarker)
	if !ok || marker.Qwen35SequencePrefillPath() != compute.Qwen35SequencePrefillPath {
		return fakmodel.Config{}, false
	}
	ws, err := ggufload.OpenWeights(ggufPath)
	if err != nil {
		return fakmodel.Config{}, false
	}
	defer ws.Close()
	cfg, err := ws.File.Config()
	if err != nil {
		return fakmodel.Config{}, false
	}
	return cfg, cfg.IsQwen35Hybrid()
}

func serveResidentQ4KLoadOptions(backend compute.Backend, ggufPath string, residentQ4K bool, artifact ggufload.ArtifactQuant) []ggufload.Q4KLoadOption {
	opts := serveDenseKQuantOptions(backend)
	if residentQ4K && (serveArtifactNativeKQuant(backend, artifact) || serveV41CUDAHostQ3FallbackPath(ggufPath, backend)) {
		opts = append(opts, ggufload.WithDenseKQuantResident(true))
	}
	if serveQwen38Q4KEmbeddingResident(backend, ggufPath, residentQ4K) {
		opts = append(opts, ggufload.WithQ4KEmbeddingResident(true))
	} else if serveQwen38Q2KEmbeddingResident(backend, ggufPath, residentQ4K) {
		opts = append(opts, ggufload.WithQ2KEmbeddingResident(true))
	} else if serveV41Q2KEmbeddingResident(ggufPath) {
		opts = append(opts, ggufload.WithQ2KEmbeddingResident(true))
	}
	if cfg, pinned := serveQwen35SequencePrefillConfig(backend, ggufPath); pinned {
		pred := func(canon string) bool { return fakmodel.Qwen35SequencePrefillDeviceResident(cfg, canon) }
		opts = append(opts, ggufload.WithStreamedDenseDeviceResident(pred))
	}
	return opts
}

func serveV41Q2KEmbeddingResident(ggufPath string) bool {
	ws, err := ggufload.OpenWeights(ggufPath)
	if err != nil {
		return false
	}
	defer ws.Close()
	return ws.DeepSeek41Q2KEmbeddingResident()
}

func serveDeviceResidentQ4K(backend compute.Backend) bool {
	if backend != nil {
		if !backend.Caps().UploadDtype {
			return false
		}
	} else if !serveMetalAvailable() {
		return false
	}
	return os.Getenv("FAK_Q4K") != "0"
}

func serveArtifactNativeIQResident(backend compute.Backend, artifact ggufload.ArtifactQuant) bool {
	if backend == nil || os.Getenv("FAK_Q4K") == "0" ||
		!backend.Caps().DeviceMemory || !backend.Caps().UploadDtype {
		return false
	}
	raw := strings.TrimSpace(artifact.Name)
	var parts []string
	if strings.HasPrefix(raw, "mixed(") && strings.HasSuffix(raw, ")") {
		inner := strings.TrimSuffix(strings.TrimPrefix(raw, "mixed("), ")")
		parts = strings.Split(inner, "+")
	} else if raw != "" && !strings.Contains(raw, "+") {
		parts = []string{raw}
	} else {
		return false
	}
	simpleDtypes := map[string]compute.Dtype{
		"IQ1_S":   compute.IQ1_S,
		"IQ1_M":   compute.IQ1_M,
		"IQ2_XXS": compute.IQ2_XXS,
		"IQ2_XS":  compute.IQ2_XS,
		"IQ2_S":   compute.IQ2_S,
		"IQ3_XXS": compute.IQ3_XXS,
		"IQ3_S":   compute.IQ3_S,
		"IQ4_XS":  compute.IQ4_XS,
		"IQ4_NL":  compute.IQ4_NL,
		"Q8_0":    compute.Q8_0,
		"Q4_K":    compute.Q4_K,
	}
	hasLowBitIQ := false
	for _, part := range parts {
		name := strings.TrimSpace(part)
		switch name {
		case "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS":
			hasLowBitIQ = true
		}
		if dtype, ok := simpleDtypes[name]; ok {
			if !compute.BackendSupportsDeviceWeightDtype(backend, dtype) {
				return false
			}
			continue
		}
		switch name {
		case "Q5_K":
			if !serveNativeDenseQ5K(backend) {
				return false
			}
		case "Q6_K":
			if !serveNativeDenseQ6K(backend) {
				return false
			}
		case "Q2_K":
			native, ok := backend.(q2kCapableBackend)
			if !ok || !native.SupportsQ2K() || !compute.BackendSupportsDeviceWeightDtype(backend, compute.Q2_K) {
				return false
			}
		case "Q3_K":
			if !serveNativeDenseQ3K(backend) {
				return false
			}
		default:
			return false
		}
	}
	return hasLowBitIQ
}

func serveArtifactResidentQ4K(backend compute.Backend, artifact ggufload.ArtifactQuant) bool {
	if servePQ2Artifact(artifact) {
		return backend == nil && os.Getenv("FAK_Q4K") != "0"
	}
	return (artifact.Q4KResident || artifact.Recipe == "UD-Q2_K_XL" || serveArtifactNativeKQuant(backend, artifact) ||
		serveArtifactMixedQuantHostFallback(backend, artifact) ||
		serveArtifactNativeIQResident(backend, artifact)) && serveDeviceResidentQ4K(backend)
}

func servePQ2Artifact(artifact ggufload.ArtifactQuant) bool { return artifact.Name == "PQ2_0" }

func serveArtifactCPUOffloadExperts(ws *ggufload.WeightSource) (bool, error) {
	if ws == nil {
		return false, nil
	}
	cfg, err := ws.File.Config()
	if err != nil {
		return false, err
	}
	if err := ggufload.RoutedExpertEncodingRefusal(cfg, ws.File.Tensors); err != nil {
		return false, err
	}
	return true, nil
}

func serveLoadCPUOffloadArm(ggufPath string, cpuOffloadExperts bool) (bool, error) {
	if !cpuOffloadExperts {
		return false, nil
	}
	ws, err := ggufload.OpenWeights(ggufPath)
	if err != nil {
		return false, nil
	}
	defer ws.Close()
	return serveLoadCPUOffloadArmFromWeightSource(ws, cpuOffloadExperts)
}

func serveLoadCPUOffloadArmFromWeightSource(ws *ggufload.WeightSource, cpuOffloadExperts bool) (bool, error) {
	if !cpuOffloadExperts || ws == nil {
		return false, nil
	}
	cfg, err := ws.File.Config()
	if err != nil {
		return false, nil
	}
	ok, _, offending := ggufload.RoutedExpertResidencyQualified(cfg, ws.File.Tensors)
	if ok {
		return true, nil
	}
	if offending != "" {
		return false, ggufload.RoutedExpertEncodingRefusal(cfg, ws.File.Tensors)
	}
	return false, nil
}

func serveQwen38Q4KEmbeddingResident(backend compute.Backend, ggufPath string, residentQ4K bool) bool {
	nativeMetal := backend == nil && serveMetalAvailable()
	nativeCUDA := false
	if backend != nil && backend.Name() == "cuda" {
		rows, ok := backend.(compute.Qwen35SequenceEmbeddingRowsBackend)
		nativeCUDA = ok && rows.Qwen35SequenceEmbeddingRowsPath() == compute.Qwen35SequenceEmbeddingRowsPath
	}
	return residentQ4K && ((nativeMetal && isWitnessedQwen38Q4KM(ggufPath)) ||
		(nativeCUDA && isWitnessedQwen38Q4KEmbeddingArtifact(ggufPath)))
}

func serveQwen38Q2KEmbeddingResident(backend compute.Backend, ggufPath string, residentQ4K bool) bool {
	native := backend == nil && serveMetalAvailable() || serveVulkanQ2KEmbeddingGather(backend)
	return residentQ4K && native && isWitnessedQwen38UDQ2KXL(ggufPath)
}

func serveVulkanQ2KEmbeddingGather(backend compute.Backend) bool {
	gather, ok := backend.(interface{ V41Q2KEmbeddingGatherAvailable() bool })
	return ok && backend.Name() == "vulkan" && gather.V41Q2KEmbeddingGatherAvailable()
}

func serveQuantProvenance(artifact ggufload.ArtifactQuant, residentQ4K bool) gateway.StartupMessage {
	resident, session := "Q8_0", "Q8_0"
	if residentQ4K {
		resident, session = "Q4_K", "Q4_K"
	}
	return serveStartupMessage("quant-provenance", "info", fmt.Sprintf(
		"artifact_quant=%s artifact_inventory=%s resident_quant=%s session_quant=%s",
		artifact.Name, artifact.Inventory, resident, session))
}
func serveStartupMessage(kind, level, text string) gateway.StartupMessage {
	return newServeStartupMessage("model-load", kind, level, text)
}

func withServeStartupMessages(p *gateway.ModelLoadProfile, messages ...gateway.StartupMessage) *gateway.ModelLoadProfile {
	if p != nil {
		p.Messages = append(p.Messages, messages...)
	}
	return p
}
