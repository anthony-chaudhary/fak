package model

import (
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/pkg/hwutil"
)

func hwutilModelID(m *Model) string {
	if m == nil {
		return "unnamed-model"
	}
	if name := strings.TrimSpace(m.Cfg.Name); name != "" {
		return name
	}
	if arch := strings.TrimSpace(m.Cfg.ModelType); arch != "" {
		return "arch:" + arch
	}
	return "unnamed-model"
}

func recordHostWeightResidency(m *Model) {
	if m == nil || len(m.raw) == 0 || m.Cfg.NumLayers <= 0 {
		return
	}
	hwutil.Default().RecordPlacement(hwutilModelID(m), hwutil.TierRAM, "host", 0, m.Cfg.NumLayers-1, int64(len(m.raw)), 0)
}

func recordWeightUpload(m *Model, be compute.Backend, deviceBytes int64, started time.Time) {
	if m == nil || be == nil || !be.Caps().DeviceMemory || deviceBytes <= 0 {
		return
	}
	device := strings.TrimSpace(be.Name())
	if device == "" {
		device = "device"
	}
	rec := hwutil.Default()
	dur := time.Since(started)
	if dur < 0 {
		dur = 0
	}
	rec.RecordTransfer(hwutil.TierRAM, hwutil.TierVRAM, deviceBytes, dur, hwutil.TransferLoad)
	if m.Cfg.NumLayers > 0 {
		rec.RecordPlacement(hwutilModelID(m), hwutil.TierVRAM, device, 0, m.Cfg.NumLayers-1, deviceBytes, 0)
	}
}

func tensorBytesOf(t compute.Tensor) int64 {
	if t.Numel() <= 0 {
		return 0
	}
	return int64(t.Numel()) * int64(t.Dtype.Bytes())
}
