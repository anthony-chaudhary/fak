//go:build !(darwin && arm64 && cgo)

package hil

func runPlatformMicroDose(kind DoseKind, hw HardwareInfo) MicroDoseResult {
	if hw.Kind == HardwareCUDA && hw.PhysicalAvailable {
		return runCUDAMicroDose(kind, hw)
	}
	return runHostReferenceMicroDose(kind, hw)
}
