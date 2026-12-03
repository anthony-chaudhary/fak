package model

import "io"

// v41_expert_heat.go: backward-compatible DS4.1 aliases for the model-agnostic
// routing-frequency heat counters in moe_expert_heat.go.

// V41ExpertHeatFileEnvVar names the heat file read at install and written by DumpV41ExpertHeat.
const V41ExpertHeatFileEnvVar = MoEExpertHeatFileLegacyEnvVar

// ErrV41ExpertHeat marks every refusal from the heat counters and heat file.
var ErrV41ExpertHeat = ErrMoEExpertHeat

type v41ExpertHeat = moeExpertHeat

func newV41ExpertHeat() *v41ExpertHeat {
	return newMoEExpertHeat()
}

// WriteV41ExpertHeat forwards to WriteMoEExpertHeat.
func WriteV41ExpertHeat(w io.Writer, recs []V41HotExpert) error {
	return WriteMoEExpertHeat(w, recs)
}

// ReadV41ExpertHeat forwards to ReadMoEExpertHeat.
func ReadV41ExpertHeat(r io.Reader) ([]V41HotExpert, error) {
	return ReadMoEExpertHeat(r)
}

func readV41ExpertHeatFile(path string) ([]V41HotExpert, error) {
	return readMoEExpertHeatFile(path)
}

func writeV41ExpertHeatFile(path string, recs []V41HotExpert) error {
	return writeMoEExpertHeatFile(path, recs)
}

func v41ExpertHeatFromEnv() (*v41ExpertHeat, error) {
	return moeExpertHeatFromEnv()
}

// DumpV41ExpertHeat forwards to DumpMoEExpertHeat.
func (m *Model) DumpV41ExpertHeat() error {
	return m.DumpMoEExpertHeat()
}
