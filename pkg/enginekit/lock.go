package enginekit

// LockSchema is the schema identifier for generated engine.lock.json files.
const LockSchema = "fak.engine.lock/v1"

// Lockfile records the provenance, ownership contract, and lifecycle commands
// for a generated custom engine repository.
type Lockfile struct {
	Schema          string            `json:"schema"`
	Generator       string            `json:"generator"`
	FAKModule       string            `json:"fak_module"`
	FAKVersion      string            `json:"fak_version"`
	ContractVersion string            `json:"contract_version"`
	SpecDigest      string            `json:"spec_digest"`
	Preset          string            `json:"preset,omitempty"`
	Ownership       map[string]string `json:"ownership"`
	Build           []string          `json:"build,omitempty"`
	Run             []string          `json:"run,omitempty"`
	Upgrade         []string          `json:"upgrade,omitempty"`
}
