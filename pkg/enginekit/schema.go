package enginekit

type EngineEndpointSchema struct {
	Method      string `json:"method"`
	Path        string `json:"path"`
	Description string `json:"description"`
	Streaming   bool   `json:"streaming,omitempty"`
}

type EngineSchema struct {
	ContractVersion       string                 `json:"contract_version"`
	EngineID              string                 `json:"engine_id"`
	SpecDigest            string                 `json:"spec_digest"`
	Generation            int                    `json:"generation"`
	Endpoints             []EngineEndpointSchema `json:"endpoints"`
	Planes                []EnginePlane          `json:"planes"`
	Components            []ComponentState       `json:"components"`
	MCPTools              []mcpToolDefinition    `json:"mcp_tools"`
	FamiliarAnalogies     map[string]string      `json:"familiar_analogies,omitempty"`
	VerificationStandards []MetricStandardDoc    `json:"verification_standards,omitempty"`
}

func (r *Runner) Schema() EngineSchema {
	eng := r.Engine()
	spec := eng.Spec()
	inv := r.Components()
	return EngineSchema{
		ContractVersion:       spec.ContractVersion,
		EngineID:              inv.EngineID,
		SpecDigest:            inv.SpecDigest,
		Generation:            inv.Generation,
		Endpoints:             engineEndpointSchemas(),
		Planes:                SupportedPlanes(),
		Components:            inv.Components,
		MCPTools:              mcpToolDefinitions(),
		FamiliarAnalogies:     FamiliarMentalModel(),
		VerificationStandards: VerificationStandards(),
	}
}

func engineEndpointSchemas() []EngineEndpointSchema {
	return []EngineEndpointSchema{
		{Method: "GET", Path: "/healthz", Description: "Engine liveness, spec digest, generation, and cyber posture."},
		{Method: "GET", Path: "/v1/models", Description: "OpenAI-compatible model list."},
		{Method: "GET", Path: "/v1/engine/schema", Description: "Self-describing schema of engine endpoints, planes, component states, and MCP tools (like FastAPI /openapi.json)."},
		{Method: "GET", Path: "/v1/engine/spec", Description: "Active EngineSpec, digest, generation, and control state."},
		{Method: "GET", Path: "/v1/engine/metrics", Description: "Runner latency, throughput, and error metrics."},
		{Method: "GET", Path: "/v1/engine/telemetry", Description: "Live telemetry, control state, active policy, and traffic observations."},
		{Method: "GET", Path: "/v1/engine/events", Description: "Reload, rollback, and policy transition events (SSE when stream=1; like Vite HMR / error overlay stream).", Streaming: true},
		{Method: "GET", Path: "/v1/engine/components", Description: "Component inventory, active generation, and hot-reload history."},
		{Method: "POST", Path: "/v1/engine/components/reload", Description: "Hot-reload a component or compiled kernel."},
		{Method: "POST", Path: "/v1/engine/components/reload/batch", Description: "Compile and evaluate a batch of candidate component hot-reloads."},
		{Method: "POST", Path: "/v1/engine/components/rollback", Description: "Roll back the engine runner to a prior generation snapshot."},
		{Method: "POST", Path: "/v1/engine/rsi/policy", Description: "Apply an external RSI policy with guardrail clamping."},
		{Method: "POST", Path: "/v1/engine/rsi/revert", Description: "Revert to the prior external RSI policy snapshot."},
		{Method: "POST", Path: "/v1/engine/mcp", Description: "JSON-RPC 2.0 MCP control-plane endpoint (like Swagger UI interactive tool surface)."},
		{Method: "POST", Path: "/v1/chat/completions", Description: "OpenAI-compatible chat completions with optional SSE streaming.", Streaming: true},
	}
}
