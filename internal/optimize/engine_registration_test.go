package optimize

import (
	// Links the engine package so its init() registers the "mock" engine alias
	// (and the canonical "echo" driver) with the ABI. Measure replays through the
	// gateway, which fails with 'engine "mock" is not registered' without this link.
	_ "github.com/anthony-chaudhary/fak/internal/engine"
)
