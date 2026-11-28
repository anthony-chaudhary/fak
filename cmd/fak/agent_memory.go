package main

import (
	"os"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/memoryread"
	"github.com/anthony-chaudhary/fak/internal/memq"
)

// DefaultAgentMemoryDigestMaxBytes caps default memory digest injection at 8 KiB (#14529).
const DefaultAgentMemoryDigestMaxBytes = 8192

func agentMemoryDigestMaxBytes() int {
	if val := strings.TrimSpace(os.Getenv("FAK_AGENT_MEMORY_MAX_BYTES")); val != "" {
		if n, err := strconv.Atoi(val); err == nil && n > 0 {
			return n
		}
	}
	return DefaultAgentMemoryDigestMaxBytes
}

// resolveAgentMemoryOption inspects the workspace root and flags to discover or resolve
// the memory store, render a verified fresh notes digest via memq.RenderNotesDigest,
// and return an agent.WithMemoryDigest RunOption (or nil if disabled / no store).
func resolveAgentMemoryOption(enabled bool, storeFlag, root string) (agent.RunOption, string) {
	if !enabled {
		return nil, ""
	}
	store := memoryread.ResolveStore(root, storeFlag)
	if store == "" {
		return nil, ""
	}
	digest := memq.RenderNotesDigest(store, false, agentMemoryDigestMaxBytes())
	if strings.TrimSpace(digest) == "" || strings.HasPrefix(digest, "(no committed memory mirror at ") {
		return nil, store
	}
	return agent.WithMemoryDigest(digest), store
}
