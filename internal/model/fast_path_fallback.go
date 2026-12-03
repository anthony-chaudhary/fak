package model

import (
	"fmt"
	"io"
	"os"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const (
	stageQwen35PrefillTokenLoop       = "qwen35_prefill_token_loop"
	stageQwen35GDNBatchedUnrecognized = "qwen35_gdn_batched_unrecognized"
)

func init() {
	compute.DeclareHostFallbackStage(stageQwen35PrefillTokenLoop)
	compute.DeclareHostFallbackStage(stageQwen35GDNBatchedUnrecognized)
}

// fastPathFallbackOut is a package var so tests can capture the one-line notice.
var fastPathFallbackOut io.Writer = os.Stderr

var fastPathFallbackLogged struct {
	mu   sync.Mutex
	seen map[string]bool
}

// logFastPathFallbackOnce prints one greppable line per stage per process, so an
// operator sees the slow route without a flood of per-prompt output.
func logFastPathFallbackOnce(stage, reason, detail string) {
	fastPathFallbackLogged.mu.Lock()
	defer fastPathFallbackLogged.mu.Unlock()
	if fastPathFallbackLogged.seen[stage] {
		return
	}
	if fastPathFallbackLogged.seen == nil {
		fastPathFallbackLogged.seen = make(map[string]bool)
	}
	fastPathFallbackLogged.seen[stage] = true
	fmt.Fprintf(fastPathFallbackOut, "fak: fast-path fallback stage=%s reason=%s: %s\n", stage, reason, detail)
}
