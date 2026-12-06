package selfupdatecmd

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/selfupdate"
)

func runSelfUpdateCandidateCacheScorecard(path string, stdout, stderr io.Writer) int {
	p := strings.TrimSpace(path)
	if p == "" {
		fmt.Fprintln(stderr, "self-update: --score-candidate-cache requires a receipts file path")
		return 2
	}
	f, err := os.Open(p)
	if err != nil {
		fmt.Fprintf(stderr, "self-update: open candidate-cache receipts %s: %v\n", p, err)
		return 2
	}
	defer f.Close()

	payload, err := selfupdate.ScoreCandidateCacheJSONL(f)
	if err != nil {
		fmt.Fprintf(stderr, "self-update: score candidate-cache receipts: %v\n", err)
		return 2
	}
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(payload); err != nil {
		fmt.Fprintf(stderr, "self-update: encode candidate-cache scorecard: %v\n", err)
		return 2
	}
	if !payload.OK {
		return 1
	}
	return 0
}
