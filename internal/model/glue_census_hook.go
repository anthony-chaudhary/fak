package model

import (
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

var glueCensusOn = os.Getenv("FAK_GLUE_CENSUS") == "1"

const glueCensusFlushEvery = 1024

var (
	glueCensusTotal atomic.Int64
	glueCensusMu    sync.Mutex
	glueCensusSites = map[string]int64{} // normalized site -> count
)

func glueCensusCountIfDevice(be compute.Backend, site string) {
	if !glueCensusOn || be == nil {
		return
	}
	if !be.Caps().DeviceMemory {
		return
	}
	glueCensusCount(site)
}

func glueCensusCount(site string) {
	if !glueCensusOn {
		return
	}
	total := glueCensusTotal.Add(1)
	glueCensusMu.Lock()
	key := normalizeGlueCensusSite(site)
	glueCensusSites[key]++
	var line string
	if total%glueCensusFlushEvery == 0 {
		line = renderGlueCensusLineLocked(total)
	}
	glueCensusMu.Unlock()
	if line != "" {
		fmt.Fprintln(os.Stderr, line)
	}
}

func normalizeGlueCensusSite(name string) string {
	parts := strings.Split(name, ".")
	if len(parts) > 3 && parts[0] == "model" && parts[1] == "layers" {
		return strings.Join(parts[3:], ".")
	}
	return name
}

func renderGlueCensusLineLocked(total int64) string {
	type kv struct {
		site string
		n    int64
	}
	rows := make([]kv, 0, len(glueCensusSites))
	for s, n := range glueCensusSites {
		rows = append(rows, kv{s, n})
	}
	sort.Slice(rows, func(i, j int) bool {
		if rows[i].n != rows[j].n {
			return rows[i].n > rows[j].n
		}
		return rows[i].site < rows[j].site
	})
	top := rows
	if len(top) > 8 {
		top = top[:8]
	}
	var b strings.Builder
	b.WriteString(fmt.Sprintf("fak-glue-census: round_trips=%d sites=%d top=", total, len(rows)))
	for i, r := range top {
		if i > 0 {
			b.WriteByte(',')
		}
		fmt.Fprintf(&b, "%s=%d", r.site, r.n)
	}
	return b.String()
}

// glueCensusTotals exposes the current measured totals for tests and receipts.
func glueCensusTotals() (total int64, sites map[string]int64) {
	total = glueCensusTotal.Load()
	glueCensusMu.Lock()
	defer glueCensusMu.Unlock()
	out := make(map[string]int64, len(glueCensusSites))
	for s, n := range glueCensusSites {
		out[s] = n
	}
	return total, out
}
