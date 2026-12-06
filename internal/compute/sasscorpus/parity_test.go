package sasscorpus

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func repoRootForCorpusTest(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("Getwd: %v", err)
	}
	for {
		if _, err := os.Stat(filepath.Join(wd, "go.mod")); err == nil {
			return wd
		}
		parent := filepath.Dir(wd)
		if parent == wd {
			t.Fatal("go.mod not found")
		}
		wd = parent
	}
}

func TestSassCorpusNVArchParity(t *testing.T) {
	c, err := LoadEmbedded()
	if err != nil {
		t.Fatalf("LoadEmbedded: %v", err)
	}

	byArch := map[string]MicroarchRecord{}
	for _, m := range c.Microarch {
		if m.RecordType == "sm_arch_spec" {
			byArch[m.ArchOrScope] = m
		}
	}

	for _, nv := range compute.KnownNVArches() {
		rec, ok := byArch[nv.Label]
		if !ok {
			t.Errorf("missing sm_arch_spec for compute NVArch %q", nv.Label)
			continue
		}
		checks := []struct {
			key  string
			want int
		}{
			{"regs_per_sm", nv.RegsPerSM},
			{"max_threads_per_sm", nv.MaxThreadsPerSM},
			{"max_warps_per_sm", nv.MaxWarpsPerSM},
			{"max_blocks_per_sm", nv.MaxBlocksPerSM},
			{"smem_per_sm_bytes", nv.SmemPerSM},
			{"warp_size", nv.WarpSize},
			{"reg_alloc_unit", nv.RegAllocUnit},
			{"warp_alloc_granularity", nv.WarpAllocGranularity},
			{"smem_alloc_unit", nv.SmemAllocUnit},
		}
		for _, ch := range checks {
			if got := int(rec.NumericFields[ch.key]); got != ch.want {
				t.Errorf("%s %s = %d, want %d", nv.Label, ch.key, got, ch.want)
			}
		}
	}
}

func TestSassCorpusRegistersExcerptAndSourceFiles(t *testing.T) {
	root := repoRootForCorpusTest(t)
	c, err := LoadEmbedded()
	if err != nil {
		t.Fatalf("LoadEmbedded: %v", err)
	}

	rawExcerpt, err := os.ReadFile(filepath.Join(root, "internal", "compute", "testdata", "lane_ptxas", "registers_excerpt.json"))
	if err != nil {
		t.Fatalf("read registers_excerpt.json: %v", err)
	}
	var excerpt []struct {
		KernelMangled string `json:"kernel_mangled"`
	}
	if err := json.Unmarshal(rawExcerpt, &excerpt); err != nil {
		t.Fatalf("unmarshal registers_excerpt.json: %v", err)
	}
	haveMangled := map[string]bool{}
	lineCountCache := map[string]int{}
	for _, k := range c.Kernels {
		if k.SymbolMangled != "" {
			haveMangled[k.SymbolMangled] = true
		}
		full := filepath.Join(root, filepath.FromSlash(k.SourceFile))
		count, ok := lineCountCache[k.SourceFile]
		if !ok {
			data, err := os.ReadFile(full)
			if err != nil {
				t.Errorf("kernel %s references missing source_file %q: %v", k.ID, k.SourceFile, err)
				lineCountCache[k.SourceFile] = -1
				continue
			}
			count = bytes.Count(data, []byte{'\n'}) + 1
			lineCountCache[k.SourceFile] = count
		}
		if count > 0 && (k.SourceLine < 1 || k.SourceLine > count) {
			t.Errorf("kernel %s source_line=%d out of [1..%d] in %s", k.ID, k.SourceLine, count, k.SourceFile)
		}
	}
	for _, r := range excerpt {
		if !haveMangled[r.KernelMangled] {
			t.Errorf("registers_excerpt symbol %q missing from corpus", r.KernelMangled)
		}
	}

	if _, err := os.Stat(filepath.Join(root, "docs", "data", "sass", "manifest.json")); err == nil {
		for name, raw := range c.RawFiles {
			diskBytes, err := os.ReadFile(filepath.Join(root, "docs", "data", "sass", name))
			if err != nil {
				t.Fatalf("read docs/data/sass/%s: %v", name, err)
			}
			if !bytes.Equal(raw, diskBytes) {
				t.Errorf("docs/data/sass/%s diverges from internal/compute/sasscorpus/testdata/%s", name, name)
			}
		}
	}
}

func TestSassCorpusSourceRefsAndNoPrivateLeaks(t *testing.T) {
	root := repoRootForCorpusTest(t)
	c, err := LoadEmbedded()
	if err != nil {
		t.Fatalf("LoadEmbedded: %v", err)
	}

	privateMarkers := []string{
		"TICKET-", "PHL-", "MBL-", "SASS-QUESTIONS", "BANDWIDTH-AND-ROOFLINE",
		"sass-silicon-", "props-vs-nvarch", "hwarch-lane-ledger", "colab-g4-",
	}
	for name, raw := range c.RawFiles {
		txt := string(raw)
		for _, bad := range privateMarkers {
			if strings.Contains(txt, bad) {
				t.Errorf("%s contains private reference token %q", name, bad)
			}
		}
	}

	fullDocsTree := false
	if st, err := os.Stat(filepath.Join(root, "docs", "FAQ.md")); err == nil && !st.IsDir() {
		fullDocsTree = true
	}
	rePath := regexp.MustCompile(`(?:internal|pkg|cmd|docs)/[A-Za-z0-9_.\-/]+`)
	checkRefs := func(id, s string) {
		for _, tok := range rePath.FindAllString(s, -1) {
			tok = strings.TrimRight(tok, ".,;:)")
			if idx := strings.IndexByte(tok, ':'); idx > 0 {
				tok = tok[:idx]
			}
			if strings.HasPrefix(tok, "docs/") && !strings.HasPrefix(tok, "docs/data/") && tok != "docs/explainers/ptx-and-sass.md" && !strings.HasPrefix(tok, "docs/explainers/hardware-isa") && !fullDocsTree {
				continue
			}
			if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(tok))); err != nil {
				t.Errorf("%s references missing repo path %q (from %q): %v", id, tok, s, err)
			}
		}
	}
	for _, cl := range c.Climbs {
		checkRefs(cl.ID, cl.SourceRef)
	}
	for _, lw := range c.Lowering {
		checkRefs(lw.ID, lw.SourceRef)
		checkRefs(lw.ID+" example", lw.FakExampleRef)
	}
	for _, m := range c.Microarch {
		checkRefs(m.ID, m.SourceRef)
	}
	for _, xv := range c.CrossVendor {
		checkRefs(xv.ID, xv.SourceRef)
	}
}
