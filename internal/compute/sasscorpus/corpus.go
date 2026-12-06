package sasscorpus

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

//go:embed testdata/*.jsonl testdata/*.json
var embeddedFS embed.FS

func LoadEmbedded() (*Corpus, error) {
	return loadFromFS(embeddedFS, "testdata")
}

func LoadFromRoot(root string) (*Corpus, error) {
	base := filepath.Join(root, "docs", "data", "sass")
	info, err := os.Stat(base)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("not a directory: %s", base)
	}
	return loadFromFS(os.DirFS(base), ".")
}

func loadFromFS(fsys fs.FS, dir string) (*Corpus, error) {
	c := &Corpus{RawFiles: make(map[string][]byte)}
	manifestBytes, err := fs.ReadFile(fsys, joinFS(dir, "manifest.json"))
	if err != nil {
		return nil, fmt.Errorf("read manifest.json: %w", err)
	}
	c.RawFiles["manifest.json"] = manifestBytes
	if err := json.Unmarshal(manifestBytes, &c.Manifest); err != nil {
		return nil, fmt.Errorf("parse manifest.json: %w", err)
	}
	if summaryBytes, err := fs.ReadFile(fsys, joinFS(dir, "nvidia_microarch_and_cubin_abi.json")); err == nil {
		c.RawFiles["nvidia_microarch_and_cubin_abi.json"] = summaryBytes
	}

	c.Kernels, err = decodeJSONL[KernelRecord](fsys, joinFS(dir, "fak_kernel_sass_corpus.jsonl"), "fak_kernel_sass_corpus.jsonl", c.RawFiles)
	if err != nil {
		return nil, err
	}
	c.Climbs, err = decodeJSONL[ClimbPairRecord](fsys, joinFS(dir, "fak_climb_pairs.jsonl"), "fak_climb_pairs.jsonl", c.RawFiles)
	if err != nil {
		return nil, err
	}
	c.Lowering, err = decodeJSONL[LoweringRuleRecord](fsys, joinFS(dir, "ptx_cuda_to_sass_lowering.jsonl"), "ptx_cuda_to_sass_lowering.jsonl", c.RawFiles)
	if err != nil {
		return nil, err
	}
	c.Microarch, err = decodeJSONL[MicroarchRecord](fsys, joinFS(dir, "nvidia_microarch_and_cubin_abi.jsonl"), "nvidia_microarch_and_cubin_abi.jsonl", c.RawFiles)
	if err != nil {
		return nil, err
	}
	c.CrossVendor, err = decodeJSONL[CrossVendorRecord](fsys, joinFS(dir, "cross_vendor_baremetal_isa.jsonl"), "cross_vendor_baremetal_isa.jsonl", c.RawFiles)
	if err != nil {
		return nil, err
	}
	return c, nil
}

func joinFS(dir, file string) string {
	if dir == "." || dir == "" {
		return file
	}
	return dir + "/" + file
}

func decodeJSONL[T any](fsys fs.FS, path, key string, rawMap map[string][]byte) ([]T, error) {
	raw, err := fs.ReadFile(fsys, path)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}
	rawMap[key] = raw
	sc := bufio.NewScanner(bytes.NewReader(raw))
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	var out []T
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var item T
		if err := json.Unmarshal(line, &item); err != nil {
			return nil, fmt.Errorf("%s:%d: %w", path, lineNo, err)
		}
		out = append(out, item)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("scan %s: %w", path, err)
	}
	return out, nil
}

func (c *Corpus) Summary() Summary {
	total := len(c.Kernels) + len(c.Climbs) + len(c.Lowering) + len(c.Microarch) + len(c.CrossVendor)
	base := c.Manifest.BaselineStructuredCount
	if base <= 0 {
		base = 57
	}
	back := map[string]int{}
	prov := map[string]int{}
	hwPending := 0

	for _, k := range c.Kernels {
		back[k.Backend]++
		prov[k.ProvenanceTag]++
		if strings.HasPrefix(k.SASSDisasmStatus, "hw_pending") || k.CaptureTicket != "" {
			hwPending++
		}
	}
	for _, cl := range c.Climbs {
		back[cl.Backend]++
		prov[cl.ProvenanceTag]++
	}
	for _, lw := range c.Lowering {
		prov[lw.ProvenanceTag]++
	}
	for _, m := range c.Microarch {
		prov[m.ProvenanceTag]++
		if m.CaptureTicket != "" {
			hwPending++
		}
	}
	for _, xv := range c.CrossVendor {
		back[xv.BackendScope]++
		prov[xv.ProvenanceTag]++
		if xv.CaptureTicket != "" {
			hwPending++
		}
	}

	return Summary{
		Schema:          "fak.sass-corpus-summary/1",
		TotalRecords:    total,
		BaselineRecords: base,
		ExpansionFactor: float64(total) / float64(base),
		AxisCounts: map[string]int{
			"kernels":      len(c.Kernels),
			"climb_pairs":  len(c.Climbs),
			"lowering":     len(c.Lowering),
			"microarch":    len(c.Microarch),
			"cross_vendor": len(c.CrossVendor),
		},
		BackendCounts:     back,
		ProvenanceCounts:  prov,
		HWPendingCaptures: hwPending,
		CaptureTickets:    append([]string(nil), c.Manifest.PendingCaptureQueues...),
	}
}

func (c *Corpus) Show(id string) (any, string, bool) {
	for _, k := range c.Kernels {
		if k.ID == id {
			return k, "kernels", true
		}
	}
	for _, cl := range c.Climbs {
		if cl.ID == id {
			return cl, "climb_pairs", true
		}
	}
	for _, lw := range c.Lowering {
		if lw.ID == id {
			return lw, "lowering", true
		}
	}
	for _, m := range c.Microarch {
		if m.ID == id {
			return m, "microarch", true
		}
	}
	for _, xv := range c.CrossVendor {
		if xv.ID == id {
			return xv, "cross_vendor", true
		}
	}
	return nil, "", false
}

func (c *Corpus) Query(opt QueryOptions) QueryResult {
	limit := opt.Limit
	if limit <= 0 {
		limit = 50
	}
	axisFilter := strings.ToLower(strings.TrimSpace(opt.Axis))
	if axisFilter == "" {
		axisFilter = "all"
	}
	term := strings.ToLower(strings.TrimSpace(opt.Term))
	backend := strings.ToLower(strings.TrimSpace(opt.Backend))
	prov := strings.ToLower(strings.TrimSpace(opt.Provenance))

	var all []QueryMatch
	matchStr := func(haystack string) bool {
		if term == "" {
			return true
		}
		return strings.Contains(strings.ToLower(haystack), term)
	}
	allowAxis := func(a string) bool {
		return axisFilter == "all" || axisFilter == a
	}

	if allowAxis("kernels") || allowAxis("kernel") {
		for _, k := range c.Kernels {
			if backend != "" && strings.ToLower(k.Backend) != backend {
				continue
			}
			if prov != "" && strings.ToLower(k.ProvenanceTag) != prov {
				continue
			}
			blob := strings.Join([]string{k.ID, k.KernelName, k.SymbolMangled, k.SourceFile, k.OpFamily, k.ArchFloor, strings.Join(k.SASSOrISAMix, " "), k.MemoryPattern, strings.Join(k.Hazards, " "), k.Notes}, " ")
			if matchStr(blob) {
				all = append(all, QueryMatch{
					Axis: "kernels", Schema: k.Schema, ID: k.ID, Title: k.KernelName,
					BackendOrScope: k.Backend + "/" + k.ArchFloor, ProvenanceTag: k.ProvenanceTag,
					SourceRef: k.SourceRef, Detail: strings.Join(k.SASSOrISAMix, ", "),
				})
			}
		}
	}
	if allowAxis("climb") || allowAxis("climb_pairs") {
		for _, cl := range c.Climbs {
			if backend != "" && strings.ToLower(cl.Backend) != backend {
				continue
			}
			if prov != "" && strings.ToLower(cl.ProvenanceTag) != prov {
				continue
			}
			blob := strings.Join([]string{cl.ID, cl.KernelBefore, cl.KernelAfter, cl.RootCausePipe, cl.FixSummary, cl.SpeedupNote, cl.LessonOrCommit, strings.Join(cl.BeforeSASSOrIR, " "), strings.Join(cl.AfterSASSOrIR, " ")}, " ")
			if matchStr(blob) {
				all = append(all, QueryMatch{
					Axis: "climb_pairs", Schema: cl.Schema, ID: cl.ID, Title: cl.KernelBefore + " -> " + cl.KernelAfter,
					BackendOrScope: cl.Backend + "/" + cl.TargetArch, ProvenanceTag: cl.ProvenanceTag,
					SourceRef: cl.SourceRef, Detail: cl.SpeedupNote,
				})
			}
		}
	}
	if allowAxis("lowering") {
		for _, lw := range c.Lowering {
			if backend != "" && backend != "cuda" {
				continue
			}
			if prov != "" && strings.ToLower(lw.ProvenanceTag) != prov {
				continue
			}
			blob := strings.Join([]string{lw.ID, lw.Category, lw.ConstructName, lw.CUDAOrPTXPattern, strings.Join(lw.PreferredSASS, " "), strings.Join(lw.AntiPatternSASS, " "), lw.TargetPipe, lw.FixPattern}, " ")
			if matchStr(blob) {
				all = append(all, QueryMatch{
					Axis: "lowering", Schema: lw.Schema, ID: lw.ID, Title: lw.ConstructName,
					BackendOrScope: "cuda/" + lw.TargetPipe, ProvenanceTag: lw.ProvenanceTag,
					SourceRef: lw.SourceRef, Detail: lw.FixPattern,
				})
			}
		}
	}
	if allowAxis("microarch") {
		for _, m := range c.Microarch {
			if backend != "" && backend != "cuda" {
				continue
			}
			if prov != "" && strings.ToLower(m.ProvenanceTag) != prov {
				continue
			}
			blob := m.ID + " " + m.RecordType + " " + m.Name + " " + m.ArchOrScope + " " + m.Summary
			if matchStr(blob) {
				all = append(all, QueryMatch{
					Axis: "microarch", Schema: m.Schema, ID: m.ID, Title: m.Name,
					BackendOrScope: m.RecordType + "/" + m.ArchOrScope, ProvenanceTag: m.ProvenanceTag,
					SourceRef: m.SourceRef, Detail: m.Summary,
				})
			}
		}
	}
	if allowAxis("cross-vendor") || allowAxis("cross_vendor") {
		for _, xv := range c.CrossVendor {
			if backend != "" && !strings.Contains(strings.ToLower(xv.BackendScope), backend) && backend != "all" {
				continue
			}
			if prov != "" && strings.ToLower(xv.ProvenanceTag) != prov {
				continue
			}
			blob := xv.ID + " " + xv.RecordType + " " + xv.Concept + " " + xv.Summary + " " + xv.Caveats
			for k, v := range xv.Mappings {
				blob += " " + k + " " + v
			}
			if matchStr(blob) {
				all = append(all, QueryMatch{
					Axis: "cross_vendor", Schema: xv.Schema, ID: xv.ID, Title: xv.Concept,
					BackendOrScope: xv.BackendScope, ProvenanceTag: xv.ProvenanceTag,
					SourceRef: xv.SourceRef, Detail: xv.Summary,
				})
			}
		}
	}

	totalHits := len(all)
	if len(all) > limit {
		all = all[:limit]
	}
	return QueryResult{
		Query:     opt,
		TotalHits: totalHits,
		Returned:  len(all),
		Matches:   all,
	}
}

func (c *Corpus) Validate() []ValidationIssue {
	var issues []ValidationIssue
	add := func(rule, detail string) {
		issues = append(issues, ValidationIssue{Rule: rule, Detail: detail})
	}
	if c.Manifest.Schema != ManifestSchema {
		add("manifest.schema", fmt.Sprintf("got %q, want %q", c.Manifest.Schema, ManifestSchema))
	}
	allowedProv := map[string]bool{}
	for _, p := range c.Manifest.ProvenanceVocab {
		allowedProv[p] = true
	}
	allowedStatus := map[string]bool{}
	for _, s := range c.Manifest.DisasmStatusVocab {
		allowedStatus[s] = true
	}
	allowedQueues := map[string]bool{}
	for _, q := range c.Manifest.PendingCaptureQueues {
		allowedQueues[q] = true
	}

	countsByFile := map[string]int{
		"docs/data/sass/fak_kernel_sass_corpus.jsonl":         len(c.Kernels),
		"docs/data/sass/fak_climb_pairs.jsonl":                len(c.Climbs),
		"docs/data/sass/ptx_cuda_to_sass_lowering.jsonl":      len(c.Lowering),
		"docs/data/sass/nvidia_microarch_and_cubin_abi.jsonl": len(c.Microarch),
		"docs/data/sass/cross_vendor_baremetal_isa.jsonl":     len(c.CrossVendor),
	}
	for _, entry := range c.Manifest.Files {
		baseName := filepath.Base(entry.File)
		raw, ok := c.RawFiles[baseName]
		if !ok {
			add("manifest.missing_file", entry.File)
			continue
		}
		norm := bytes.ReplaceAll(raw, []byte("\r\n"), []byte("\n"))
		if len(norm) != entry.Bytes {
			add("manifest.byte_mismatch", fmt.Sprintf("%s: got %d, want %d", baseName, len(norm), entry.Bytes))
		}
		sum := sha256.Sum256(norm)
		if got := hex.EncodeToString(sum[:]); got != entry.SHA256 {
			add("manifest.sha256_mismatch", fmt.Sprintf("%s: got %s, want %s", baseName, got, entry.SHA256))
		}
		if countsByFile[entry.File] != entry.RecordCount {
			add("manifest.count_mismatch", fmt.Sprintf("%s: got %d, want %d", baseName, countsByFile[entry.File], entry.RecordCount))
		}
	}

	seenIDs := map[string]string{}
	checkRecord := func(file, id, schema, wantSchema, prov, src string) {
		if id == "" {
			add("record.empty_id", file)
			return
		}
		if prev, dup := seenIDs[id]; dup {
			add("record.duplicate_id", fmt.Sprintf("%s duplicated in %s and %s", id, prev, file))
		}
		seenIDs[id] = file
		if schema != wantSchema {
			add("record.schema", fmt.Sprintf("%s id=%s got %q, want %q", file, id, schema, wantSchema))
		}
		if !allowedProv[prov] {
			add("record.provenance", fmt.Sprintf("%s id=%s invalid provenance_tag %q", file, id, prov))
		}
		if strings.TrimSpace(src) == "" {
			add("record.source_ref", fmt.Sprintf("%s id=%s empty source_ref", file, id))
		}
	}

	for _, k := range c.Kernels {
		checkRecord("fak_kernel_sass_corpus.jsonl", k.ID, k.Schema, KernelSchema, k.ProvenanceTag, k.SourceRef)
		if len(allowedStatus) > 0 && !allowedStatus[k.SASSDisasmStatus] {
			add("kernel.disasm_status", fmt.Sprintf("id=%s invalid sass_disasm_status %q", k.ID, k.SASSDisasmStatus))
		}
		if k.CaptureTicket != "" && len(allowedQueues) > 0 && !allowedQueues[k.CaptureTicket] {
			add("kernel.capture_queue", fmt.Sprintf("id=%s unknown capture_ticket %q", k.ID, k.CaptureTicket))
		}
	}
	for _, cl := range c.Climbs {
		checkRecord("fak_climb_pairs.jsonl", cl.ID, cl.Schema, ClimbPairSchema, cl.ProvenanceTag, cl.SourceRef)
	}
	for _, lw := range c.Lowering {
		checkRecord("ptx_cuda_to_sass_lowering.jsonl", lw.ID, lw.Schema, LoweringSchema, lw.ProvenanceTag, lw.SourceRef)
	}
	for _, m := range c.Microarch {
		checkRecord("nvidia_microarch_and_cubin_abi.jsonl", m.ID, m.Schema, MicroarchSchema, m.ProvenanceTag, m.SourceRef)
		if m.CaptureTicket != "" && len(allowedQueues) > 0 && !allowedQueues[m.CaptureTicket] {
			add("microarch.capture_queue", fmt.Sprintf("id=%s unknown capture_ticket %q", m.ID, m.CaptureTicket))
		}
	}
	for _, xv := range c.CrossVendor {
		checkRecord("cross_vendor_baremetal_isa.jsonl", xv.ID, xv.Schema, CrossVendorSchema, xv.ProvenanceTag, xv.SourceRef)
		if xv.CaptureTicket != "" && len(allowedQueues) > 0 && !allowedQueues[xv.CaptureTicket] {
			add("cross_vendor.capture_queue", fmt.Sprintf("id=%s unknown capture_ticket %q", xv.ID, xv.CaptureTicket))
		}
	}

	issues = append(issues, validateMicroarchInvariants(c.Microarch)...)
	return issues
}

func validateMicroarchInvariants(rows []MicroarchRecord) []ValidationIssue {
	var issues []ValidationIssue
	ctrlCovered := make([]int, 23)
	minimalSections := 0
	requiredEiattr := map[int]bool{0x0a: false, 0x17: false, 0x2f: false}
	hasCBank0x380 := false

	primaryCtrl := map[string]bool{
		"microarch:ctrl:ctrl_delay": true, "microarch:ctrl:ctrl_yield_b109": true,
		"microarch:ctrl:ctrl_out_slot": true, "microarch:ctrl:ctrl_in_slot": true,
		"microarch:ctrl:ctrl_wait_mask": true, "microarch:ctrl:ctrl_reuse_flags": true,
		"microarch:ctrl:ctrl_reserved_tail": true,
	}

	for _, m := range rows {
		if primaryCtrl[m.ID] {
			lo, hi := int(m.NumericFields["bit_low"]), int(m.NumericFields["bit_high"])
			if lo < 105 || hi > 127 || hi < lo {
				issues = append(issues, ValidationIssue{Rule: "ctrl.range", Detail: fmt.Sprintf("%s [%d..%d]", m.ID, lo, hi)})
				continue
			}
			for b := lo; b <= hi; b++ {
				ctrlCovered[b-105]++
			}
		}
		if m.RecordType == "cubin_elf_section" && m.StringFields["role"] == "minimal_8_section_required" {
			minimalSections++
		}
		if m.RecordType == "cubin_eiattr_opcode" {
			code := int(m.NumericFields["opcode_dec"])
			if _, ok := requiredEiattr[code]; ok {
				requiredEiattr[code] = true
			}
		}
		if m.RecordType == "cbank0_abi_slot" && int(m.NumericFields["offset_bytes"]) == 0x380 {
			hasCBank0x380 = true
		}
	}

	for i, c := range ctrlCovered {
		if c != 1 {
			issues = append(issues, ValidationIssue{Rule: "ctrl.partition_105_127", Detail: fmt.Sprintf("bit %d coverage=%d, want 1", 105+i, c)})
		}
	}
	if minimalSections != 8 {
		issues = append(issues, ValidationIssue{Rule: "cubin.minimal_8_sections", Detail: fmt.Sprintf("count=%d, want 8", minimalSections)})
	}
	for op, seen := range requiredEiattr {
		if !seen {
			issues = append(issues, ValidationIssue{Rule: "cubin.eiattr_required", Detail: fmt.Sprintf("missing opcode 0x%02x", op)})
		}
	}
	if !hasCBank0x380 {
		issues = append(issues, ValidationIssue{Rule: "cubin.cbank0_380", Detail: "missing c[0x0][0x380] parameter bank slot"})
	}
	return issues
}
