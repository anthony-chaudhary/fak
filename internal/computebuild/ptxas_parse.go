package computebuild

import (
	"bufio"
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
)

const ptxasMaxLineBytes = 16 << 20

type PTXASLogEntry struct {
	Mangled              string        `json:"mangled"`
	Arch                 string        `json:"arch"`
	Line                 int           `json:"line"`
	HasRegisters         bool          `json:"has_registers"`
	Registers            int           `json:"registers"`
	Barriers             int           `json:"barriers"`
	SmemBytes            int64         `json:"smem_bytes"`
	CumulativeStackBytes int64         `json:"cumulative_stack_bytes"`
	CmemBytes            map[int]int64 `json:"cmem_bytes,omitempty"`
	HasFrame             bool          `json:"has_frame"`
	StackFrameBytes      int64         `json:"stack_frame_bytes"`
	SpillStoreBytes      int64         `json:"spill_store_bytes"`
	SpillLoadBytes       int64         `json:"spill_load_bytes"`
	Unparsed             []string      `json:"unparsed,omitempty"`
}

type PTXASUnitExit struct {
	Unit string `json:"unit"`
	Exit int    `json:"exit"`
}

type PTXASLogCounts struct {
	Entries         int `json:"entries"`
	Incomplete      int `json:"incomplete"`
	UnparsedClauses int `json:"unparsed_clauses"`
	CalleeBlocks    int `json:"callee_blocks"`
	ToolErrorLines  int `json:"tool_error_lines"`
	Units           int `json:"units"`
	FailedUnits     int `json:"failed_units"`
}

type PTXASLogReport struct {
	Entries     []PTXASLogEntry `json:"entries"`
	ArchsSeen   []string        `json:"archs_seen"`
	Unattached  []string        `json:"unattached_unparsed,omitempty"`
	FailedUnits []PTXASUnitExit `json:"failed_units,omitempty"`
	Counts      PTXASLogCounts  `json:"counts"`
}

func ParsePTXASLog(r io.Reader) (PTXASLogReport, error) {
	p := ptxasLogParser{archs: map[string]bool{}}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64<<10), ptxasMaxLineBytes)
	for sc.Scan() {
		p.lineNo++
		p.line(strings.TrimRight(sc.Text(), "\r"))
	}
	if err := sc.Err(); err != nil {
		return PTXASLogReport{}, fmt.Errorf("ptxas log after line %d: %w", p.lineNo, err)
	}
	return p.finish(), nil
}

func ParsePTXASOutput(output string) []PTXASResourceStats {
	if strings.TrimSpace(output) == "" {
		return nil
	}
	report, err := ParsePTXASLog(strings.NewReader(output))
	if err != nil || len(report.Entries) == 0 {
		return nil
	}
	var results []PTXASResourceStats
	for _, e := range report.Entries {
		if !e.HasRegisters && !e.HasFrame && e.SmemBytes == 0 && e.CumulativeStackBytes == 0 && len(e.CmemBytes) == 0 {
			continue
		}
		stackFrame := int(e.StackFrameBytes)
		if !e.HasFrame && e.CumulativeStackBytes > 0 {
			stackFrame = int(e.CumulativeStackBytes)
		}
		var cmemTotal int64
		for _, v := range e.CmemBytes {
			cmemTotal += v
		}
		results = append(results, PTXASResourceStats{
			KernelName:         e.Mangled,
			Arch:               e.Arch,
			RegistersPerThread: e.Registers,
			SpillStoresBytes:   int(e.SpillStoreBytes),
			SpillLoadsBytes:    int(e.SpillLoadBytes),
			StaticSmemBytes:    int(e.SmemBytes),
			StackFrameBytes:    stackFrame,
			ConstantMemBytes:   int(cmemTotal),
		})
	}
	return results
}

type ptxasLogParser struct {
	report      PTXASLogReport
	lineNo      int
	hasCur      bool
	cur         int
	expectFrame bool
	usedSeen    bool
	archs       map[string]bool
}

func (p *ptxasLogParser) line(text string) {
	if body, ok := ptxasInfoBody(text); ok {
		p.info(body, text)
		return
	}
	if rest, ok := strings.CutPrefix(text, "##### UNIT "); ok {
		p.unit(rest, text)
		return
	}
	if strings.HasPrefix(text, "ptxas ") {
		p.report.Counts.ToolErrorLines++
		return
	}
	if strings.Contains(text, "bytes stack frame") {
		p.frame(text)
	}
}

func (p *ptxasLogParser) unit(rest, raw string) {
	fields := strings.Fields(rest)
	if len(fields) != 2 {
		p.report.Unattached = append(p.report.Unattached, raw)
		return
	}
	code, ok := strings.CutPrefix(fields[1], "exit=")
	exit, err := strconv.Atoi(code)
	if !ok || err != nil {
		p.report.Unattached = append(p.report.Unattached, raw)
		return
	}
	p.report.Counts.Units++
	if exit != 0 {
		p.report.FailedUnits = append(p.report.FailedUnits, PTXASUnitExit{Unit: fields[0], Exit: exit})
		p.report.Counts.FailedUnits++
	}
}

func ptxasInfoBody(text string) (string, bool) {
	rest, ok := strings.CutPrefix(text, "ptxas info")
	if !ok {
		return "", false
	}
	_, body, found := strings.Cut(rest, ": ")
	if !found {
		return "", true
	}
	return strings.TrimSpace(body), true
}

func (p *ptxasLogParser) info(body, raw string) {
	switch {
	case strings.HasPrefix(body, "Compiling entry function "):
		p.compiling(strings.TrimPrefix(body, "Compiling entry function "), raw)
	case strings.HasPrefix(body, "Function properties for "):
		p.properties(strings.TrimPrefix(body, "Function properties for "))
	case strings.HasPrefix(body, "Used "):
		p.used(strings.TrimPrefix(body, "Used "), raw)
	case strings.HasPrefix(body, "Compile time = "), strings.Contains(body, " bytes gmem"):
	default:
		p.unparsed(raw)
	}
}

func (p *ptxasLogParser) compiling(rest, raw string) {
	mangled, arch, ok := ptxasParseCompiling(rest)
	if !ok {
		p.hasCur = false
		p.unparsed(raw)
		return
	}
	p.report.Entries = append(p.report.Entries, PTXASLogEntry{
		Mangled: mangled, Arch: arch, Line: p.lineNo,
	})
	p.cur, p.hasCur = len(p.report.Entries)-1, true
	p.expectFrame, p.usedSeen = false, false
	p.archs[arch] = true
}

func ptxasParseCompiling(rest string) (string, string, bool) {
	rest, ok := strings.CutPrefix(rest, "'")
	if !ok {
		return "", "", false
	}
	name, after, found := strings.Cut(rest, "' for '")
	if !found || name == "" {
		return "", "", false
	}
	arch, ok := strings.CutSuffix(after, "'")
	if !ok || !strings.HasPrefix(arch, "sm_") {
		return "", "", false
	}
	return name, arch, true
}

func (p *ptxasLogParser) properties(name string) {
	if p.hasCur && name == p.report.Entries[p.cur].Mangled {
		p.expectFrame = true
		return
	}
	p.expectFrame = false
	p.report.Counts.CalleeBlocks++
}

func (p *ptxasLogParser) frame(text string) {
	if !p.expectFrame {
		return
	}
	p.expectFrame = false
	e := &p.report.Entries[p.cur]
	f, ok := ptxasParseFrame(strings.TrimSpace(text))
	if !ok {
		e.Unparsed = append(e.Unparsed, text)
		return
	}
	e.HasFrame = true
	e.StackFrameBytes, e.SpillStoreBytes, e.SpillLoadBytes = f.stack, f.store, f.load
}

type ptxasFrame struct{ stack, store, load int64 }

func ptxasParseFrame(s string) (ptxasFrame, bool) {
	parts := strings.Split(s, ", ")
	if len(parts) != 3 {
		return ptxasFrame{}, false
	}
	stack, ok1 := ptxasCountWithUnit(parts[0], " bytes stack frame")
	store, ok2 := ptxasCountWithUnit(parts[1], " bytes spill stores")
	load, ok3 := ptxasCountWithUnit(parts[2], " bytes spill loads")
	return ptxasFrame{stack, store, load}, ok1 && ok2 && ok3
}

func (p *ptxasLogParser) used(body, raw string) {
	if !p.hasCur {
		p.unparsed(raw)
		return
	}
	e := &p.report.Entries[p.cur]
	if p.usedSeen {
		e.Unparsed = append(e.Unparsed, raw)
		return
	}
	p.usedSeen = true
	seen := map[string]bool{}
	for _, clause := range strings.Split(body, ", ") {
		kind, ok := ptxasApplyUsedClause(&PTXASLogEntry{}, clause)
		if !ok || seen[kind] {
			e.Unparsed = append(e.Unparsed, clause)
			continue
		}
		seen[kind] = true
		ptxasApplyUsedClause(e, clause)
	}
}

func ptxasApplyUsedClause(e *PTXASLogEntry, clause string) (string, bool) {
	if n, ok := ptxasCountWithUnit(clause, " registers"); ok {
		e.Registers, e.HasRegisters = int(n), true
		return "registers", true
	}
	if n, ok := ptxasCountWithUnit(clause, " register"); ok {
		e.Registers, e.HasRegisters = int(n), true
		return "registers", true
	}
	if rest, ok := strings.CutPrefix(clause, "used "); ok {
		if n, ok := ptxasCountWithUnit(rest, " barriers"); ok {
			e.Barriers = int(n)
			return "barriers", true
		}
		if n, ok := ptxasCountWithUnit(rest, " barrier"); ok {
			e.Barriers = int(n)
			return "barriers", true
		}
		return "barriers", false
	}
	if n, ok := ptxasCountWithUnit(clause, " bytes smem"); ok {
		e.SmemBytes = n
		return "smem", true
	}
	if n, ok := ptxasCountWithUnit(clause, " bytes cumulative stack size"); ok {
		e.CumulativeStackBytes = n
		return "cumulative_stack", true
	}
	if n, ok := ptxasCountWithUnit(clause, " cumulative stack size"); ok {
		e.CumulativeStackBytes = n
		return "cumulative_stack", true
	}
	return ptxasApplyCmemClause(e, clause)
}

func ptxasApplyCmemClause(e *PTXASLogEntry, clause string) (string, bool) {
	head, tail, found := strings.Cut(clause, " bytes cmem[")
	if !found {
		return "", false
	}
	bankText, ok := strings.CutSuffix(tail, "]")
	if !ok {
		return "", false
	}
	bank, okBank := ptxasParseCount(bankText)
	n, okNum := ptxasParseCount(head)
	if !okBank || !okNum {
		return "", false
	}
	if e.CmemBytes == nil {
		e.CmemBytes = map[int]int64{}
	}
	e.CmemBytes[int(bank)] = n
	return "cmem[" + bankText + "]", true
}

func ptxasCountWithUnit(s, unit string) (int64, bool) {
	num, ok := strings.CutSuffix(s, unit)
	if !ok {
		return 0, false
	}
	return ptxasParseCount(num)
}

func ptxasParseCount(s string) (int64, bool) {
	if s == "" || strings.Trim(s, "0123456789") != "" {
		return 0, false
	}
	n, err := strconv.ParseInt(s, 10, 64)
	return n, err == nil
}

func (p *ptxasLogParser) unparsed(raw string) {
	if p.hasCur {
		e := &p.report.Entries[p.cur]
		e.Unparsed = append(e.Unparsed, raw)
		return
	}
	p.report.Unattached = append(p.report.Unattached, raw)
}

func (p *ptxasLogParser) finish() PTXASLogReport {
	r := p.report
	r.Counts.Entries = len(r.Entries)
	unparsed := len(r.Unattached)
	for i := range r.Entries {
		e := &r.Entries[i]
		if !e.HasRegisters {
			r.Counts.Incomplete++
		}
		unparsed += len(e.Unparsed)
	}
	r.Counts.UnparsedClauses = unparsed
	r.ArchsSeen = make([]string, 0, len(p.archs))
	for a := range p.archs {
		r.ArchsSeen = append(r.ArchsSeen, a)
	}
	sort.Strings(r.ArchsSeen)
	return r
}
