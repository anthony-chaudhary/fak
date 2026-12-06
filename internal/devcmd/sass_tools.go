package devcmd

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/sassaudit"
	"github.com/anthony-chaudhary/fak/internal/computebuild"
)

type sassToolCheckResult struct {
	Command string            `json:"command"`
	Tools   map[string]string `json:"tools"`
	Missing []string          `json:"missing,omitempty"`
}

type sassStubResult struct {
	Command string `json:"command"`
	Arch    string `json:"arch,omitempty"`
	Status  string `json:"status"`
	Ticket  string `json:"ticket"`
}

var sassDiscoverToolchain = computebuild.DiscoverToolchain
var sassAuditDisassemble = disassembleSASSBinary

func findCUDATool(name string) (string, bool) {
	tc, err := sassDiscoverToolchain()
	if err == nil && tc != nil {
		if p, toolErr := computebuild.CUDAToolkitTool(tc, name); toolErr == nil {
			return p, true
		}
	}
	if p, err := exec.LookPath(name); err == nil {
		return p, true
	}
	return "", false
}

func disassembleSASSBinary(path, arch string) (string, error) {
	target := strings.TrimSpace(path)
	if target == "" {
		return "", errors.New("empty binary path")
	}
	if bin, ok := findCUDATool("cuobjdump"); ok {
		args := make([]string, 0, 4)
		if a := strings.TrimSpace(arch); a != "" {
			args = append(args, "-arch", a)
		}
		args = append(args, "--dump-sass", target)
		out, runErr := exec.Command(bin, args...).CombinedOutput()
		if runErr != nil {
			return "", fmt.Errorf("cuobjdump %s: %w: %s", target, runErr, strings.TrimSpace(string(out)))
		}
		return string(out), nil
	}
	if bin, ok := findCUDATool("nvdisasm"); ok {
		out, runErr := exec.Command(bin, target).CombinedOutput()
		if runErr != nil {
			return "", fmt.Errorf("nvdisasm %s: %w: %s", target, runErr, strings.TrimSpace(string(out)))
		}
		return string(out), nil
	}
	return "", errors.New("neither cuobjdump nor nvdisasm found")
}

func buildBaselineMap(kernels []sassaudit.KernelDisasm) map[string]sassaudit.KernelBaseline {
	baselines := make(map[string]sassaudit.KernelBaseline, len(kernels))
	for _, k := range kernels {
		regs := k.RegCount
		if regs <= 0 {
			regs = sassaudit.EstimateRegCount(k.Instructions)
		}
		baselines[k.Name] = sassaudit.KernelBaseline{
			Kernel:        k.Name,
			MaxRegs:       regs,
			MaxInsns:      len(k.Instructions),
			MaxLocalBytes: k.LocalSizeBytes,
		}
	}
	return baselines
}

func parseHotKernelManifest(raw []byte) ([]string, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" {
		return nil, nil
	}
	if strings.HasPrefix(trimmed, "[") {
		var list []string
		if err := json.Unmarshal([]byte(trimmed), &list); err != nil {
			return nil, err
		}
		return list, nil
	}
	var list []string
	for _, line := range strings.Split(strings.ReplaceAll(trimmed, "\r\n", "\n"), "\n") {
		s := strings.TrimSpace(line)
		if s == "" || strings.HasPrefix(s, "#") {
			continue
		}
		list = append(list, s)
	}
	return list, nil
}

func runSASSToolCheck(stdout, stderr io.Writer, cmdName string, asJSON bool, tools ...string) int {
	tc, err := sassDiscoverToolchain()
	if err != nil {
		tc = &computebuild.Toolchain{}
	}
	res := sassToolCheckResult{
		Command: cmdName,
		Tools:   make(map[string]string, len(tools)),
	}
	for _, name := range tools {
		path, toolErr := computebuild.CUDAToolkitTool(tc, name)
		if toolErr != nil {
			res.Missing = append(res.Missing, name)
			continue
		}
		res.Tools[name] = path
	}
	if asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(res)
	} else {
		for _, name := range tools {
			if p, ok := res.Tools[name]; ok {
				fmt.Fprintf(stdout, "%s: %s\n", name, p)
			} else {
				fmt.Fprintf(stdout, "%s: missing\n", name)
			}
		}
	}
	if len(res.Missing) > 0 {
		fmt.Fprintf(stderr, "fak-dev %s: missing CUDA toolkit tools: %v\n", cmdName, res.Missing)
		return 1
	}
	return 0
}

func RunSASSAudit(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak-dev sass-audit", flag.ContinueOnError)
	fs.SetOutput(stderr)
	ptxasLog := fs.String("ptxas-log", "", "path to ptxas -v diagnostic log to parse")
	disasmPath := fs.String("disasm", "", "path to nvdisasm/cuobjdump disassembly file")
	cubin := fs.String("cubin", "", "path to cubin or archive to audit")
	archivePath := fs.String("archive", "", "path to compiled cubin archive (e.g. libfakcuda.a)")
	arch := fs.String("arch", "", "target CUDA architecture (e.g. sm_120)")
	baselinePath := fs.String("baseline", "", "path to JSON baseline register/instruction budget file")
	writeBaselinePath := fs.String("write-baseline", "", "write current kernel budgets as baseline JSON")
	corpusBaselines := fs.Bool("corpus-baselines", false, "load kernel baselines from embedded SASS corpus")
	waiversPath := fs.String("waivers", "", "path to JSON array of per-kernel waivers")
	hotKernelsPath := fs.String("hot-kernels", "", "path to newline-delimited or JSON array hot-kernel manifest")
	maxRegs := fs.Int("max-regs", 0, "maximum registers per audited kernel (0 disables)")
	maxInsts := fs.Int("max-insts", 0, "maximum instructions per audited kernel (0 disables)")
	maxRegDelta := fs.Int("max-reg-delta", 0, "allowed register increase above baseline")
	maxInstDelta := fs.Int("max-inst-delta", 0, "allowed instruction increase above baseline")
	strict := fs.Bool("strict", false, "fail on advisory warnings (e.g. NARROW_LDG_ADVISORY)")
	checkFoldAll := fs.Bool("check-fold-all", false, "check all kernels for ptxas constant folding")
	minFoldInsns := fs.Int("min-fold-insns", 0, "minimum instruction count before fold warning (0 uses default)")
	checkTools := fs.Bool("check-tools", false, "verify cuobjdump, nvdisasm, and ptxas beside selected nvcc")
	asJSON := fs.Bool("json", false, "emit JSON output")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *checkTools {
		return runSASSToolCheck(stdout, stderr, "sass-audit", *asJSON, "cuobjdump", "nvdisasm", "ptxas")
	}
	if *ptxasLog != "" {
		f, err := os.Open(*ptxasLog)
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: %v\n", err)
			return 1
		}
		defer f.Close()
		report, err := computebuild.ParsePTXASLog(f)
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: %v\n", err)
			return 1
		}
		if *asJSON {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			_ = enc.Encode(report)
			return 0
		}
		fmt.Fprintf(stdout, "entries=%d archs=%v incomplete=%d unparsed=%d\n",
			report.Counts.Entries, report.ArchsSeen, report.Counts.Incomplete, report.Counts.UnparsedClauses)
		return 0
	}

	inputCount := 0
	if *disasmPath != "" {
		inputCount++
	}
	if *cubin != "" {
		inputCount++
	}
	if *archivePath != "" {
		inputCount++
	}
	if fs.NArg() != 0 || inputCount != 1 {
		fmt.Fprintln(stderr, "usage: fak-dev sass-audit (--disasm FILE | --cubin PATH | --archive LIB | --ptxas-log PATH | --check-tools) [--arch SM] [--baseline FILE] [--write-baseline FILE] [--corpus-baselines] [--waivers FILE] [--hot-kernels FILE] [--max-regs N] [--max-insts N] [--max-reg-delta N] [--max-inst-delta N] [--strict] [--json]")
		return 2
	}

	var disasmText string
	if *disasmPath != "" {
		raw, err := os.ReadFile(*disasmPath)
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: read disasm: %v\n", err)
			return 2
		}
		disasmText = string(raw)
	} else {
		binaryPath := *cubin
		if binaryPath == "" {
			binaryPath = *archivePath
		}
		var err error
		disasmText, err = sassAuditDisassemble(binaryPath, *arch)
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: disassemble: %v\n", err)
			return 2
		}
	}

	kernels, err := sassaudit.ParseDisasm(disasmText)
	if err != nil {
		fmt.Fprintf(stderr, "fak-dev sass-audit: parse disasm: %v\n", err)
		return 2
	}

	if *writeBaselinePath != "" {
		raw, err := json.MarshalIndent(buildBaselineMap(kernels), "", "  ")
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: marshal baseline: %v\n", err)
			return 2
		}
		if err := os.WriteFile(*writeBaselinePath, append(raw, '\n'), 0o644); err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: write baseline: %v\n", err)
			return 2
		}
	}

	cfg := sassaudit.AuditConfig{
		DefaultRegBudget:   *maxRegs,
		DefaultInsnBudget:  *maxInsts,
		MinVerifySASSInsns: *minFoldInsns,
		CheckFoldAll:       *checkFoldAll,
		FailOnWarning:      *strict,
	}

	if *corpusBaselines {
		loaded, err := sassaudit.BaselinesFromEmbeddedCorpus(*arch)
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: load corpus baselines: %v\n", err)
			return 2
		}
		cfg.Baselines = loaded
	}

	if *baselinePath != "" {
		raw, err := os.ReadFile(*baselinePath)
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: read baseline: %v\n", err)
			return 2
		}
		var baseline map[string]sassaudit.KernelBaseline
		if err := json.Unmarshal(raw, &baseline); err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: parse baseline: %v\n", err)
			return 2
		}
		if cfg.Baselines == nil {
			cfg.Baselines = baseline
		} else {
			for k, v := range baseline {
				cfg.Baselines[k] = v
			}
		}
	}

	if (*maxRegDelta != 0 || *maxInstDelta != 0) && len(cfg.Baselines) > 0 {
		for k, b := range cfg.Baselines {
			if *maxRegDelta != 0 && b.MaxRegs > 0 {
				b.MaxRegs += *maxRegDelta
			}
			if *maxInstDelta != 0 && b.MaxInsns > 0 {
				b.MaxInsns += *maxInstDelta
			}
			cfg.Baselines[k] = b
		}
	}

	if *waiversPath != "" {
		raw, err := os.ReadFile(*waiversPath)
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: read waivers: %v\n", err)
			return 2
		}
		var waivers []sassaudit.Waiver
		if err := json.Unmarshal(raw, &waivers); err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: parse waivers: %v\n", err)
			return 2
		}
		cfg.Waivers = waivers
	}

	if *hotKernelsPath != "" {
		raw, err := os.ReadFile(*hotKernelsPath)
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: read hot-kernels: %v\n", err)
			return 2
		}
		hot, err := parseHotKernelManifest(raw)
		if err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: parse hot-kernels: %v\n", err)
			return 2
		}
		cfg.HotKernels = hot
	}

	rep := sassaudit.AuditKernels(kernels, cfg)
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			fmt.Fprintf(stderr, "fak-dev sass-audit: encode json: %v\n", err)
			return 2
		}
	} else {
		_, _ = io.WriteString(stdout, rep.FormatText())
	}

	if !rep.Passed {
		return 1
	}
	return 0
}

func RunSASSGenTables(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak-dev sass-gen-tables", flag.ContinueOnError)
	fs.SetOutput(stderr)
	arch := fs.String("arch", "", "target CUDA architecture (e.g. sm_100, sm_120)")
	outDir := fs.String("out", "", "output directory for generated SASS tables")
	checkTools := fs.Bool("check-tools", false, "verify nvdisasm, ptxas, and cuobjdump beside selected nvcc")
	asJSON := fs.Bool("json", false, "emit JSON output")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *checkTools {
		return runSASSToolCheck(stdout, stderr, "sass-gen-tables", *asJSON, "nvdisasm", "ptxas", "cuobjdump")
	}
	if *arch == "" && *outDir == "" {
		fmt.Fprintln(stderr, "usage: fak-dev sass-gen-tables [--arch SM] [--out DIR] [--check-tools] [--json]")
		return 2
	}
	res := sassStubResult{Command: "sass-gen-tables", Arch: *arch, Status: "stub_dispatch", Ticket: "TICKET-10"}
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(res)
		return 0
	}
	fmt.Fprintf(stdout, "fak-dev sass-gen-tables: %s (%s)\n", res.Status, res.Ticket)
	return 0
}

func RunSASSProbe(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak-dev sass-probe", flag.ContinueOnError)
	fs.SetOutput(stderr)
	arch := fs.String("arch", "", "target CUDA architecture (e.g. sm_100, sm_120)")
	checkTools := fs.Bool("check-tools", false, "verify cuobjdump, nvdisasm, and ptxas beside selected nvcc")
	asJSON := fs.Bool("json", false, "emit JSON output")
	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *checkTools {
		return runSASSToolCheck(stdout, stderr, "sass-probe", *asJSON, "cuobjdump", "nvdisasm", "ptxas")
	}
	if *arch == "" {
		fmt.Fprintln(stderr, "usage: fak-dev sass-probe [--arch SM] [--check-tools] [--json]")
		return 2
	}
	res := sassStubResult{Command: "sass-probe", Arch: *arch, Status: "stub_dispatch", Ticket: "TICKET-03"}
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(res)
		return 0
	}
	fmt.Fprintf(stdout, "fak-dev sass-probe: %s (%s)\n", res.Status, res.Ticket)
	return 0
}
