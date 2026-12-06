package devcmd

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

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
	cubin := fs.String("cubin", "", "path to cubin or archive to audit")
	arch := fs.String("arch", "", "target CUDA architecture (e.g. sm_120)")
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
	if *cubin == "" && *arch == "" {
		fmt.Fprintln(stderr, "usage: fak-dev sass-audit [--ptxas-log PATH | --cubin PATH | --check-tools] [--arch SM] [--json]")
		return 2
	}
	res := sassStubResult{Command: "sass-audit", Arch: *arch, Status: "stub_dispatch", Ticket: "TICKET-05"}
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(res)
		return 0
	}
	fmt.Fprintf(stdout, "fak-dev sass-audit: %s (%s)\n", res.Status, res.Ticket)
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
