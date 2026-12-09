package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/interspersedflags"
	"github.com/anthony-chaudhary/fak/internal/mddoc"
)

const defaultCtxSliceMaxLines = 150

func cmdCtx(args []string) {
	os.Exit(runCtx(os.Stdout, os.Stderr, args))
}

func runCtx(stdout, stderr io.Writer, args []string) int {
	if len(args) == 0 {
		printCtxUsage(stderr)
		return 2
	}
	switch args[0] {
	case "slice":
		return runCtxSlice(stdout, stderr, args[1:])
	case "-h", "--help", "help":
		printCtxUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "fak ctx: unknown subcommand %q (want slice)\n", args[0])
		return 2
	}
}

func printCtxUsage(w io.Writer) {
	fmt.Fprintln(w, "usage: fak ctx slice --file <path> --symbol <name> [--max-lines 150]")
}

func runCtxSlice(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("ctx slice", flag.ContinueOnError)
	fs.SetOutput(stderr)
	filePath := fs.String("file", "", "Go source file path")
	symbol := fs.String("symbol", "", "Go function or method symbol name (e.g. Run, Service.Run, (*Service).Run)")
	maxLines := fs.Int("max-lines", defaultCtxSliceMaxLines, "maximum number of output lines")
	if _, err := interspersedflags.Parse(fs, args); err != nil {
		return 2
	}
	if strings.TrimSpace(*filePath) == "" {
		fmt.Fprintln(stderr, "fak ctx slice: --file is required")
		return 2
	}
	if strings.TrimSpace(*symbol) == "" {
		fmt.Fprintln(stderr, "fak ctx slice: --symbol is required")
		return 2
	}
	if *maxLines <= 0 {
		fmt.Fprintln(stderr, "fak ctx slice: --max-lines must be positive")
		return 2
	}

	src, err := os.ReadFile(*filePath)
	if err != nil {
		fmt.Fprintf(stderr, "fak ctx slice: read %s: %v\n", *filePath, err)
		return 1
	}

	var out []byte
	ext := filepath.Ext(*filePath)
	if strings.EqualFold(ext, ".md") || strings.EqualFold(ext, ".markdown") {
		slice, sliceErr := mddoc.ExtractSection(src, *symbol, true)
		if sliceErr != nil {
			fmt.Fprintf(stderr, "fak ctx slice: %v\n", sliceErr)
			return 1
		}
		content := slice.Content
		if content != "" && !strings.HasSuffix(content, "\n") {
			content += "\n"
		}
		out = []byte(content)
	} else {
		out, err = ctxmmu.SliceGoSymbol(src, *symbol)
		if err != nil {
			fmt.Fprintf(stderr, "fak ctx slice: %v\n", err)
			return 1
		}
	}

	bounded := boundSliceLines(string(out), *maxLines)
	_, _ = io.WriteString(stdout, bounded)
	return 0
}

func boundSliceLines(s string, maxLines int) string {
	if maxLines <= 0 {
		return s
	}
	trimmed := strings.TrimRight(s, "\n")
	if trimmed == "" {
		return s
	}
	lines := strings.Split(trimmed, "\n")
	if len(lines) <= maxLines {
		return s
	}
	if maxLines == 1 {
		return fmt.Sprintf("// ... (truncated to %d lines)\n", maxLines)
	}
	lines = append(lines[:maxLines-1], fmt.Sprintf("// ... (truncated to %d lines)", maxLines))
	return strings.Join(lines, "\n") + "\n"
}
