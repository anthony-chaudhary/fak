package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/interspersedflags"
	"github.com/anthony-chaudhary/fak/internal/mddoc"
)

func cmdDoc(args []string) {
	os.Exit(runDocCmd(os.Stdout, os.Stderr, os.Stdin, args))
}

func runDocCmd(stdout, stderr io.Writer, stdin io.Reader, args []string) int {
	if len(args) == 0 {
		printDocUsage(stderr)
		return 2
	}
	switch args[0] {
	case "outline":
		return runDocOutline(stdout, stderr, args[1:])
	case "read":
		return runDocRead(stdout, stderr, args[1:])
	case "edit":
		return runDocEdit(stdout, stderr, stdin, args[1:])
	case "check":
		return runDocCheck(stdout, stderr, args[1:])
	case "-h", "--help", "help":
		printDocUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "fak doc: unknown subcommand %q (want outline|read|edit|check)\n", args[0])
		return 2
	}
}

func printDocUsage(w io.Writer) {
	fmt.Fprintln(w, "usage: fak doc <outline|read|edit|check> [flags] <file>...")
}

func writeDocJSON(w io.Writer, v any) int {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		return 1
	}
	return 0
}

func runDocOutline(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("doc outline", flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "emit JSON output")
	pos, err := interspersedflags.Parse(fs, args)
	if err != nil {
		return 2
	}
	if len(pos) != 1 {
		fmt.Fprintln(stderr, "fak doc outline: exactly one <file> argument is required")
		return 2
	}
	src, err := os.ReadFile(pos[0])
	if err != nil {
		fmt.Fprintf(stderr, "fak doc outline: read %s: %v\n", pos[0], err)
		return 1
	}
	sections := mddoc.ParseOutline(src)
	if *asJSON {
		if sections == nil {
			sections = []mddoc.Section{}
		}
		return writeDocJSON(stdout, sections)
	}
	_, _ = io.WriteString(stdout, mddoc.FormatOutline(sections, len(src)))
	return 0
}

func runDocRead(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("doc read", flag.ContinueOnError)
	fs.SetOutput(stderr)
	section := fs.String("section", "", "section index, path, title, slug, or substring")
	lineNumbers := fs.Bool("line-numbers", false, "prefix each line with L<n>:")
	maxLines := fs.Int("max-lines", 0, "maximum number of output lines (0 = unlimited)")
	asJSON := fs.Bool("json", false, "emit JSON output")
	pos, err := interspersedflags.Parse(fs, args)
	if err != nil {
		return 2
	}
	if len(pos) != 1 {
		fmt.Fprintln(stderr, "fak doc read: exactly one <file> argument is required")
		return 2
	}
	if strings.TrimSpace(*section) == "" {
		fmt.Fprintln(stderr, "fak doc read: --section is required")
		return 2
	}
	if *maxLines < 0 {
		fmt.Fprintln(stderr, "fak doc read: --max-lines must be non-negative")
		return 2
	}
	src, err := os.ReadFile(pos[0])
	if err != nil {
		fmt.Fprintf(stderr, "fak doc read: read %s: %v\n", pos[0], err)
		return 1
	}
	slice, err := mddoc.ExtractSection(src, *section, *lineNumbers)
	if err != nil {
		fmt.Fprintf(stderr, "fak doc read: %v\n", err)
		return 1
	}
	if *maxLines > 0 {
		slice.Content = strings.TrimRight(boundSliceLines(slice.Content, *maxLines), "\n")
	}
	if *asJSON {
		return writeDocJSON(stdout, slice)
	}
	if slice.Content != "" {
		fmt.Fprintln(stdout, slice.Content)
	}
	return 0
}

func runDocEdit(stdout, stderr io.Writer, stdin io.Reader, args []string) int {
	fs := flag.NewFlagSet("doc edit", flag.ContinueOnError)
	fs.SetOutput(stderr)
	section := fs.String("section", "", "section index, path, title, slug, or substring")
	op := fs.String("op", string(mddoc.OpReplace), "edit op: replace|replace_body|append|prepend|insert_after|delete")
	textFlag := fs.String("text", "", "replacement/inserted markdown text")
	textFile := fs.String("text-file", "", "path to file containing replacement/inserted text")
	useStdin := fs.Bool("stdin", false, "read replacement/inserted text from stdin")
	dryRun := fs.Bool("dry-run", false, "preview edit and lint warnings without writing")
	asJSON := fs.Bool("json", false, "emit JSON output")
	pos, err := interspersedflags.Parse(fs, args)
	if err != nil {
		return 2
	}
	if len(pos) != 1 {
		fmt.Fprintln(stderr, "fak doc edit: exactly one <file> argument is required")
		return 2
	}
	if strings.TrimSpace(*section) == "" {
		fmt.Fprintln(stderr, "fak doc edit: --section is required")
		return 2
	}

	textSet := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "text" {
			textSet = true
		}
	})
	sources := 0
	if textSet {
		sources++
	}
	if *textFile != "" {
		sources++
	}
	if *useStdin {
		sources++
	}
	if sources > 1 {
		fmt.Fprintln(stderr, "fak doc edit: specify at most one of --text, --text-file, or --stdin")
		return 2
	}

	editOp := mddoc.EditOp(strings.TrimSpace(*op))
	if editOp != mddoc.OpDelete && sources == 0 {
		fmt.Fprintln(stderr, "fak doc edit: one of --text, --text-file, or --stdin is required")
		return 2
	}

	content := *textFlag
	if *textFile != "" {
		raw, err := os.ReadFile(*textFile)
		if err != nil {
			fmt.Fprintf(stderr, "fak doc edit: read %s: %v\n", *textFile, err)
			return 1
		}
		content = string(raw)
	} else if *useStdin {
		raw, err := io.ReadAll(stdin)
		if err != nil {
			fmt.Fprintf(stderr, "fak doc edit: read stdin: %v\n", err)
			return 1
		}
		content = string(raw)
	}

	filePath := pos[0]
	src, err := os.ReadFile(filePath)
	if err != nil {
		fmt.Fprintf(stderr, "fak doc edit: read %s: %v\n", filePath, err)
		return 1
	}

	updated, sec, err := mddoc.ApplySectionEdit(src, *section, editOp, content)
	if err != nil {
		fmt.Fprintf(stderr, "fak doc edit: %v\n", err)
		return 1
	}

	root, rel := docLintRootAndRel(filePath, "")
	warnings := mddoc.LintMarkdown(rel, updated, root)
	if warnings == nil {
		warnings = []string{}
	}

	if !*dryRun {
		mode := os.FileMode(0o644)
		if info, statErr := os.Stat(filePath); statErr == nil {
			mode = info.Mode().Perm()
		}
		if err := writeFileAtomic(filePath, updated, mode); err != nil {
			fmt.Fprintf(stderr, "fak doc edit: write %s: %v\n", filePath, err)
			return 1
		}
	}

	if *asJSON {
		return writeDocJSON(stdout, struct {
			File        string        `json:"file"`
			Op          mddoc.EditOp  `json:"op"`
			Section     mddoc.Section `json:"section"`
			DryRun      bool          `json:"dry_run"`
			BytesBefore int           `json:"bytes_before"`
			BytesAfter  int           `json:"bytes_after"`
			Warnings    []string      `json:"warnings"`
		}{
			File:        filePath,
			Op:          editOp,
			Section:     sec,
			DryRun:      *dryRun,
			BytesBefore: len(src),
			BytesAfter:  len(updated),
			Warnings:    warnings,
		})
	}

	tag := ""
	if *dryRun {
		tag = " (dry-run)"
	}
	fmt.Fprintf(stdout, "%s: %s [%d] %s (L%d-L%d, %d -> %d bytes)%s\n",
		filePath, editOp, sec.Index, sec.Path, sec.StartLine, sec.EndLine, len(src), len(updated), tag)
	for _, w := range warnings {
		fmt.Fprintf(stdout, "warning: %s\n", w)
	}
	return 0
}

func runDocCheck(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("doc check", flag.ContinueOnError)
	fs.SetOutput(stderr)
	workspace := fs.String("workspace", "", "workspace root for resolving relative links")
	asJSON := fs.Bool("json", false, "emit JSON output")
	pos, err := interspersedflags.Parse(fs, args)
	if err != nil {
		return 2
	}
	if len(pos) == 0 {
		fmt.Fprintln(stderr, "fak doc check: at least one <file> argument is required")
		return 2
	}

	allWarnings := make([]string, 0)
	for _, filePath := range pos {
		src, err := os.ReadFile(filePath)
		if err != nil {
			fmt.Fprintf(stderr, "fak doc check: read %s: %v\n", filePath, err)
			return 1
		}
		root, rel := docLintRootAndRel(filePath, *workspace)
		warnings := mddoc.LintMarkdown(rel, src, root)
		allWarnings = append(allWarnings, warnings...)
	}

	ok := len(allWarnings) == 0
	if *asJSON {
		code := writeDocJSON(stdout, struct {
			Files    int      `json:"files"`
			OK       bool     `json:"ok"`
			Warnings []string `json:"warnings"`
		}{
			Files:    len(pos),
			OK:       ok,
			Warnings: allWarnings,
		})
		if code != 0 {
			return code
		}
		if !ok {
			return 1
		}
		return 0
	}

	if ok {
		fmt.Fprintf(stdout, "ok: %d file(s) checked, 0 warnings\n", len(pos))
		return 0
	}
	for _, w := range allWarnings {
		fmt.Fprintln(stdout, w)
	}
	return 1
}

func docLintRootAndRel(filePath, workspace string) (string, string) {
	absFile, err := filepath.Abs(filePath)
	if err != nil {
		absFile = filePath
	}
	if workspace != "" {
		absRoot, err := filepath.Abs(workspace)
		if err != nil {
			absRoot = workspace
		}
		if rel, err := filepath.Rel(absRoot, absFile); err == nil && !strings.HasPrefix(rel, "..") {
			return absRoot, filepath.ToSlash(rel)
		}
		return absRoot, filepath.ToSlash(filePath)
	}
	return filepath.Dir(absFile), filepath.Base(absFile)
}
