package clikit

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"sort"
	"strings"
)

type Subcommand struct {
	Name    string
	Summary string
	Run     func(stdout, stderr io.Writer, args []string) int
}

func Dispatch(stdout, stderr io.Writer, prog string, args []string, subs []Subcommand) int {
	if stdout == nil {
		stdout = io.Discard
	}
	if stderr == nil {
		stderr = io.Discard
	}
	if len(args) == 0 {
		writeUsage(stderr, prog, subs)
		return 2
	}
	cmd := args[0]
	if cmd == "-h" || cmd == "--help" {
		writeUsage(stdout, prog, subs)
		return 0
	}
	if cmd == "help" {
		if sub, ok := findSubcommand(subs, "help"); ok && sub.Run != nil {
			return sub.Run(stdout, stderr, args[1:])
		}
		if len(args) == 1 {
			writeUsage(stdout, prog, subs)
			return 0
		}
		if sub, ok := findSubcommand(subs, args[1]); ok && sub.Run != nil {
			return sub.Run(stdout, stderr, []string{"-h"})
		}
		fmt.Fprintf(stderr, "%s: unknown subcommand %q\n\n", prog, args[1])
		writeUsage(stderr, prog, subs)
		return 2
	}
	sub, ok := findSubcommand(subs, cmd)
	if !ok || sub.Run == nil {
		fmt.Fprintf(stderr, "%s: unknown subcommand %q\n\n", prog, cmd)
		writeUsage(stderr, prog, subs)
		return 2
	}
	return sub.Run(stdout, stderr, args[1:])
}

func findSubcommand(subs []Subcommand, name string) (Subcommand, bool) {
	for _, s := range subs {
		if s.Name == name {
			return s, true
		}
	}
	return Subcommand{}, false
}

func writeUsage(w io.Writer, prog string, subs []Subcommand) {
	sorted := make([]Subcommand, 0, len(subs))
	maxName := 0
	for _, s := range subs {
		if s.Name == "" {
			continue
		}
		sorted = append(sorted, s)
		if len(s.Name) > maxName {
			maxName = len(s.Name)
		}
	}
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].Name < sorted[j].Name
	})
	var b strings.Builder
	fmt.Fprintf(&b, "usage: %s <subcommand> [args]\n", prog)
	if len(sorted) > 0 {
		b.WriteString("\nsubcommands:\n")
		for _, s := range sorted {
			pad := strings.Repeat(" ", maxName-len(s.Name))
			if s.Summary != "" {
				fmt.Fprintf(&b, "  %s%s  %s\n", s.Name, pad, s.Summary)
			} else {
				fmt.Fprintf(&b, "  %s\n", s.Name)
			}
		}
	}
	_, _ = io.WriteString(w, b.String())
}

func NewFlagSet(name string, stderr io.Writer) *flag.FlagSet {
	if stderr == nil {
		stderr = io.Discard
	}
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	return fs
}

func WriteJSON(w io.Writer, v any) error {
	if w == nil {
		return fmt.Errorf("encode json: nil writer")
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return fmt.Errorf("encode json: %w", err)
	}
	return nil
}

func Emit(stdout, stderr io.Writer, prog string, asJSON bool, payload any, renderText func(io.Writer)) int {
	if stdout == nil {
		stdout = io.Discard
	}
	if stderr == nil {
		stderr = io.Discard
	}
	if asJSON {
		if err := WriteJSON(stdout, payload); err != nil {
			fmt.Fprintf(stderr, "%s: %v\n", prog, err)
			return 1
		}
		return 0
	}
	if renderText != nil {
		renderText(stdout)
	}
	return 0
}
