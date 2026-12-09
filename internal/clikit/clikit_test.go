package clikit

import (
	"bytes"
	"errors"
	"flag"
	"io"
	"strings"
	"testing"
)

func TestDispatchRoutingAndHelp(t *testing.T) {
	subs := []Subcommand{
		{
			Name:    "zebra",
			Summary: "run zebra",
			Run: func(stdout, stderr io.Writer, args []string) int {
				fs := NewFlagSet("zebra", stderr)
				verbose := fs.Bool("v", false, "verbose")
				if err := fs.Parse(args); err != nil {
					if errors.Is(err, flag.ErrHelp) {
						return 0
					}
					return 2
				}
				if *verbose {
					_, _ = io.WriteString(stdout, "zebra:v\n")
				} else {
					_, _ = io.WriteString(stdout, "zebra\n")
				}
				return 0
			},
		},
		{
			Name:    "alpha",
			Summary: "run alpha",
			Run: func(stdout, stderr io.Writer, args []string) int {
				_, _ = io.WriteString(stdout, strings.Join(args, ","))
				return 3
			},
		},
	}

	t.Run("no-args", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if code := Dispatch(&out, &errBuf, "fak-tool", nil, subs); code != 2 {
			t.Fatalf("code=%d want 2", code)
		}
		if out.Len() != 0 || !strings.Contains(errBuf.String(), "usage: fak-tool <subcommand> [args]") {
			t.Fatalf("out=%q err=%q", out.String(), errBuf.String())
		}
	})

	for _, flagArg := range []string{"-h", "--help", "help"} {
		t.Run("help-"+flagArg, func(t *testing.T) {
			var out, errBuf bytes.Buffer
			if code := Dispatch(&out, &errBuf, "fak-tool", []string{flagArg}, subs); code != 0 {
				t.Fatalf("code=%d want 0", code)
			}
			if errBuf.Len() != 0 {
				t.Fatalf("unexpected stderr: %q", errBuf.String())
			}
			got := out.String()
			alphaIdx := strings.Index(got, "alpha")
			zebraIdx := strings.Index(got, "zebra")
			if alphaIdx < 0 || zebraIdx < 0 || alphaIdx > zebraIdx {
				t.Fatalf("usage not sorted deterministically:\n%s", got)
			}
		})
	}

	t.Run("help-subcommand", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if code := Dispatch(&out, &errBuf, "fak-tool", []string{"help", "zebra"}, subs); code != 0 {
			t.Fatalf("code=%d want 0", code)
		}
		if !strings.Contains(errBuf.String(), "Usage of zebra:") {
			t.Fatalf("expected zebra flag help on stderr, got %q", errBuf.String())
		}
	})

	t.Run("help-unknown-subcommand", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if code := Dispatch(&out, &errBuf, "fak-tool", []string{"help", "missing"}, subs); code != 2 {
			t.Fatalf("code=%d want 2", code)
		}
		if !strings.Contains(errBuf.String(), `unknown subcommand "missing"`) {
			t.Fatalf("err=%q", errBuf.String())
		}
	})

	t.Run("unknown-subcommand", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if code := Dispatch(&out, &errBuf, "fak-tool", []string{"bogus"}, subs); code != 2 {
			t.Fatalf("code=%d want 2", code)
		}
		if !strings.Contains(errBuf.String(), `fak-tool: unknown subcommand "bogus"`) {
			t.Fatalf("err=%q", errBuf.String())
		}
	})

	t.Run("dispatch-args-and-exit-code", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if code := Dispatch(&out, &errBuf, "fak-tool", []string{"alpha", "one", "two"}, subs); code != 3 {
			t.Fatalf("code=%d want 3", code)
		}
		if out.String() != "one,two" {
			t.Fatalf("out=%q want one,two", out.String())
		}
	})

	t.Run("dispatch-flagset", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if code := Dispatch(&out, &errBuf, "fak-tool", []string{"zebra", "-v"}, subs); code != 0 {
			t.Fatalf("code=%d want 0", code)
		}
		if out.String() != "zebra:v\n" {
			t.Fatalf("out=%q", out.String())
		}
	})
}

func TestNewFlagSetUsesStderrAndContinueOnError(t *testing.T) {
	var errBuf bytes.Buffer
	fs := NewFlagSet("probe", &errBuf)
	if fs.ErrorHandling() != flag.ContinueOnError {
		t.Fatalf("error handling=%v want ContinueOnError", fs.ErrorHandling())
	}
	if err := fs.Parse([]string{"--no-such-flag"}); err == nil {
		t.Fatal("expected parse error")
	}
	if !strings.Contains(errBuf.String(), "no-such-flag") {
		t.Fatalf("stderr=%q", errBuf.String())
	}
}

func TestWriteJSONAndEmit(t *testing.T) {
	type payload struct {
		Name  string `json:"name"`
		Count int    `json:"count"`
	}
	p := payload{Name: "a&b", Count: 2}

	var out, errBuf bytes.Buffer
	if code := Emit(&out, &errBuf, "fak-tool", true, p, func(w io.Writer) {
		_, _ = io.WriteString(w, "text")
	}); code != 0 {
		t.Fatalf("code=%d stderr=%q", code, errBuf.String())
	}
	wantJSON := "{\n  \"name\": \"a&b\",\n  \"count\": 2\n}\n"
	if out.String() != wantJSON {
		t.Fatalf("json=%q want %q", out.String(), wantJSON)
	}

	out.Reset()
	errBuf.Reset()
	if code := Emit(&out, &errBuf, "fak-tool", false, p, func(w io.Writer) {
		_, _ = io.WriteString(w, "ok\n")
	}); code != 0 {
		t.Fatalf("code=%d", code)
	}
	if out.String() != "ok\n" || errBuf.Len() != 0 {
		t.Fatalf("out=%q err=%q", out.String(), errBuf.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := Emit(&out, &errBuf, "fak-tool", true, make(chan int), nil); code != 1 {
		t.Fatalf("code=%d want 1", code)
	}
	if !strings.Contains(errBuf.String(), "fak-tool: encode json:") {
		t.Fatalf("err=%q", errBuf.String())
	}

	if err := WriteJSON(nil, p); err == nil || !strings.Contains(err.Error(), "encode json:") {
		t.Fatalf("nil writer err=%v", err)
	}
}
