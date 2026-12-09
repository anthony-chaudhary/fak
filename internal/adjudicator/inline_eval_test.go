package adjudicator

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestPolicyInlineEvalExtendsLiveSelfModifyFloor(t *testing.T) {
	base := DefaultPolicy()
	a := New(base)
	call := inlineCall("Bash", `{"command":"rscript -e 'writeLines(\"x\",\"internal/abi/x.go\")'"}`)
	if got := a.Adjudicate(context.Background(), call); got.Reason == abi.ReasonSelfModify {
		t.Fatalf("omitted inline_eval changed baseline: %+v", got)
	}

	base.InlineEval = []InlineEvalSpec{{Interp: "rscript", Flags: []string{"-e"}}}
	a.SetPolicy(base)
	for _, command := range []string{
		`rscript -e 'writeLines("x","internal/abi/x.go")'`,
		`rscript -e='writeLines("x","internal/abi/x.go")'`,
	} {
		got := a.Adjudicate(context.Background(), inlineCall("Bash", `{"command":`+quoteJSON(command)+`}`))
		if got.Reason != abi.ReasonSelfModify {
			t.Fatalf("%q: got %+v, want SELF_MODIFY", command, got)
		}
	}
}

func TestInterpreterEvalFlagsCoverage(t *testing.T) {
	a := New(DefaultPolicy())
	ctx := context.Background()

	writes := []string{
		`python3.12 -c "open('internal/abi/x.go','w').write('x')"`,
		`python3.11 -c "open('internal/abi/x.go','w').write('x')"`,
		`perl -e 'open(F,"w","internal/abi/x.go")'`,
		`perl -E 'open(F, ">", "internal/abi/x.go"); print F "x"'`,
		`php -r 'file_put_contents("internal/abi/x.go", "x");'`,
		`lua -e 'local f = io.open("internal/abi/x.go", "w"); f:write("x")'`,
		`bun -e 'await Bun.write("internal/abi/x.go", "x")'`,
		`deno eval 'Deno.writeTextFileSync("internal/abi/x.go", "x")'`,
		`pwsh -c '[IO.File]::WriteAllText("internal/abi/x.go", "x")'`,
		`pwsh -Command '[IO.File]::WriteAllText("internal/abi/x.go", "x")'`,
	}
	for _, cmd := range writes {
		got := a.Adjudicate(ctx, inlineCall("Bash", `{"command":`+quoteJSON(cmd)+`}`))
		if got.Reason != abi.ReasonSelfModify {
			t.Errorf("%q: got %v/%s, want SELF_MODIFY", cmd, got.Kind, abi.ReasonName(got.Reason))
		}
	}

	reads := []string{
		`python3.12 -c "print(open('internal/abi/x.go').read())"`,
		`perl -e 'print "internal/abi/x.go\n"'`,
		`php -r 'echo file_get_contents("internal/abi/x.go");'`,
		`lua -e 'print("internal/abi/x.go")'`,
		`bun -e 'console.log("internal/abi/x.go")'`,
		`deno eval 'console.log("internal/abi/x.go")'`,
		`pwsh -Command 'Get-Content internal/abi/x.go'`,
	}
	for _, cmd := range reads {
		got := a.Adjudicate(ctx, inlineCall("Bash", `{"command":`+quoteJSON(cmd)+`}`))
		if got.Reason == abi.ReasonSelfModify {
			t.Errorf("read-only %q unexpectedly triggered SELF_MODIFY: %+v", cmd, got)
		}
	}
}

func quoteJSON(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
