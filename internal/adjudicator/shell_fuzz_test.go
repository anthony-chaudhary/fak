package adjudicator

import "testing"

func FuzzShellASTParser(f *testing.F) {
	seeds := []string{
		"",
		"ls -la",
		"echo hello > out.txt",
		"echo hello >> append.log",
		"cat foo | tee bar.txt",
		"cp src.go dst.go",
		"mv a.go b.go",
		"rm -rf /tmp/x",
		"sed -i 's/a/b/g' file.go",
		"bash -c 'echo x > internal/abi/types.go'",
		"(echo a; cp x y) > out.txt",
		"cat <<'EOF'\n> not a redirect\nEOF\n",
		"echo foo > /dev/null 2>&1",
		"unterminated 'quote",
		"echo $(tee internal/kernel/x.go)",
	}
	for _, s := range seeds {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, cmd string) {
		if len(cmd) > 16*1024 {
			return
		}
		_, _, _ = ParseBashWriteTargets(cmd)
	})
}

func FuzzCommandSelfModify(f *testing.F) {
	seeds := []string{
		"",
		"cat internal/abi/types.go",
		"echo x > internal/abi/types.go",
		"python3.12 -c \"open('internal/abi/x.go','w').write('x')\"",
		"perl -e 'open(F,\">\",\"internal/abi/x.go\")'",
		"php -r 'file_put_contents(\"internal/abi/x.go\",\"x\");'",
		"deno eval 'Deno.writeTextFileSync(\"internal/abi/x.go\",\"x\")'",
		"pwsh -Command 'Set-Content internal/abi/x.go x'",
		"git -C internal/abi reset --hard",
		"find internal/abi -delete",
		"tar -xf a.tar -C internal/abi",
		"awk -i inplace '{print}' dos.toml",
	}
	for _, s := range seeds {
		f.Add(s)
	}
	globs := DefaultPolicy().SelfModifyGlobs
	f.Fuzz(func(t *testing.T, cmd string) {
		if len(cmd) > 16*1024 {
			return
		}
		_ = commandWrites(cmd)
		_ = ExtractCommandWriteTargets(cmd)
		_ = commandSelfModify(map[string]any{"command": cmd}, globs)
	})
}
