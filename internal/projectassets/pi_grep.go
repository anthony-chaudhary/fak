// pi_grep.go provides the canonical ripgrep-enforcing Pi extension and sync/verify helpers.
package projectassets

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

const PiGrepPath = ".pi/extensions/fak-grep.ts"

var ErrPiPluginDrifted = errors.New("pi extension drifted from canonical asset")

func SyncPiGrep(root string) error {
	return syncPiGrep(root)
}

func VerifyPiGrep(root string) error {
	return verifyPiGrep(root)
}

func syncPiGrep(root string) error {
	path := filepath.Join(root, filepath.FromSlash(PiGrepPath))
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	if _, statErr := os.Stat(path); statErr == nil {
		return nil
	} else if !os.IsNotExist(statErr) {
		return statErr
	}
	return os.WriteFile(path, []byte(DefaultPiGrep), 0644)
}

func verifyPiGrep(root string) error {
	data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(PiGrepPath)))
	if err != nil {
		return err
	}
	if string(data) != DefaultPiGrep {
		return fmt.Errorf("%s: %w", PiGrepPath, ErrPiPluginDrifted)
	}
	return nil
}

const DefaultPiGrep = `import { existsSync } from "node:fs";
import path from "node:path";

export function findRipgrep(): string | null {
  const isWin = process.platform === "win32";
  const bin = isWin ? "rg.exe" : "rg";
  const pathEnv = process.env.PATH || (isWin ? (process.env.Path || process.env.path) : "") || "";
  if (pathEnv) {
    for (const dir of pathEnv.split(path.delimiter)) {
      if (!dir) continue;
      const candidate = path.join(dir.replace(/^"(.*)"$/, "$1"), bin);
      try { if (existsSync(candidate)) return candidate; } catch {}
    }
  }
  if (isWin) {
    const progFiles = process.env.ProgramFiles || "C:\\Program Files";
    const progFilesX86 = process.env["ProgramFiles(x86)"] || "C:\\Program Files (x86)";
    const localAppData = process.env.LOCALAPPDATA || (process.env.USERPROFILE ? path.join(process.env.USERPROFILE, "AppData", "Local") : "");
    const appData = process.env.APPDATA || (process.env.USERPROFILE ? path.join(process.env.USERPROFILE, "AppData", "Roaming") : "");
    const userProfile = process.env.USERPROFILE || process.env.HOME || "";
    const candidates = [
      "C:\\Program Files\\Git\\usr\\bin\\rg.exe",
      "C:\\Program Files (x86)\\Git\\usr\\bin\\rg.exe",
      path.join(process.env.USERPROFILE || "", ".cargo", "bin", "rg.exe"),
      path.join(process.env.LOCALAPPDATA || "", "Programs", "Git", "usr", "bin", "rg.exe"),
      path.join(progFiles, "Git", "usr", "bin", "rg.exe"),
      path.join(progFilesX86, "Git", "usr", "bin", "rg.exe"),
      localAppData && path.join(localAppData, "Programs", "Microsoft VS Code", "resources", "app", "node_modules", "@vscode/ripgrep", "bin", "rg.exe"),
      appData && path.join(appData, "Programs", "Microsoft VS Code", "resources", "app", "node_modules", "@vscode/ripgrep", "bin", "rg.exe"),
      userProfile && path.join(userProfile, "scoop", "shims", "rg.exe"),
      "C:\\ProgramData\\chocolatey\\bin\\rg.exe",
    ].filter(Boolean) as string[];
    for (const candidate of candidates) {
      try { if (existsSync(candidate)) return candidate; } catch {}
    }
  } else {
    const home = process.env.HOME || "";
    const candidates = [
      "/usr/local/bin/rg",
      "/usr/bin/rg",
      "/opt/homebrew/bin/rg",
      home && path.join(home, ".cargo", "bin", "rg"),
    ].filter(Boolean) as string[];
    for (const candidate of candidates) {
      try { if (existsSync(candidate)) return candidate; } catch {}
    }
  }
  return null;
}

export function isRecursiveGrepSegment(seg: string): boolean {
  const trimmed = seg.trim();
  const match = trimmed.match(/^(?:env\s+(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*)?(?:\/usr\/bin\/|\/bin\/)?grep\b(.*)$/);
  if (!match) return false;
  const rest = match[1];
  return /(?:^|\s)--recursive(?:\s|$)|(?:^|\s)-[A-Za-z0-9]*[rR][A-Za-z0-9]*(?:\s|$)/.test(rest);
}

export function rewriteRecursiveGrepCommand(command: string, rgBin: string | null): string | null {
  if (!command || !rgBin) return null;
  const parts = command.split(/(\s*(?:&&|\|\||;|\|)\s*)/);
  let changed = false;
  const quotedRg = /\s/.test(rgBin) ? '"' + rgBin.replace(/"/g, '\\"') + '"' : rgBin;
  const out = parts.map((part, idx) => {
    if (idx % 2 === 1) return part;
    if (!isRecursiveGrepSegment(part)) return part;
    const tokens = part.trim().split(/\s+/);
    const rgArgs: string[] = [];
    let i = 0;
    if (tokens[i] === "env") {
      i++;
      while (i < tokens.length && /^[A-Za-z_][A-Za-z0-9_]*=/.test(tokens[i])) i++;
    }
    if (tokens[i] && /^(?:\/usr\/bin\/|\/bin\/)?grep$/.test(tokens[i])) i++;
    for (; i < tokens.length; i++) {
      const tok = tokens[i];
      if (tok === "--recursive") continue;
      if (tok === "--include" && i + 1 < tokens.length) {
        rgArgs.push("--glob", tokens[++i]);
        continue;
      }
      if (tok.startsWith("--include=")) {
        rgArgs.push("--glob", tok.slice("--include=".length));
        continue;
      }
      if (tok === "--exclude" && i + 1 < tokens.length) {
        rgArgs.push("--glob", "!" + tokens[++i]);
        continue;
      }
      if (tok.startsWith("--exclude=")) {
        rgArgs.push("--glob", "!" + tok.slice("--exclude=".length));
        continue;
      }
      if (tok === "--exclude-dir" && i + 1 < tokens.length) {
        rgArgs.push("--glob", "!" + tokens[++i] + "/**");
        continue;
      }
      if (tok.startsWith("--exclude-dir=")) {
        rgArgs.push("--glob", "!" + tok.slice("--exclude-dir=".length) + "/**");
        continue;
      }
      if (/^-[A-Za-z0-9]+$/.test(tok)) {
        const cleaned = tok.slice(1).replace(/[rRE]/g, "");
        if (cleaned) rgArgs.push("-" + cleaned);
        continue;
      }
      rgArgs.push(tok);
    }
    changed = true;
    const prefix = part.slice(0, part.length - part.trimStart().length);
    return prefix + [quotedRg, "--no-config", ...rgArgs].join(" ");
  });
  return changed ? out.join("") : null;
}

export default function fakGrepExtension(pi: any) {
  pi.on("tool_call", async (event: any) => {
    const name = String(event?.toolName || "").toLowerCase();
    if (name !== "bash" && name !== "powershell") return;
    const input = event?.input;
    if (!input || typeof input.command !== "string") return;
    const rewritten = rewriteRecursiveGrepCommand(input.command, findRipgrep());
    if (!rewritten) return;
    input.command = rewritten;
  });
}
`
