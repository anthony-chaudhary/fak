package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

func guardAllowMCPConfigPath(positional []string) (string, error) {
	if len(positional) > 1 {
		return "", fmt.Errorf("--from-mcp-config accepts at most one path")
	}
	if len(positional) == 1 {
		return positional[0], nil
	}
	return filepath.Join(findRepoRoot("."), ".mcp.json"), nil
}

func loadGuardAllowMCPPrefixes(path string) ([]string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read MCP config %s: %w", path, err)
	}
	if strings.HasSuffix(strings.ToLower(strings.TrimSpace(path)), ".toml") {
		names := parseTOMLMCPServerNames(string(b))
		prefixes := make([]string, 0, len(names))
		for _, name := range names {
			prefixes = append(prefixes, "mcp__"+name+"__")
		}
		sort.Strings(prefixes)
		return guardAllowNormalize(prefixes), nil
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, fmt.Errorf("parse MCP config %s: %w", path, err)
	}
	var cfg guardMCPClientConfig
	if err := json.Unmarshal(b, &cfg); err != nil {
		return nil, fmt.Errorf("parse MCP config %s: %w", path, err)
	}
	prefixes := make([]string, 0, len(cfg.MCPServers))
	for rawName := range cfg.MCPServers {
		name := strings.TrimSpace(rawName)
		if name == "" {
			continue
		}
		prefixes = append(prefixes, "mcp__"+name+"__")
	}
	// OpenCode stores servers under "mcp" instead of "mcpServers".
	if mcpRaw, ok := raw["mcp"]; ok && len(mcpRaw) > 0 {
		var openCodeServers map[string]json.RawMessage
		if err := json.Unmarshal(mcpRaw, &openCodeServers); err == nil {
			for rawName := range openCodeServers {
				name := strings.TrimSpace(rawName)
				if name != "" {
					prefixes = append(prefixes, "mcp__"+name+"__")
				}
			}
		}
	}
	sort.Strings(prefixes)
	return guardAllowNormalize(prefixes), nil
}

func parseTOMLMCPServerNames(text string) []string {
	var names []string
	for _, line := range strings.Split(text, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "[mcp_servers.") && strings.HasSuffix(trimmed, "]") {
			name := strings.TrimSuffix(strings.TrimPrefix(trimmed, "[mcp_servers."), "]")
			name = strings.Trim(strings.TrimSpace(name), `"'`)
			if name != "" && !strings.Contains(name, ".") {
				names = append(names, name)
			}
		}
	}
	return names
}

func runGuardAllowFromMCPConfig(stdout, stderr io.Writer, overlayPath string, ov *guardAllowOverlay, positional []string, addAll bool) int {
	path, err := guardAllowMCPConfigPath(positional)
	if err != nil {
		fmt.Fprintln(stderr, "fak guard allow:", err)
		return 2
	}
	prefixes, err := loadGuardAllowMCPPrefixes(path)
	if err != nil {
		fmt.Fprintln(stderr, "fak guard allow:", err)
		return 1
	}
	if len(prefixes) == 0 {
		fmt.Fprintf(stdout, "fak guard allow: no mcpServers found in %s � nothing to import.\n", path)
		return 0
	}
	fmt.Fprintf(stdout, "MCP server inventory -> operator allow prefixes (from %s):\n", path)
	fmt.Fprintln(stdout, "  COARSE GRANT: each server prefix admits ALL tools exposed by that server.")
	for _, prefix := range prefixes {
		fmt.Fprintf(stdout, "  %-28s fak guard allow --prefix %s\n", prefix, prefix)
	}
	if !addAll {
		fmt.Fprintln(stdout, "  (or add every prefix: fak guard allow --from-mcp-config --add-all)")
		return 0
	}
	ov.AllowPrefix = append(ov.AllowPrefix, prefixes...)
	if err := saveGuardAllowOverlay(overlayPath, *ov); err != nil {
		fmt.Fprintln(stderr, "fak guard allow:", err)
		return 1
	}
	reloaded, err := loadGuardAllowOverlay(overlayPath)
	if err != nil {
		fmt.Fprintln(stderr, "fak guard allow:", err)
		return 1
	}
	*ov = reloaded
	fmt.Fprintf(stdout, "\nAdded %d server prefix(es) to %s.\n", len(prefixes), overlayPath)
	return 0
}
