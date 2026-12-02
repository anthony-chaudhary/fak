package claudeprofile

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// Source names a Claude Code settings layer, or the profile itself.
type Source string

const (
	SourceManaged Source = "managed"
	SourceUser    Source = "user"
	SourceProject Source = "project"
	SourceLocal   Source = "local"
	SourceProfile Source = "profile"
)

// Layer is the permission block of one settings file.
//
// Excluded marks a layer the child does not load (the operator's user file
// when a launcher isolates CLAUDE_CONFIG_DIR). Only its deny, ask and bypass
// ban still apply to the child; its allow rules and defaultMode never do.
type Layer struct {
	Source        Source
	Path          string
	Allow         []string
	Deny          []string
	Ask           []string
	DefaultMode   string
	DisableBypass bool
	Excluded      bool
}

// Env locates the settings files a launch would see.
type Env struct {
	UserDir      string
	ProjectDir   string
	ManagedPaths []string
}

// HostEnv is the Env of the running process for a child started in projectDir.
// The user layer follows CLAUDE_CONFIG_DIR the way Claude Code does.
func HostEnv(projectDir string) Env {
	home, _ := os.UserHomeDir()
	return Env{
		UserDir:      defaultUserDir(os.Getenv("CLAUDE_CONFIG_DIR"), home),
		ProjectDir:   projectDir,
		ManagedPaths: managedPaths(),
	}
}

// defaultUserDir is the operator's user config dir: CLAUDE_CONFIG_DIR when set,
// otherwise ~/.claude. Empty when neither is known.
func defaultUserDir(configDir, home string) string {
	if dir := strings.TrimSpace(configDir); dir != "" {
		return dir
	}
	if home == "" {
		return ""
	}
	return filepath.Join(home, ".claude")
}

// managedPaths are the locations Claude Code reads enterprise-managed settings
// from. Managed settings cannot be excluded by --setting-sources, so they are
// always loaded.
func managedPaths() []string {
	switch runtime.GOOS {
	case "windows":
		return []string{
			`C:\Program Files\ClaudeCode\managed-settings.json`,
			`C:\ProgramData\ClaudeCode\managed-settings.json`,
		}
	case "darwin":
		return []string{"/Library/Application Support/ClaudeCode/managed-settings.json"}
	default:
		return []string{"/etc/claude-code/managed-settings.json"}
	}
}

// LoadLayers reads every settings layer env points at. A missing file is not a
// layer. A present but unreadable or malformed file is an Error finding and no
// layer: its denials can be neither applied by Claude nor carried forward, so
// the caller must fail closed.
func LoadLayers(env Env) ([]Layer, []Finding) {
	type candidate struct {
		src  Source
		path string
	}
	var candidates []candidate
	for _, p := range env.ManagedPaths {
		candidates = append(candidates, candidate{SourceManaged, p})
	}
	if env.UserDir != "" {
		candidates = append(candidates, candidate{SourceUser, filepath.Join(env.UserDir, "settings.json")})
	}
	if env.ProjectDir != "" {
		candidates = append(candidates,
			candidate{SourceProject, filepath.Join(env.ProjectDir, ".claude", "settings.json")},
			candidate{SourceLocal, filepath.Join(env.ProjectDir, ".claude", "settings.local.json")},
		)
	}
	var layers []Layer
	var findings []Finding
	for _, c := range candidates {
		layer, err := readLayer(c.src, c.path)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			findings = append(findings, unreadable(c.src, c.path, err))
			continue
		}
		layers = append(layers, layer)
	}
	return layers, findings
}

func unreadable(src Source, path string, err error) Finding {
	return Finding{
		Severity: Error,
		Code:     "policy_unreadable",
		Detail:   fmt.Sprintf("%s settings %s unreadable: %v", src, path, err),
	}
}

// readLayer parses the permissions block of one settings file. Keys outside
// permissions are ignored; a file that is not JSON is an error.
func readLayer(src Source, path string) (Layer, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return Layer{}, err
	}
	var doc struct {
		Permissions struct {
			Allow                        []string `json:"allow"`
			Deny                         []string `json:"deny"`
			Ask                          []string `json:"ask"`
			DefaultMode                  string   `json:"defaultMode"`
			DisableBypassPermissionsMode string   `json:"disableBypassPermissionsMode"`
		} `json:"permissions"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return Layer{}, err
	}
	p := doc.Permissions
	return Layer{
		Source:        src,
		Path:          path,
		Allow:         p.Allow,
		Deny:          p.Deny,
		Ask:           p.Ask,
		DefaultMode:   p.DefaultMode,
		DisableBypass: p.DisableBypassPermissionsMode == "disable",
	}, nil
}
