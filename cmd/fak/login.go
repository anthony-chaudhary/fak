package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const (
	defaultOfftakeEndpoint = "https://api.fak.dev/v1"
	defaultOfftakeModel    = "auto"
)

type offtakeConfig struct {
	Endpoint string `json:"endpoint"`
	APIKey   string `json:"api_key"`
	Model    string `json:"model"`
}

func defaultOfftakeConfigPath() string {
	if p := strings.TrimSpace(os.Getenv("FAK_OFFTAKE_CONFIG")); p != "" {
		return p
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return filepath.Join(".", ".fak", "offtake.json")
	}
	return filepath.Join(home, ".fak", "offtake.json")
}

func loadOfftakeConfig(path string) (offtakeConfig, error) {
	if strings.TrimSpace(path) == "" {
		path = defaultOfftakeConfigPath()
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return offtakeConfig{}, err
	}
	var cfg offtakeConfig
	if err := json.Unmarshal(b, &cfg); err != nil {
		return offtakeConfig{}, fmt.Errorf("parse %s: %w", path, err)
	}
	if strings.TrimSpace(cfg.Endpoint) == "" {
		cfg.Endpoint = defaultOfftakeEndpoint
	}
	if strings.TrimSpace(cfg.Model) == "" {
		cfg.Model = defaultOfftakeModel
	}
	return cfg, nil
}

func saveOfftakeConfig(path string, cfg offtakeConfig) error {
	if strings.TrimSpace(path) == "" {
		path = defaultOfftakeConfigPath()
	}
	if strings.TrimSpace(cfg.Endpoint) == "" {
		cfg.Endpoint = defaultOfftakeEndpoint
	}
	if strings.TrimSpace(cfg.Model) == "" {
		cfg.Model = defaultOfftakeModel
	}
	if strings.TrimSpace(cfg.APIKey) == "" {
		return fmt.Errorf("api_key is required")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o600)
}

func maskOfftakeKey(k string) string {
	k = strings.TrimSpace(k)
	if k == "" {
		return ""
	}
	if len(k) <= 12 {
		return "****"
	}
	return k[:9] + "..." + k[len(k)-4:]
}

func cmdLogin(args []string) {
	os.Exit(runLogin(args, os.Stdout, os.Stderr))
}

func runLogin(args []string, stdout, stderr ioWriter) int {
	fs := flag.NewFlagSet("login", flag.ContinueOnError)
	fs.SetOutput(stderr)
	endpoint := fs.String("endpoint", defaultOfftakeEndpoint, "hosted fak inference base URL (OpenAI-compatible .../v1)")
	key := fs.String("key", "", "hosted fak API key (fak_live_...)")
	keyEnv := fs.String("key-env", "", "env var holding hosted fak API key")
	model := fs.String("model", defaultOfftakeModel, "default model id (default: auto)")
	cfgPath := fs.String("config", defaultOfftakeConfigPath(), "path to offtake credentials JSON")
	status := fs.Bool("status", false, "show configured endpoint, model, and masked key")
	logout := fs.Bool("logout", false, "remove saved offtake credentials")
	asJSON := fs.Bool("json", false, "emit JSON output")

	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}

	if *logout {
		if err := os.Remove(*cfgPath); err != nil && !os.IsNotExist(err) {
			fmt.Fprintf(stderr, "fak login: remove %s: %v\n", *cfgPath, err)
			return 1
		}
		if *asJSON {
			_ = json.NewEncoder(stdout).Encode(map[string]any{"ok": true, "logged_out": true, "config": *cfgPath})
		} else {
			fmt.Fprintf(stdout, "logged out (%s)\n", *cfgPath)
		}
		return 0
	}

	if *status {
		cfg, err := loadOfftakeConfig(*cfgPath)
		if err != nil {
			fmt.Fprintf(stderr, "fak login: not configured (%v)\n", err)
			return 1
		}
		if *asJSON {
			_ = json.NewEncoder(stdout).Encode(map[string]any{
				"ok":         true,
				"endpoint":   cfg.Endpoint,
				"model":      cfg.Model,
				"masked_key": maskOfftakeKey(cfg.APIKey),
				"config":     *cfgPath,
			})
		} else {
			fmt.Fprintf(stdout, "endpoint=%s model=%s key=%s\n", cfg.Endpoint, cfg.Model, maskOfftakeKey(cfg.APIKey))
		}
		return 0
	}

	apiKey := strings.TrimSpace(*key)
	if apiKey == "" && strings.TrimSpace(*keyEnv) != "" {
		apiKey = strings.TrimSpace(os.Getenv(strings.TrimSpace(*keyEnv)))
	}
	if apiKey == "" {
		apiKey = strings.TrimSpace(os.Getenv("FAK_API_KEY"))
	}
	if apiKey == "" {
		fmt.Fprintln(stderr, "fak login: pass --key fak_live_... or --key-env VAR (or set FAK_API_KEY)")
		return 2
	}

	cfg := offtakeConfig{
		Endpoint: strings.TrimRight(strings.TrimSpace(*endpoint), "/"),
		APIKey:   apiKey,
		Model:    strings.TrimSpace(*model),
	}
	if err := saveOfftakeConfig(*cfgPath, cfg); err != nil {
		fmt.Fprintf(stderr, "fak login: save: %v\n", err)
		return 1
	}
	if *asJSON {
		_ = json.NewEncoder(stdout).Encode(map[string]any{
			"ok":         true,
			"endpoint":   cfg.Endpoint,
			"model":      cfg.Model,
			"masked_key": maskOfftakeKey(cfg.APIKey),
			"config":     *cfgPath,
		})
	} else {
		fmt.Fprintf(stdout, "saved hosted credentials (%s -> %s, key=%s)\n", *cfgPath, cfg.Endpoint, maskOfftakeKey(cfg.APIKey))
	}
	return 0
}

type ioWriter interface {
	Write(p []byte) (n int, err error)
}
