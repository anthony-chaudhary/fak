package orchestration

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const swarmStateFileName = "swarm-state.json"

// LoadSwarmState reads the persisted swarm state from dir.
// If no state file exists yet, it returns os.ErrNotExist.
func LoadSwarmState(dir string) (*SwarmState, error) {
	trimmed := strings.TrimSpace(dir)
	if trimmed == "" {
		return nil, errors.New("swarm state dir is required")
	}
	data, err := os.ReadFile(filepath.Join(trimmed, swarmStateFileName))
	if err != nil {
		return nil, err
	}
	var state SwarmState
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&state); err != nil {
		return nil, fmt.Errorf("decode swarm state: %w", err)
	}
	if err := requireJSONEOF(dec); err != nil {
		return nil, fmt.Errorf("decode swarm state: %w", err)
	}
	if state.Schema != SwarmSchemaVersion {
		return nil, fmt.Errorf("unsupported swarm state schema %q", state.Schema)
	}
	return &state, nil
}

// SaveSwarmState atomically persists state to dir/swarm-state.json.
func SaveSwarmState(dir string, state *SwarmState) error {
	if state == nil {
		return errors.New("swarm state is nil")
	}
	trimmed := strings.TrimSpace(dir)
	if trimmed == "" {
		return errors.New("swarm state dir is required")
	}
	if state.Schema == "" {
		state.Schema = SwarmSchemaVersion
	}
	if err := os.MkdirAll(trimmed, 0o700); err != nil {
		return fmt.Errorf("create swarm dir: %w", err)
	}
	encoded, err := json.MarshalIndent(state, "", "  ")
	if err != nil {
		return fmt.Errorf("encode swarm state: %w", err)
	}
	encoded = append(encoded, '\n')

	tmp, err := os.CreateTemp(trimmed, ".swarm-state-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp swarm state: %w", err)
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := tmp.Write(encoded); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("write temp swarm state: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close temp swarm state: %w", err)
	}
	_ = os.Chmod(tmpPath, 0o600)
	targetPath := filepath.Join(trimmed, swarmStateFileName)
	if err := os.Rename(tmpPath, targetPath); err != nil {
		return fmt.Errorf("commit swarm state: %w", err)
	}
	cleanup = false
	return nil
}
