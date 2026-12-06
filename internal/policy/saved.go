package policy

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

const SavedRulesSchema = "fak.policy.saved-rules/v1"

type savedRulesFile struct {
	Schema string  `json:"schema"`
	Rules  Ruleset `json:"rules"`
}

type PermissionSavedService struct {
	mu    sync.RWMutex
	path  string
	rules Ruleset
}

func NewPermissionSavedService(projectRoot string) (*PermissionSavedService, error) {
	root := strings.TrimSpace(projectRoot)
	if root == "" {
		return nil, errors.New("policy: project root is required")
	}
	svc := &PermissionSavedService{
		path: filepath.Join(root, ".fak", "permissions-saved.json"),
	}
	if err := svc.Load(); err != nil {
		return nil, err
	}
	return svc, nil
}

func (s *PermissionSavedService) Path() string {
	return s.path
}

func (s *PermissionSavedService) Load() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	raw, err := os.ReadFile(s.path)
	if errors.Is(err, os.ErrNotExist) {
		s.rules = nil
		return nil
	}
	if err != nil {
		return err
	}
	var doc savedRulesFile
	if err := json.Unmarshal(raw, &doc); err != nil {
		return fmt.Errorf("policy: parse saved rules %s: %w", s.path, err)
	}
	if doc.Schema != "" && doc.Schema != SavedRulesSchema {
		return fmt.Errorf("policy: unsupported saved rules schema %q", doc.Schema)
	}
	s.rules = append(Ruleset(nil), doc.Rules...)
	return nil
}

func (s *PermissionSavedService) Ruleset() Ruleset {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return append(Ruleset(nil), s.rules...)
}

func (s *PermissionSavedService) SaveAlways(action, resource string) error {
	action = strings.TrimSpace(action)
	resource = strings.TrimSpace(resource)
	if action == "" || resource == "" {
		return errors.New("policy: save always requires non-empty action and resource")
	}
	rule := DynamicRule{
		Action:   action,
		Resource: resource,
		Effect:   RuleAllow,
		Scope:    "project",
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	updated := make(Ruleset, 0, len(s.rules)+1)
	for _, existing := range s.rules {
		if existing.Action == rule.Action && existing.Resource == rule.Resource {
			continue
		}
		updated = append(updated, existing)
	}
	updated = append(updated, rule)

	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return err
	}
	enc, err := json.MarshalIndent(savedRulesFile{
		Schema: SavedRulesSchema,
		Rules:  updated,
	}, "", "  ")
	if err != nil {
		return err
	}
	enc = append(enc, '\n')
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, enc, 0o644); err != nil {
		return err
	}
	if err := os.Rename(tmp, s.path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	s.rules = updated
	return nil
}
