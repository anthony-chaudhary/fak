package sandbox

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

const PolicySchemaV1 = "fak.sandbox-policy/1"

type Policy struct {
	Schema              string   `json:"schema"`
	FSWriteAllow        []string `json:"fs_write_allow,omitempty"`
	FSReadDeny          []string `json:"fs_read_deny,omitempty"`
	NetworkAllowDomains []string `json:"network_allow_domains,omitempty"`
}

func ParsePolicy(data []byte) (Policy, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var p Policy
	if err := dec.Decode(&p); err != nil {
		return Policy{}, fmt.Errorf("decode sandbox policy: %w", err)
	}
	if err := p.Validate(); err != nil {
		return Policy{}, err
	}
	return p, nil
}

func LoadPolicyFile(path string) (Policy, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Policy{}, fmt.Errorf("read sandbox policy %q: %w", path, err)
	}
	return ParsePolicy(data)
}

func (p Policy) Validate() error {
	if p.Schema != PolicySchemaV1 {
		return fmt.Errorf("unsupported sandbox policy schema %q (want %q)", p.Schema, PolicySchemaV1)
	}
	for i, path := range p.FSWriteAllow {
		if strings.TrimSpace(path) == "" {
			return fmt.Errorf("fs_write_allow[%d] must not be empty", i)
		}
	}
	for i, path := range p.FSReadDeny {
		if strings.TrimSpace(path) == "" {
			return fmt.Errorf("fs_read_deny[%d] must not be empty", i)
		}
	}
	for i, domain := range p.NetworkAllowDomains {
		trimmed := strings.TrimSpace(domain)
		if trimmed == "" {
			return fmt.Errorf("network_allow_domains[%d] must not be empty", i)
		}
		if strings.Contains(trimmed, "://") || strings.ContainsAny(trimmed, "/ \t\r\n") {
			return fmt.Errorf("network_allow_domains[%d] must be a bare domain: %q", i, domain)
		}
	}
	return nil
}
