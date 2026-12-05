package gateway

import (
	"bytes"
	"crypto/sha256"
	"crypto/subtle"
	"fmt"
	"sort"
	"strings"
)

func ParseKeyPrincipals(specs []string, lookupEnv func(string) string) (map[string]string, error) {
	if len(specs) == 0 {
		return nil, nil
	}
	if lookupEnv == nil {
		return nil, fmt.Errorf("no environment reader")
	}
	out := make(map[string]string, len(specs))
	byEnv := make(map[string]string, len(specs))
	for _, spec := range specs {
		principal, envName, hasSep := strings.Cut(spec, "=")
		principal = strings.TrimSpace(principal)
		envName = strings.TrimSpace(envName)
		if !hasSep || principal == "" || envName == "" {
			return nil, fmt.Errorf("%q: want PRINCIPAL=ENV_VAR, naming the env var that HOLDS the tenant's api key (never the key itself)", spec)
		}
		if isReservedKeyPrincipal(principal) {
			return nil, fmt.Errorf("%q: principal %q is a reserved kernel authority label (human / self-model / peer-agent / timer / network-tool / unknown) and cannot name a tenant key — pick an org/project name", spec, principal)
		}
		if prev, dup := byEnv[envName]; dup {
			return nil, fmt.Errorf("%q: env var %s is already bound to principal %q — one api key cannot authenticate as two tenants", spec, envName, prev)
		}
		byEnv[envName] = principal
		key := strings.TrimSpace(lookupEnv(envName))
		if key == "" {
			return nil, fmt.Errorf("%q: env var %s is unset or empty — refusing to start with principal %q unauthenticated", spec, envName, principal)
		}
		if prev, dup := out[key]; dup && prev != principal {
			return nil, fmt.Errorf("%q: the key in %s is byte-identical to the key bound to principal %q — one api key cannot authenticate as two tenants", spec, envName, prev)
		}
		out[key] = principal
	}
	return out, nil
}

var reservedKeyPrincipals = map[string]struct{}{
	string(PrincipalHuman):       {},
	string(PrincipalSelfModel):   {},
	string(PrincipalPeerAgent):   {},
	string(PrincipalTimer):       {},
	string(PrincipalNetworkTool): {},
	string(PrincipalUnknown):     {},
}

func isReservedKeyPrincipal(name string) bool {
	_, ok := reservedKeyPrincipals[strings.ToLower(strings.TrimSpace(name))]
	return ok
}

type keysetEntry struct {
	digest    [sha256.Size]byte
	principal string
	scopes    keyScopes
}

type keyset struct {
	entries []keysetEntry
}

func newKeyset(keyPrincipals map[string]string) *keyset {
	if len(keyPrincipals) == 0 {
		return nil
	}
	ks := &keyset{}
	for key, principal := range keyPrincipals {
		key = strings.TrimSpace(key)
		principal = strings.TrimSpace(principal)
		if key == "" || principal == "" {
			continue
		}
		ks.entries = append(ks.entries, keysetEntry{
			digest:    sha256.Sum256([]byte(key)),
			principal: principal,
		})
	}
	if len(ks.entries) == 0 {
		return nil
	}
	sort.Slice(ks.entries, func(i, j int) bool {
		if ks.entries[i].principal != ks.entries[j].principal {
			return ks.entries[i].principal < ks.entries[j].principal
		}
		return bytes.Compare(ks.entries[i].digest[:], ks.entries[j].digest[:]) < 0
	})
	return ks
}

const tenantKeysetScopes = keyScopeInference

func newTenantKeyset(keyPrincipals map[string]string) (*keyset, error) {
	if len(keyPrincipals) == 0 {
		return nil, nil
	}
	bindings := make([]keysetBinding, 0, len(keyPrincipals))
	for key, principal := range keyPrincipals {
		bindings = append(bindings, keysetBinding{Key: key, Principal: principal, Scopes: tenantKeysetScopes})
	}
	return newScopedKeyset(bindings)
}

func (ks *keyset) lookup(presentedKey string) (principal string, matched bool) {
	if ks == nil || presentedKey == "" {
		return "", false
	}
	got := sha256.Sum256([]byte(presentedKey))
	for i := range ks.entries {
		if subtle.ConstantTimeCompare(got[:], ks.entries[i].digest[:]) == 1 {
			principal = ks.entries[i].principal
			matched = true
			// No break: keep the scan length independent of the match position.
		}
	}
	return principal, matched
}

type keysetBinding struct {
	Key       string
	Principal string
	Scopes    keyScopes
}

func newScopedKeyset(bindings []keysetBinding) (*keyset, error) {
	if len(bindings) == 0 {
		return nil, nil
	}
	ks := &keyset{}
	seen := make(map[[sha256.Size]byte]keyScopes, len(bindings))
	for _, b := range bindings {
		key := strings.TrimSpace(b.Key)
		principal := strings.TrimSpace(b.Principal)
		if key == "" || principal == "" {
			continue
		}
		d := sha256.Sum256([]byte(key))
		if prev, dup := seen[d]; dup && prev != b.Scopes {
			return nil, fmt.Errorf("%w: one key digest carries two scope sets", ErrConflictingKeyScopes)
		}
		if _, dup := seen[d]; !dup {
			seen[d] = b.Scopes
			ks.entries = append(ks.entries, keysetEntry{
				digest:    d,
				principal: principal,
				scopes:    b.Scopes,
			})
		}
	}
	if len(ks.entries) == 0 {
		return nil, nil
	}
	sort.Slice(ks.entries, func(i, j int) bool {
		if ks.entries[i].principal != ks.entries[j].principal {
			return ks.entries[i].principal < ks.entries[j].principal
		}
		return bytes.Compare(ks.entries[i].digest[:], ks.entries[j].digest[:]) < 0
	})
	return ks, nil
}

func (ks *keyset) lookupScoped(presentedKey string) (principal string, scopes keyScopes, matched bool) {
	if ks == nil || presentedKey == "" {
		return "", 0, false
	}
	got := sha256.Sum256([]byte(presentedKey))
	var p string
	var s keyScopes
	m := false
	for i := range ks.entries {
		if subtle.ConstantTimeCompare(got[:], ks.entries[i].digest[:]) == 1 {
			p = ks.entries[i].principal
			s = ks.entries[i].scopes
			m = true
			// No break: keep the scan length independent of the match position.
		}
	}
	return p, s, m
}
