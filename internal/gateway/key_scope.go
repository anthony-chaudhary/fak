package gateway

import (
	"crypto/sha256"
	"crypto/subtle"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"unicode"
)

var (
	ErrInvalidKeyScopeLabel = errors.New("invalid key scope label")
	ErrInvalidKeyScopes     = errors.New("invalid key scopes")
	ErrConflictingKeyScopes = errors.New("the same api key cannot have different scopes")
	// ErrEmptyKeyFile is a key file with no usable key line.
	ErrEmptyKeyFile = errors.New("api key file contains no keys")
)

type keyScopes uint8

const (
	keyScopeInference keyScopes = 1 << iota // mutating inference routes, POST only
	keyScopeRead                            // observation-plane reads, GET only
	keyScopeAdmin                           // every route, every verb
)

const fullKeyScopes = keyScopeAdmin

func parseKeyScopeLabel(raw string) (string, keyScopes, error) {
	bracket := strings.IndexByte(raw, '[')
	if bracket < 0 {
		if !validKeyScopeLabel(raw) {
			return "", 0, fmt.Errorf("%w: %q", ErrInvalidKeyScopeLabel, raw)
		}
		return raw, fullKeyScopes, nil
	}
	name := raw[:bracket]
	if !validKeyScopeLabel(name) {
		return "", 0, fmt.Errorf("%w: %q", ErrInvalidKeyScopeLabel, raw)
	}
	if len(raw) < bracket+3 || raw[len(raw)-1] != ']' {
		return "", 0, fmt.Errorf("%w: %q", ErrInvalidKeyScopes, raw)
	}
	var scopes keyScopes
	for _, member := range strings.Split(raw[bracket+1:len(raw)-1], ",") {
		member = strings.Trim(member, " \t")
		var bit keyScopes
		switch member {
		case "inference":
			bit = keyScopeInference
		case "read":
			bit = keyScopeRead
		case "admin":
			bit = keyScopeAdmin
		default:
			return "", 0, fmt.Errorf("%w: %q", ErrInvalidKeyScopes, raw)
		}
		if scopes&bit != 0 { // repeated member
			return "", 0, fmt.Errorf("%w: %q", ErrInvalidKeyScopes, raw)
		}
		scopes |= bit
	}
	if scopes&keyScopeAdmin != 0 && scopes&(keyScopeInference|keyScopeRead) != 0 {
		return "", 0, fmt.Errorf("%w: %q", ErrInvalidKeyScopes, raw)
	}
	return name, scopes, nil
}

func validKeyScopeLabel(label string) bool {
	if label == "" || len(label) > 64 {
		return false
	}
	for i := 0; i < len(label); i++ {
		c := label[i]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
			c == '_' || c == '.' || c == '-') {
			return false
		}
	}
	return true
}

func keyScopeRoutePath(raw string) string {
	if i := strings.IndexByte(raw, '?'); i >= 0 {
		raw = raw[:i]
	}
	return strings.TrimRight(raw, "/")
}

var (
	keyScopeListingRoutes = []string{"/v1/models"}
	keyScopeReadingRoutes = []string{
		"/v1/fak/observation",
		"/v1/fak/observation/requests",
	}
	keyScopeInferringRoutes = []string{
		"/v1/chat/completions",
		"/v1/messages",
	}
)

func (s keyScopes) allows(method, path string) bool {
	if s&keyScopeAdmin != 0 {
		return true
	}
	route := keyScopeRoutePath(path)
	switch method {
	case http.MethodGet:
		if s&(keyScopeInference|keyScopeRead) != 0 && keyScopeOneOf(route, keyScopeListingRoutes) {
			return true
		}
		return s&keyScopeRead != 0 && keyScopeOneOf(route, keyScopeReadingRoutes)
	case http.MethodPost:
		return s&keyScopeInference != 0 && keyScopeOneOf(route, keyScopeInferringRoutes)
	}
	return false
}

func keyScopeOneOf(route string, names []string) bool {
	for _, name := range names {
		if route == name {
			return true
		}
	}
	return false
}

func operatorPlaneRoute(path string) bool {
	route := keyScopeRoutePath(path)
	if route == "/v1/admin" || strings.HasPrefix(route, "/v1/admin/") {
		return true
	}
	switch route {
	case "/v1/fak/policy/reload", "/v1/fak/policy/rollback", "/v1/fak/route/reload", "/v1/fak/kv/reload", "/v1/fak/mcp", "/v1/fak/components", "/v1/fak/components/reload", "/v1/fak/components/rollback", "/v1/fak/revoke":
		return true
	}
	return strings.HasPrefix(route, "/v1/control/") || strings.HasPrefix(route, "/v1/fak/control/")
}

func (s keyScopes) token() string {
	if s&keyScopeAdmin != 0 {
		return "admin"
	}
	switch s {
	case keyScopeInference:
		return "inference"
	case keyScopeRead:
		return "read"
	case keyScopeInference | keyScopeRead:
		return "inference.read"
	}
	return "none"
}

func keyHasWhitespace(key string) bool {
	for _, r := range key {
		if r < 32 || r == 0x7f || unicode.IsSpace(r) {
			return true
		}
	}
	return false
}

func parseKeyFileLines(text string) ([]keysetEntry, error) {
	assigned := make(map[[sha256.Size]byte]keyScopes)
	var entries []keysetEntry
	for n, rawLine := range strings.Split(text, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		label := ""
		scopes := fullKeyScopes
		key := line
		if i := strings.IndexByte(line, ':'); i >= 0 {
			l, s, err := parseKeyScopeLabel(strings.TrimSpace(line[:i]))
			if err != nil {
				return nil, fmt.Errorf("line %d: %w", n+1, err)
			}
			label, scopes, key = l, s, line[i+1:]
		} else {
			label = fmt.Sprintf("file-%d", len(entries)+1)
		}
		key = strings.TrimSpace(key)
		if key == "" || keyHasWhitespace(key) {
			return nil, fmt.Errorf("line %d: %w", n+1, errors.New("api keys must be nonempty text without whitespace"))
		}
		d := sha256.Sum256([]byte(key))
		if prev, dup := assigned[d]; dup {
			if prev != scopes {
				return nil, fmt.Errorf("line %d: %w", n+1, ErrConflictingKeyScopes)
			}
			continue // identical-scope repeat: rotation, deduped to the first entry
		}
		assigned[d] = scopes
		entries = append(entries, keysetEntry{digest: d, principal: label, scopes: scopes})
	}
	if len(entries) == 0 {
		return nil, ErrEmptyKeyFile
	}
	return entries, nil
}

type scopedKeyFile struct {
	mu      sync.RWMutex
	valid   bool
	entries []keysetEntry
}

func (f *scopedKeyFile) reload(text string) error {
	entries, err := parseKeyFileLines(text)
	f.mu.Lock()
	defer f.mu.Unlock()
	if err != nil {
		f.entries = nil
		f.valid = false
		return err
	}
	f.entries = entries
	f.valid = true
	return nil
}

func (f *scopedKeyFile) match(presentedKey string) (keysetEntry, bool) {
	if presentedKey == "" {
		return keysetEntry{}, false
	}
	got := sha256.Sum256([]byte(presentedKey))
	f.mu.RLock()
	defer f.mu.RUnlock()
	if !f.valid {
		return keysetEntry{}, false
	}
	var hit keysetEntry
	matched := false
	for i := range f.entries {
		if subtle.ConstantTimeCompare(got[:], f.entries[i].digest[:]) == 1 {
			hit = f.entries[i]
			matched = true
			// No break: keep the scan length independent of the match position.
		}
	}
	return hit, matched
}
