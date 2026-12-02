// Package openaibase is the single owner of how an OpenAI-compatible base URL is spelled.
//
// Callers used to append or trim "/v1" ad hoc, so a base given as http://h:p/v1 became
// /v1/v1/... at some call sites while a bare http://h:p got no /v1 at others. Every caller
// that needs a /v1 base or a path under it goes through V1Base or Endpoint here.
package openaibase

import (
	"net/url"
	"regexp"
	"strings"
)

// CodeEmpty is the Code of the typed error returned for an empty (or blank) base.
const CodeEmpty = "OPENAI_BASE_URL_EMPTY"

// CodeInvalid is the Code of the typed error returned for a base with no http(s) scheme or host.
const CodeInvalid = "OPENAI_BASE_URL_INVALID"

// Error is the typed failure for a base URL that cannot be normalized.
type Error struct {
	Code string
	Raw  string
}

func (e *Error) Error() string {
	switch e.Code {
	case CodeEmpty:
		return CodeEmpty + ": OpenAI-compatible base URL is empty"
	default:
		return e.Code + ": OpenAI-compatible base URL must be an http(s) URL with a host, got " + e.Raw
	}
}

// versionSegment matches a version surface such as /v1, /v3 or /v1beta; such a base is kept as-is.
// The pattern is deliberately narrow: "v2ray" or "v1x" are not version segments.
var versionSegment = regexp.MustCompile(`^v[0-9]+(beta|alpha)?$`)

// versionTail reports whether the trimmed base b ends in a version path segment (for example
// "/v1", "/v3" or "/v1beta") and returns that segment without its leading slash.
func versionTail(b string) (string, bool) {
	u, err := url.Parse(b)
	if err != nil || u.Path == "" {
		return "", false
	}
	last := b[strings.LastIndex(b, "/")+1:]
	if versionSegment.MatchString(last) && strings.HasSuffix(u.Path, "/"+last) {
		return last, true
	}
	return "", false
}

// V1Base returns the canonical OpenAI-compatible base: the input with spaces and trailing
// slashes trimmed, plus "/v1" when the base is a bare origin or a non-version path. A base that
// already ends in a version segment (/v1, /v3, /v1beta) is returned unchanged, so V1Base is
// idempotent. An empty base or one without an http(s) scheme and host returns a typed *Error.
//
// The version contract: /v3 and /v1beta bases are version surfaces, so they are kept as given
// (they are not rewritten to /v3/v1). Root routes for them are probed via Origin.
func V1Base(raw string) (string, error) {
	b := strings.TrimRight(strings.TrimSpace(raw), "/")
	if b == "" {
		return "", &Error{Code: CodeEmpty, Raw: raw}
	}
	u, err := url.Parse(b)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return "", &Error{Code: CodeInvalid, Raw: raw}
	}
	if _, ok := versionTail(b); ok {
		return b, nil
	}
	return b + "/v1", nil
}

// Origin returns the base with a trailing version segment (/v1, /v3, /v1beta) removed, for root
// routes such as /healthz, /props and /metrics that sit beside the version surface rather than
// under it. A base with no version segment is returned trimmed but otherwise unchanged.
func Origin(raw string) string {
	b := strings.TrimRight(strings.TrimSpace(raw), "/")
	if seg, ok := versionTail(b); ok {
		return strings.TrimSuffix(b, "/"+seg)
	}
	return b
}

// Endpoint joins a path relative to the /v1 surface (for example "models" or
// "chat/completions") onto V1Base(raw). A leading "/" or "v1/" on path is dropped, so the
// result never contains "/v1/v1".
func Endpoint(raw, path string) (string, error) {
	base, err := V1Base(raw)
	if err != nil {
		return "", err
	}
	p := strings.TrimLeft(path, "/")
	p = strings.TrimPrefix(p, "v1/")
	if p == "" {
		return base, nil
	}
	return base + "/" + p, nil
}
