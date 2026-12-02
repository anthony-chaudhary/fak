package main

import (
	"fmt"
	"io"
	"strings"
)

// refusalMissingExplicitBaseURL is the typed refusal for a --base-url that was
// passed but carries no value. It is the same token ops run refuses with
// (ops_run_pi.go), so every endpoint resolver fails loud on one vocabulary.
const refusalMissingExplicitBaseURL = "missing_explicit_base_url"

// explicitEmptyBaseURLRefusal returns the typed refusal when --base-url was
// passed but is empty. Presence, not value, marks the flag explicit, so an
// empty value must never fall through to a provider env var, a hosted provider
// default, or the native router probe.
func explicitEmptyBaseURLRefusal(baseURLExplicit bool, baseURL string) string {
	if baseURLExplicit && strings.TrimSpace(baseURL) == "" {
		return refusalMissingExplicitBaseURL
	}
	return ""
}

// writeExplicitEmptyBaseURLRefusal prints the typed refusal for cmd to w.
func writeExplicitEmptyBaseURLRefusal(w io.Writer, cmd, reason string) {
	fmt.Fprintf(w, "%s: refused (%s): --base-url was passed but is empty; pass a URL or omit the flag\n", cmd, reason)
}
