package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/routerlaunch"
)

// resolveAgentCredential picks the bearer `fak agent` sends to an explicit
// --base-url. Without an explicit --api-key-env it first tries the router
// credentials discoverable on this host (paired node, FAK_GATEWAY_KEY,
// FAK_ROUTER_GATEWAY_KEY, ~/.fak/router/gateway.key), each released only after
// the endpoint proves it holds that key. An explicit --api-key-env, or no
// discoverable key, keeps the historical env-var behaviour.
func resolveAgentCredential(apiKeyEnv string, explicitKeyEnv bool, baseURL string) string {
	if !explicitKeyEnv {
		if key := discoveredRouterAPIKey(baseURL); key != "" {
			return key
		}
	}
	return resolveRouterAPIKey(apiKeyEnv, explicitKeyEnv, false, baseURL)
}

// discoveredRouterAPIKey returns a gateway key that the endpoint at baseURL
// verifies through the HMAC possession challenge, or "". The key is never
// printed or logged, and a candidate the endpoint does not prove is never sent.
func discoveredRouterAPIKey(baseURL string) string {
	origin := strings.TrimSuffix(strings.TrimRight(strings.TrimSpace(baseURL), "/"), "/v1")
	if origin == "" {
		return ""
	}
	if key, paired := pairedNodeRouterAPIKey(origin); paired {
		return key
	}
	seen := map[string]bool{}
	for _, candidate := range []string{
		strings.TrimSpace(os.Getenv("FAK_GATEWAY_KEY")),
		routerlaunch.ResolveGatewayCredential(routerlaunch.EnvRouterGatewayKey),
	} {
		if candidate == "" || seen[candidate] {
			continue
		}
		seen[candidate] = true
		if key := verifiedRouterCredential(origin, candidate); key != "" {
			return key
		}
	}
	return ""
}

// advertisedModelWindow reads the context window the endpoint advertises for
// model in GET <baseURL>/models (context_length, context_window or
// max_context_length). 0 means unknown: unreachable, non-200, model absent or
// no window field. The bearer is sent only when key != "" and redirects are
// refused so it cannot leave the origin that was asked.
func advertisedModelWindow(baseURL, key, model string) int {
	model = strings.TrimSpace(model)
	if model == "" || strings.TrimSpace(baseURL) == "" {
		return 0
	}
	req, err := http.NewRequest(http.MethodGet, strings.TrimRight(baseURL, "/")+"/models", nil)
	if err != nil {
		return 0
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	client := &http.Client{
		Timeout: 2 * time.Second,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 0
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return 0
	}
	var doc struct {
		Data []struct {
			ID               string `json:"id"`
			ContextLength    int    `json:"context_length"`
			ContextWindow    int    `json:"context_window"`
			MaxContextLength int    `json:"max_context_length"`
		} `json:"data"`
	}
	if json.Unmarshal(body, &doc) != nil {
		return 0
	}
	for _, m := range doc.Data {
		if strings.TrimSpace(m.ID) != model {
			continue
		}
		for _, w := range []int{m.ContextLength, m.ContextWindow, m.MaxContextLength} {
			if w > 0 {
				return w
			}
		}
		return 0
	}
	return 0
}

// logAgentWindow tells the operator which window the clamp and history budget
// will use; "unknown" explains a later clamp_source=window_unknown. It never
// prints credentials.
func logAgentWindow(w io.Writer, baseURL, model string, window int) {
	if window > 0 {
		fmt.Fprintf(w, "fak agent: context window %d for %s from %s/models\n", window, model, strings.TrimRight(baseURL, "/"))
		return
	}
	fmt.Fprintf(w, "fak agent: context window for %s unknown (endpoint advertises none)\n", model)
}
