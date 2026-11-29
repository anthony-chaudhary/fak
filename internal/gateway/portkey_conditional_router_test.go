package gateway

import "testing"

func TestPortkeyConditionalRouter(t *testing.T) {
	routes := []ConditionalRoute{
		{
			Name:     "vip-long-context",
			TargetID: "target-h200",
			Predicate: RoutePredicate{
				And: []RoutePredicate{
					{Field: "metadata.tier", Op: OpIn, Value: []string{"gold", "platinum"}},
					{Field: "params.max_tokens", Op: OpGte, Value: 4096},
				},
			},
		},
		{
			Name:      "chat-regex",
			TargetID:  "target-chat",
			Predicate: RoutePredicate{Field: "url", Op: OpRegex, Value: `^/v1/chat/`},
		},
	}

	target, name, err := SelectConditionalRoute(RouteContext{
		URL:      "/v1/chat/completions",
		Metadata: map[string]any{"tier": "platinum"},
		Params:   map[string]any{"max_tokens": 8192},
	}, routes, "default")
	if err != nil {
		t.Fatalf("SelectConditionalRoute: %v", err)
	}
	if target != "target-h200" || name != "vip-long-context" {
		t.Fatalf("got (%q, %q), want (target-h200, vip-long-context)", target, name)
	}

	target, name, err = SelectConditionalRoute(RouteContext{
		URL:      "/v1/chat/completions",
		Metadata: map[string]any{"tier": "free"},
		Params:   map[string]any{"max_tokens": 512},
	}, routes, "default")
	if err != nil {
		t.Fatalf("SelectConditionalRoute: %v", err)
	}
	if target != "target-chat" || name != "chat-regex" {
		t.Fatalf("got (%q, %q), want (target-chat, chat-regex)", target, name)
	}

	target, name, err = SelectConditionalRoute(RouteContext{URL: "/v1/embeddings"}, routes, "default")
	if err != nil {
		t.Fatalf("SelectConditionalRoute: %v", err)
	}
	if target != "default" || name != "" {
		t.Fatalf("got (%q, %q), want (default, empty)", target, name)
	}
}
