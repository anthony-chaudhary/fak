package agent

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
)

type stubCustomProviderAdapter struct {
	provider Provider
}

func (a stubCustomProviderAdapter) Provider() Provider { return a.provider }

func (a stubCustomProviderAdapter) Endpoint(baseURL, model string) string {
	return joinEndpoint(baseURL, "/v1/custom/"+model)
}

func (a stubCustomProviderAdapter) Headers(apiKey string) map[string]string {
	return jsonAuthHeaders(apiKey, "X-Custom-Key", apiKey)
}

func (a stubCustomProviderAdapter) MarshalRequest(r AdapterRequest) ([]byte, error) {
	payload := struct {
		Provider string    `json:"provider"`
		Model    string    `json:"model"`
		Messages []Message `json:"messages"`
	}{
		Provider: string(a.provider),
		Model:    r.Model,
		Messages: r.Messages,
	}
	return json.Marshal(payload)
}

func (a stubCustomProviderAdapter) ParseResponse(raw []byte) (*Completion, error) {
	var wire struct {
		Reply  string    `json:"reply"`
		Model  string    `json:"model"`
		Tokens int       `json:"tokens"`
		Error  *apiError `json:"error"`
	}
	if err := json.Unmarshal(raw, &wire); err != nil {
		return nil, err
	}
	if wire.Error != nil {
		return nil, fmt.Errorf("api error: %s", wire.Error.Message)
	}
	return &Completion{
		Message:      Message{Role: RoleAssistant, Content: wire.Reply},
		FinishReason: "stop",
		Model:        wire.Model,
		Usage:        Usage{PromptTokens: 1, CompletionTokens: wire.Tokens, TotalTokens: 1 + wire.Tokens},
	}, nil
}

func unregisterDefaultProviderAdapterForTest(t *testing.T, provider Provider) {
	t.Helper()
	t.Cleanup(func() {
		key := normalizeProviderAdapterKey(provider)
		defaultProviderAdapterRegistry.mu.Lock()
		delete(defaultProviderAdapterRegistry.adapters, key)
		defaultProviderAdapterRegistry.mu.Unlock()
	})
}

// fak-test:runtime fast est=15ms lane=default
func TestProviderAdapterRegistry(t *testing.T) {
	t.Run("default_registry_resolves_builtin_anthropic_and_gemini", func(t *testing.T) {
		listed := ListProviderAdapters()
		if !slices.IsSorted(listed) {
			t.Fatalf("ListProviderAdapters() not sorted: %v", listed)
		}
		for _, want := range []Provider{ProviderAnthropic, ProviderGemini} {
			if !slices.Contains(listed, want) {
				t.Fatalf("ListProviderAdapters() = %v, missing %q", listed, want)
			}
		}

		for _, query := range []struct {
			input Provider
			want  Provider
		}{
			{ProviderAnthropic, ProviderAnthropic},
			{"claude", ProviderAnthropic},
			{"  Anthropic  ", ProviderAnthropic},
			{ProviderGemini, ProviderGemini},
			{"google", ProviderGemini},
			{"  GEMINI  ", ProviderGemini},
		} {
			got, err := ResolveProviderAdapter(query.input)
			if err != nil {
				t.Fatalf("ResolveProviderAdapter(%q) error = %v", query.input, err)
			}
			if got.Provider() != query.want {
				t.Fatalf("ResolveProviderAdapter(%q).Provider() = %q, want %q", query.input, got.Provider(), query.want)
			}
			var ta TranscriptAdapter = got
			if ta.Provider() != query.want {
				t.Fatalf("TranscriptAdapter.Provider() = %q, want %q", ta.Provider(), query.want)
			}
		}
	})

	t.Run("isolated_and_global_registration_across_three_providers", func(t *testing.T) {
		reg := NewProviderAdapterRegistry()
		custom := stubCustomProviderAdapter{provider: Provider("custom-wire")}

		for _, adapter := range []ProviderAdapter{
			NewGeminiProviderAdapter(),
			custom,
			NewAnthropicProviderAdapter(AnthropicAuthAuto),
		} {
			if err := reg.Register(adapter); err != nil {
				t.Fatalf("reg.Register(%q): %v", adapter.Provider(), err)
			}
		}

		wantList := []Provider{ProviderAnthropic, Provider("custom-wire"), ProviderGemini}
		if got := reg.List(); !slices.Equal(got, wantList) {
			t.Fatalf("reg.List() = %v, want %v", got, wantList)
		}

		resolvedCustom, err := reg.Resolve("  CUSTOM-WIRE ")
		if err != nil {
			t.Fatalf("reg.Resolve(CUSTOM-WIRE): %v", err)
		}
		if got, want := resolvedCustom.Endpoint("https://example.test/", "m1"), "https://example.test/v1/custom/m1"; got != want {
			t.Fatalf("custom Endpoint = %q, want %q", got, want)
		}
		if got := resolvedCustom.Headers("secret")["X-Custom-Key"]; got != "secret" {
			t.Fatalf("custom Headers X-Custom-Key = %q, want secret", got)
		}
		reqBytes, err := resolvedCustom.MarshalRequest(AdapterRequest{
			Model:    "m1",
			Messages: []Message{{Role: RoleUser, Content: "ping"}},
		})
		if err != nil {
			t.Fatalf("custom MarshalRequest: %v", err)
		}
		if !strings.Contains(string(reqBytes), `"provider":"custom-wire"`) || !strings.Contains(string(reqBytes), `"content":"ping"`) {
			t.Fatalf("unexpected custom MarshalRequest payload: %s", reqBytes)
		}
		comp, err := resolvedCustom.ParseResponse([]byte(`{"reply":"pong","model":"m1","tokens":4}`))
		if err != nil {
			t.Fatalf("custom ParseResponse: %v", err)
		}
		if comp.Message.Content != "pong" || comp.Usage.TotalTokens != 5 {
			t.Fatalf("unexpected custom Completion: %+v", comp)
		}

		const globalCustom = Provider("custom-global-test")
		unregisterDefaultProviderAdapterForTest(t, globalCustom)
		if err := RegisterProviderAdapter(stubCustomProviderAdapter{provider: globalCustom}); err != nil {
			t.Fatalf("RegisterProviderAdapter(%q): %v", globalCustom, err)
		}
		if !slices.Contains(ListProviderAdapters(), globalCustom) {
			t.Fatalf("ListProviderAdapters() missing %q", globalCustom)
		}
		if got, err := ResolveProviderAdapter(globalCustom); err != nil || got.Provider() != globalCustom {
			t.Fatalf("ResolveProviderAdapter(%q) = (%v, %v)", globalCustom, got, err)
		}
	})

	t.Run("duplicate_nil_empty_and_unknown_errors", func(t *testing.T) {
		var nilReg *ProviderAdapterRegistry
		if err := nilReg.Register(NewGeminiProviderAdapter()); !errors.Is(err, ErrNilProviderAdapterRegistry) {
			t.Fatalf("nilReg.Register error = %v, want ErrNilProviderAdapterRegistry", err)
		}
		if _, err := nilReg.Resolve(ProviderGemini); !errors.Is(err, ErrNilProviderAdapterRegistry) {
			t.Fatalf("nilReg.Resolve error = %v, want ErrNilProviderAdapterRegistry", err)
		}
		if got := nilReg.List(); got != nil {
			t.Fatalf("nilReg.List() = %v, want nil", got)
		}

		var zeroReg ProviderAdapterRegistry
		if err := zeroReg.Register(nil); !errors.Is(err, ErrNilProviderAdapter) {
			t.Fatalf("Register(nil) error = %v, want ErrNilProviderAdapter", err)
		}
		if err := zeroReg.Register(stubCustomProviderAdapter{provider: "   "}); !errors.Is(err, ErrEmptyProviderAdapterName) {
			t.Fatalf("Register(empty) error = %v, want ErrEmptyProviderAdapterName", err)
		}

		if _, err := zeroReg.Resolve(ProviderAnthropic); !errors.Is(err, ErrUnknownProviderAdapter) {
			t.Fatalf("empty Resolve(anthropic) error = %v, want ErrUnknownProviderAdapter", err)
		}
		if _, err := zeroReg.Resolve("claude"); !errors.Is(err, ErrUnknownProviderAdapter) {
			t.Fatalf("empty Resolve(claude alias) error = %v, want ErrUnknownProviderAdapter", err)
		}
		if _, err := ResolveProviderAdapter("unknown-vendor-wire"); !errors.Is(err, ErrUnknownProviderAdapter) {
			t.Fatalf("ResolveProviderAdapter(unknown) error = %v, want ErrUnknownProviderAdapter", err)
		}
		if _, err := ResolveProviderAdapter("   "); !errors.Is(err, ErrUnknownProviderAdapter) {
			t.Fatalf("ResolveProviderAdapter(blank) error = %v, want ErrUnknownProviderAdapter", err)
		}

		if err := zeroReg.Register(NewAnthropicProviderAdapter(AnthropicAuthAuto)); err != nil {
			t.Fatalf("first Register(anthropic): %v", err)
		}
		if err := zeroReg.Register(NewAnthropicProviderAdapter(AnthropicAuthBearer)); !errors.Is(err, ErrDuplicateProviderAdapter) {
			t.Fatalf("duplicate Register(anthropic) error = %v, want ErrDuplicateProviderAdapter", err)
		}
		if err := RegisterProviderAdapter(NewAnthropicProviderAdapter(AnthropicAuthAuto)); !errors.Is(err, ErrDuplicateProviderAdapter) {
			t.Fatalf("default duplicate RegisterProviderAdapter(anthropic) error = %v, want ErrDuplicateProviderAdapter", err)
		}
		if err := RegisterProviderAdapter(NewGeminiProviderAdapter()); !errors.Is(err, ErrDuplicateProviderAdapter) {
			t.Fatalf("default duplicate RegisterProviderAdapter(gemini) error = %v, want ErrDuplicateProviderAdapter", err)
		}
	})

	t.Run("parity_with_existing_transcript_adapters", func(t *testing.T) {
		parallelMessages := []Message{
			{Role: RoleSystem, Content: "system rules"},
			{Role: RoleUser, Content: "check two cities"},
			{
				Role:    RoleAssistant,
				Content: "Looking up both.",
				ToolCalls: []ToolCall{
					{ID: "call_1", Type: "function", Function: Func{Name: "lookup", Arguments: `{"city":"SFO"}`}},
					{ID: "call_2", Type: "function", Function: Func{Name: "lookup", Arguments: `{"city":"NYC"}`}},
				},
			},
			{Role: RoleTool, ToolCallID: "call_1", Name: "lookup", Content: `{"temp":62}`},
			{Role: RoleTool, ToolCallID: "call_2", Name: "lookup", Content: `{"temp":48}`},
		}
		req := AdapterRequest{
			Model:       "test-model",
			Messages:    parallelMessages,
			Tools:       adapterTestTools(),
			MaxTokens:   256,
			Temperature: 0.25,
		}

		rawResponses := map[Provider]struct {
			ok    string
			err   string
			wantC int
			wantU int
		}{
			ProviderAnthropic: {
				ok:    `{"model":"claude-test","content":[{"type":"text","text":"done"},{"type":"tool_use","id":"a1","name":"lookup","input":{"city":"SFO"}}],"stop_reason":"tool_use","usage":{"input_tokens":13,"output_tokens":4,"cache_read_input_tokens":7}}`,
				err:   `{"type":"error","error":{"type":"overloaded_error","message":"upstream overloaded"}}`,
				wantC: 7,
				wantU: 13,
			},
			ProviderGemini: {
				ok:    `{"modelVersion":"gemini-test","candidates":[{"content":{"role":"model","parts":[{"text":"done"},{"functionCall":{"name":"lookup","args":{"city":"SFO"},"id":"g1"}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":13,"candidatesTokenCount":4,"totalTokenCount":17,"cachedContentTokenCount":8}}`,
				err:   `{"error":{"code":429,"message":"quota exceeded","status":"RESOURCE_EXHAUSTED"}}`,
				wantC: 8,
				wantU: 5,
			},
		}

		for _, provider := range []Provider{ProviderAnthropic, ProviderGemini} {
			regAdapter, err := ResolveProviderAdapter(provider)
			if err != nil {
				t.Fatalf("ResolveProviderAdapter(%q): %v", provider, err)
			}
			legacyAdapter, err := NewTranscriptAdapter(provider)
			if err != nil {
				t.Fatalf("NewTranscriptAdapter(%q): %v", provider, err)
			}

			if regAdapter.Provider() != legacyAdapter.Provider() {
				t.Fatalf("%s Provider() mismatch: %q vs %q", provider, regAdapter.Provider(), legacyAdapter.Provider())
			}
			if got, want := regAdapter.Endpoint("https://api.example.test/v1/", "m-1"), legacyAdapter.Endpoint("https://api.example.test/v1/", "m-1"); got != want {
				t.Fatalf("%s Endpoint mismatch: %q vs %q", provider, got, want)
			}
			for _, key := range []string{"", "sk-plain-key", "sk-ant-oat01-token"} {
				if got, want := regAdapter.Headers(key), legacyAdapter.Headers(key); !maps.Equal(got, want) {
					t.Fatalf("%s Headers(%q) = %v, want %v", provider, key, got, want)
				}
			}

			gotBody, err := regAdapter.MarshalRequest(req)
			if err != nil {
				t.Fatalf("%s regAdapter.MarshalRequest: %v", provider, err)
			}
			wantBody, err := legacyAdapter.MarshalRequest(req)
			if err != nil {
				t.Fatalf("%s legacyAdapter.MarshalRequest: %v", provider, err)
			}
			if !bytes.Equal(gotBody, wantBody) {
				t.Fatalf("%s MarshalRequest mismatch:\ngot:  %s\nwant: %s", provider, gotBody, wantBody)
			}

			fixture := rawResponses[provider]
			gotComp, err := regAdapter.ParseResponse([]byte(fixture.ok))
			if err != nil {
				t.Fatalf("%s regAdapter.ParseResponse: %v", provider, err)
			}
			wantComp, err := legacyAdapter.ParseResponse([]byte(fixture.ok))
			if err != nil {
				t.Fatalf("%s legacyAdapter.ParseResponse: %v", provider, err)
			}
			if gotComp.FinishReason != "tool_calls" || gotComp.FinishReason != wantComp.FinishReason {
				t.Fatalf("%s FinishReason = %q, want %q", provider, gotComp.FinishReason, wantComp.FinishReason)
			}
			if gotComp.Usage.CachedPromptTokens() != fixture.wantC || gotComp.Usage.UncachedPromptTokens() != fixture.wantU {
				t.Fatalf("%s token split = (cached=%d, uncached=%d), want (%d, %d)", provider, gotComp.Usage.CachedPromptTokens(), gotComp.Usage.UncachedPromptTokens(), fixture.wantC, fixture.wantU)
			}
			if _, err := regAdapter.ParseResponse([]byte(fixture.err)); err == nil {
				t.Fatalf("%s expected error envelope failure, got nil", provider)
			}
		}

		for _, scheme := range []AnthropicAuthScheme{AnthropicAuthAuto, AnthropicAuthBearer, AnthropicAuthAPIKey} {
			pa := NewAnthropicProviderAdapter(scheme)
			ta := NewAnthropicTranscriptAdapter(scheme)
			if got, want := pa.Headers("sk-ant-oat01-sub"), ta.Headers("sk-ant-oat01-sub"); !maps.Equal(got, want) {
				t.Fatalf("scheme %q Headers mismatch: %v vs %v", scheme, got, want)
			}
		}

		if got, want := NewGeminiProviderAdapter().Headers("gkey"), NewGeminiTranscriptAdapter().Headers("gkey"); !maps.Equal(got, want) {
			t.Fatalf("Gemini constructor Headers mismatch: %v vs %v", got, want)
		}
	})

	t.Run("concurrent_thread_safety", func(t *testing.T) {
		reg := NewProviderAdapterRegistry()
		if err := reg.Register(NewAnthropicProviderAdapter(AnthropicAuthAuto)); err != nil {
			t.Fatal(err)
		}
		if err := reg.Register(NewGeminiProviderAdapter()); err != nil {
			t.Fatal(err)
		}

		const workers = 24
		var wg sync.WaitGroup
		errCh := make(chan error, workers*2)
		for i := range workers {
			wg.Add(2)
			go func(id int) {
				defer wg.Done()
				p := Provider("concurrent-" + strconv.Itoa(id))
				if err := reg.Register(stubCustomProviderAdapter{provider: p}); err != nil {
					errCh <- err
					return
				}
				if _, err := reg.Resolve(p); err != nil {
					errCh <- err
				}
			}(i)
			go func() {
				defer wg.Done()
				if _, err := reg.Resolve(ProviderAnthropic); err != nil {
					errCh <- err
					return
				}
				if _, err := reg.Resolve(ProviderGemini); err != nil {
					errCh <- err
					return
				}
				if len(reg.List()) < 2 {
					errCh <- fmt.Errorf("unexpected reg.List() length")
				}
			}()
		}
		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatalf("concurrent registry error: %v", err)
		}
		if got, want := len(reg.List()), 2+workers; got != want {
			t.Fatalf("len(reg.List()) = %d, want %d", got, want)
		}
	})
}
