package agent

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
)

type AdapterRequest = adapterRequest

// ProviderAdapter converts canonical agent transcript requests and responses to and from one provider wire protocol.
type ProviderAdapter interface {
	Provider() Provider
	Endpoint(baseURL, model string) string
	Headers(apiKey string) map[string]string
	MarshalRequest(AdapterRequest) ([]byte, error)
	ParseResponse(raw []byte) (*Completion, error)
}

var (
	ErrNilProviderAdapterRegistry = errors.New("provider adapter registry is nil")
	ErrNilProviderAdapter         = errors.New("provider adapter is nil")
	ErrEmptyProviderAdapterName   = errors.New("provider adapter name must not be empty")
	ErrDuplicateProviderAdapter   = errors.New("duplicate provider adapter")
	ErrUnknownProviderAdapter     = errors.New("unknown provider adapter")
)

type ProviderAdapterRegistry struct {
	mu       sync.RWMutex
	adapters map[Provider]ProviderAdapter
}

func NewProviderAdapterRegistry() *ProviderAdapterRegistry {
	return &ProviderAdapterRegistry{
		adapters: make(map[Provider]ProviderAdapter),
	}
}

var defaultProviderAdapterRegistry = NewProviderAdapterRegistry()

func DefaultProviderAdapterRegistry() *ProviderAdapterRegistry {
	return defaultProviderAdapterRegistry
}

func (r *ProviderAdapterRegistry) Register(adapter ProviderAdapter) error {
	if r == nil {
		return ErrNilProviderAdapterRegistry
	}
	if adapter == nil {
		return ErrNilProviderAdapter
	}
	key := normalizeProviderAdapterKey(adapter.Provider())
	if key == "" {
		return ErrEmptyProviderAdapterName
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.adapters == nil {
		r.adapters = make(map[Provider]ProviderAdapter)
	}
	if _, exists := r.adapters[key]; exists {
		return fmt.Errorf("provider adapter %q: %w", key, ErrDuplicateProviderAdapter)
	}
	r.adapters[key] = adapter
	return nil
}

func (r *ProviderAdapterRegistry) Resolve(provider Provider) (ProviderAdapter, error) {
	if r == nil {
		return nil, ErrNilProviderAdapterRegistry
	}
	key := normalizeProviderAdapterKey(provider)
	if key == "" {
		return nil, fmt.Errorf("provider adapter %q: %w", provider, ErrUnknownProviderAdapter)
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	if adapter, ok := r.adapters[key]; ok {
		return adapter, nil
	}
	if canonical, ok := ParseProvider(string(key)); ok {
		if adapter, ok := r.adapters[canonical]; ok {
			return adapter, nil
		}
	}
	return nil, fmt.Errorf("provider adapter %q: %w", provider, ErrUnknownProviderAdapter)
}

func (r *ProviderAdapterRegistry) List() []Provider {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]Provider, 0, len(r.adapters))
	for k := range r.adapters {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}

func RegisterProviderAdapter(adapter ProviderAdapter) error {
	return defaultProviderAdapterRegistry.Register(adapter)
}

func ResolveProviderAdapter(provider Provider) (ProviderAdapter, error) {
	return defaultProviderAdapterRegistry.Resolve(provider)
}

func ListProviderAdapters() []Provider {
	return defaultProviderAdapterRegistry.List()
}

func normalizeProviderAdapterKey(p Provider) Provider {
	return Provider(strings.ToLower(strings.TrimSpace(string(p))))
}

func mustRegisterProviderAdapter(adapter ProviderAdapter) {
	if err := RegisterProviderAdapter(adapter); err != nil {
		panic(err)
	}
}

func allAdapterElementsMatch[T any](items []T, match func(T) bool) bool {
	if len(items) == 0 {
		return false
	}
	for _, item := range items {
		if !match(item) {
			return false
		}
	}
	return true
}
