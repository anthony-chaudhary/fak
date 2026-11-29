package agent

import "encoding/json"

// UnrealPrefixMessage is one message in a staged prompt buffer.
type UnrealPrefixMessage struct {
	Role   string `json:"role"`
	CallID string `json:"call_id,omitempty"`
	Body   string `json:"body"`
}

// UnrealPrefixBuilder keeps committed prefix messages immutable across turns
// and resolves late tool results only within the uncommitted suffix.
type UnrealPrefixBuilder struct {
	CacheKey        string
	committedPrefix []UnrealPrefixMessage
	stagedSuffix    []UnrealPrefixMessage
}

func NewUnrealPrefixBuilder(cacheKey string, prefix []UnrealPrefixMessage) *UnrealPrefixBuilder {
	cp := make([]UnrealPrefixMessage, len(prefix))
	copy(cp, prefix)
	return &UnrealPrefixBuilder{
		CacheKey:        cacheKey,
		committedPrefix: cp,
	}
}

func (b *UnrealPrefixBuilder) StageMessage(msg UnrealPrefixMessage) {
	b.stagedSuffix = append(b.stagedSuffix, msg)
}

// ResolveLateResult updates a placeholder in the staged suffix only; committed
// prefix entries are never mutated.
func (b *UnrealPrefixBuilder) ResolveLateResult(callID, resolvedBody string) bool {
	for i := range b.stagedSuffix {
		if b.stagedSuffix[i].CallID == callID {
			b.stagedSuffix[i].Body = resolvedBody
			return true
		}
	}
	return false
}

// EncodeRequest deterministically serializes the cache key, committed prefix,
// and staged suffix so retries produce byte-identical request bodies.
func (b *UnrealPrefixBuilder) EncodeRequest() ([]byte, error) {
	payload := struct {
		CacheKey string                `json:"cache_key"`
		Messages []UnrealPrefixMessage `json:"messages"`
	}{
		CacheKey: b.CacheKey,
		Messages: append(append([]UnrealPrefixMessage(nil), b.committedPrefix...), b.stagedSuffix...),
	}
	return json.Marshal(payload)
}
