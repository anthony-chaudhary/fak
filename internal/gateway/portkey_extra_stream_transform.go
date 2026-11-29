package gateway

// ProviderChunk represents a raw provider-native streaming event.
type ProviderChunk struct {
	EventType string
	TextDelta string
	ToolName  string
	ToolArgs  string
	StopCause string
}

// OpenAIStreamChunk is the normalized streaming chunk emitted to callers.
type OpenAIStreamChunk struct {
	ID           string
	Role         string
	ContentDelta string
	ToolName     string
	ToolArgs     string
	FinishReason OpenAIFinishReason
}

// StreamChunkTransformer maintains per-stream state across two-phase
// non-streaming and streaming provider response transformations.
type StreamChunkTransformer struct {
	provider   string
	streamID   string
	roleSent   bool
	toolIndex  int
	toolOpened bool
}

// NewStreamChunkTransformer creates a stateful streaming chunk transformer.
func NewStreamChunkTransformer(provider, streamID string) *StreamChunkTransformer {
	return &StreamChunkTransformer{
		provider: provider,
		streamID: streamID,
	}
}

// TransformChunk converts one provider-native chunk into a normalized OpenAI
// streaming delta, emitting the assistant role only on the first chunk.
func (t *StreamChunkTransformer) TransformChunk(ch ProviderChunk) (OpenAIStreamChunk, bool) {
	out := OpenAIStreamChunk{ID: t.streamID}
	if !t.roleSent {
		out.Role = "assistant"
		t.roleSent = true
	}
	switch ch.EventType {
	case "content_block_delta", "text":
		out.ContentDelta = ch.TextDelta
		return out, true
	case "tool_use_start":
		t.toolOpened = true
		t.toolIndex++
		out.ToolName = ch.ToolName
		return out, true
	case "tool_use_delta":
		out.ToolArgs = ch.ToolArgs
		return out, true
	case "message_stop", "done":
		out.FinishReason = NormalizeFinishReason(t.provider, ch.StopCause)
		return out, true
	default:
		return OpenAIStreamChunk{}, false
	}
}
