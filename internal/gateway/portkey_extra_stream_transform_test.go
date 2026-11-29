package gateway

import "testing"

func TestPortkeyExtraStreamTransform(t *testing.T) {
	tr := NewStreamChunkTransformer("anthropic", "chatcmpl-stream-1")

	c1, ok := tr.TransformChunk(ProviderChunk{EventType: "content_block_delta", TextDelta: "Hello"})
	if !ok || c1.Role != "assistant" || c1.ContentDelta != "Hello" {
		t.Fatalf("first chunk mismatch: %+v ok=%v", c1, ok)
	}

	c2, ok := tr.TransformChunk(ProviderChunk{EventType: "content_block_delta", TextDelta: " world"})
	if !ok || c2.Role != "" || c2.ContentDelta != " world" {
		t.Fatalf("second chunk mismatch: %+v ok=%v", c2, ok)
	}

	c3, ok := tr.TransformChunk(ProviderChunk{EventType: "message_stop", StopCause: "end_turn"})
	if !ok || c3.FinishReason != FinishStop {
		t.Fatalf("stop chunk mismatch: %+v ok=%v", c3, ok)
	}
}
