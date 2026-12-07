package sessionref

import (
	"context"
	"testing"
)

func TestPublishSessionAppliesDefaultTTL(t *testing.T) {
	t.Parallel()
	if DefaultSessionTTLSeconds <= 0 {
		t.Fatalf("DefaultSessionTTLSeconds = %d, want > 0", DefaultSessionTTLSeconds)
	}

	var gotDefault SessionDescriptor
	if _, err := PublishSession(context.Background(), SessionDescriptor{ID: "sess-default-ttl"}, func(ctx context.Context, ref string, v any) (string, error) {
		gotDefault = v.(SessionDescriptor)
		return ref, nil
	}); err != nil {
		t.Fatalf("PublishSession default ttl: %v", err)
	}
	if gotDefault.TTLSecs != DefaultSessionTTLSeconds {
		t.Fatalf("default TTLSecs = %d, want %d", gotDefault.TTLSecs, DefaultSessionTTLSeconds)
	}

	var gotExplicit SessionDescriptor
	if _, err := PublishSession(context.Background(), SessionDescriptor{ID: "sess-explicit-ttl", TTLSecs: 120}, func(ctx context.Context, ref string, v any) (string, error) {
		gotExplicit = v.(SessionDescriptor)
		return ref, nil
	}); err != nil {
		t.Fatalf("PublishSession explicit ttl: %v", err)
	}
	if gotExplicit.TTLSecs != 120 {
		t.Fatalf("explicit TTLSecs = %d, want 120", gotExplicit.TTLSecs)
	}
}
