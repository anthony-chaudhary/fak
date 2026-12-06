package ctxmmu

import "testing"

func TestTieredCacheUsesBytesPerF16Default(t *testing.T) {
	buf := NewCacheBuffer(4, 8, 0)
	if buf.BytesPerTok != BytesPerF16 {
		t.Fatalf("CacheBuffer.BytesPerTok = %d, want %d", buf.BytesPerTok, BytesPerF16)
	}

	entry := PromptEntry{Tokens: []int{1, 2, 3}}
	if got, want := entry.ByteSize(), int64(3*BytesPerF16); got != want {
		t.Fatalf("PromptEntry.ByteSize() = %d, want %d", got, want)
	}

	c1 := NewTieredPromptCache(TieredCacheConfig{})
	if c1.config.BytesPerTok != BytesPerF16 {
		t.Fatalf("NewTieredPromptCache BytesPerTok = %d, want %d", c1.config.BytesPerTok, BytesPerF16)
	}

	c2 := NewTieredPromptCacheWithMaxTokens(1024)
	if c2.config.BytesPerTok != BytesPerF16 {
		t.Fatalf("NewTieredPromptCacheWithMaxTokens BytesPerTok = %d, want %d", c2.config.BytesPerTok, BytesPerF16)
	}

	c3 := DefaultTieredPromptCache()
	if c3.config.BytesPerTok != BytesPerF16 {
		t.Fatalf("DefaultTieredPromptCache BytesPerTok = %d, want %d", c3.config.BytesPerTok, BytesPerF16)
	}
}
