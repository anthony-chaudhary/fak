package ctxmmu_test

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func TestHotPathNext100Bug44_TenantQuotaDoubleSubtract(t *testing.T) {
	cache := ctxmmu.NewTieredPromptCache(ctxmmu.TieredCacheConfig{
		BytesPerTok:       1,
		TenantQuotaPolicy: ctxmmu.TenantQuotaEvict,
	})
	if err := cache.SetTenantQuotaBytes("t1", 100); err != nil {
		t.Fatalf("SetTenantQuotaBytes: %v", err)
	}
	tokens1 := make([]int, 50)
	for i := range tokens1 {
		tokens1[i] = i + 1
	}
	tokens2 := make([]int, 50)
	for i := range tokens2 {
		tokens2[i] = i + 100
	}
	if _, _, err := cache.PutWithIDForTenant("t1", "e1", ctxmmu.RoleUser, tokens1, nil); err != nil {
		t.Fatalf("put e1: %v", err)
	}
	if _, _, err := cache.PutWithIDForTenant("t1", "e2", ctxmmu.RoleUser, tokens2, nil); err != nil {
		t.Fatalf("put e2: %v", err)
	}
	newTokens := make([]int, 80)
	for i := range newTokens {
		newTokens[i] = i + 200
	}
	if _, _, err := cache.PutWithIDForTenant("t1", "e1", ctxmmu.RoleUser, newTokens, nil); err != nil {
		t.Fatalf("put e1 replace: %v", err)
	}
	if got := cache.TenantBytes("t1"); got > 100 {
		t.Fatalf("TenantBytes(t1) = %d, want <= 100", got)
	}
}
