package providerjobaccounting

import (
	"bytes"
	"os"
	"testing"
)

func TestBenchmarkProviderJobAccountingSanity(t *testing.T) {
	fixturePath := docsPath("standards", "fixtures", "provider-job-accounting-gpt56-sol-api.jsonl")
	data, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	records, err := ReadLedger(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("read ledger: %v", err)
	}
	if err := ValidateLedger(records); err != nil {
		t.Fatalf("validate ledger error: %v", err)
	}
}

func BenchmarkProviderJobAccounting(b *testing.B) {
	fixturePath := docsPath("standards", "fixtures", "provider-job-accounting-gpt56-sol-api.jsonl")
	data, err := os.ReadFile(fixturePath)
	if err != nil {
		b.Fatalf("read fixture: %v", err)
	}

	b.ReportAllocs()
	b.ResetTimer()

	for i := 0; i < b.N; i++ {
		records, err := ReadLedger(bytes.NewReader(data))
		if err != nil {
			b.Fatalf("read ledger: %v", err)
		}
		if err := ValidateLedger(records); err != nil {
			b.Fatalf("validate ledger error: %v", err)
		}
	}
}
