package cachemeta

import "testing"

func TestTransferChannelEnvWiring(t *testing.T) {
	if got := NewTransferChannelFromEnv(); got != nil {
		t.Fatalf("expected nil when FAK_CACHEMETA_TRANSFER_CHANNEL is unset")
	}
	t.Setenv("FAK_CACHEMETA_TRANSFER_CHANNEL", "1")
	ch := NewTransferChannelFromEnv()
	if ch == nil || ch.Mode() != TransferModePaired {
		t.Fatalf("expected paired channel, got %v", ch)
	}
	reqs := []TransferSpanRequest{{SpanDigest: "s1", Bytes: 64}}
	res, err := ExecuteKVTransferChannel(ch, KVOffload, reqs)
	if err != nil || len(res) != 1 {
		t.Fatalf("ExecuteKVTransferChannel(KVOffload) = %v, %v", res, err)
	}
	t.Setenv("FAK_CACHEMETA_TRANSFER_CHANNEL", "one_sided")
	ch2 := NewTransferChannelFromEnv()
	if ch2 == nil || ch2.Mode() != TransferModeOneSided {
		t.Fatalf("expected one_sided channel, got %v", ch2)
	}
	res2, err := ExecuteKVTransferChannel(ch2, KVRestore, reqs)
	if err != nil || len(res2) != 1 {
		t.Fatalf("ExecuteKVTransferChannel(KVRestore) = %v, %v", res2, err)
	}
}
