package quantprov

import (
	"reflect"
	"testing"
)

func sampleLineageRecord() Record {
	return Record{
		SourceModel:         "example/model",
		SourceRevision:      "rev-1",
		SourceDigest:        "sha256:aaa",
		ArtifactDigest:      "sha256:bbb",
		Quantizer:           "example-quantizer",
		QuantizerVersion:    "1.2.0",
		CalibrationIdentity: "cal-v1",
		Format:              "example-format",
		Parameters:          map[string]string{"bits": "4"},
		License:             "Apache-2.0",
		ConversionChain: []ConversionStep{
			{
				Tool:         "fak-edit",
				ToolVersion:  "0.1.0",
				InputDigest:  "sha256:aaa",
				OutputDigest: "sha256:bbb",
			},
		},
	}
}

func TestLineageEncodeDecodeAndVerify(t *testing.T) {
	if LineageMetadataKey != "fak.edit.lineage" {
		t.Fatalf("unexpected LineageMetadataKey %q", LineageMetadataKey)
	}
	rec := sampleLineageRecord()
	encoded, err := EncodeRecord(rec)
	if err != nil {
		t.Fatalf("EncodeRecord: %v", err)
	}
	res, err := ParseAndVerify([]byte(encoded), support)
	if err != nil {
		t.Fatalf("ParseAndVerify: %v", err)
	}
	if res.Confidence != ConfidenceConfirmed || res.Reason != ReasonConfirmed {
		t.Fatalf("got %s/%s (%s), want %s/%s", res.Confidence, res.Reason, res.Detail, ConfidenceConfirmed, ReasonConfirmed)
	}
	decoded, err := DecodeRecord(encoded)
	if err != nil {
		t.Fatalf("DecodeRecord: %v", err)
	}
	want := rec
	want.Schema = ContractVersion
	if !reflect.DeepEqual(decoded, want) {
		t.Fatalf("decoded mismatch: got %#v want %#v", decoded, want)
	}
}

func TestLineageDecodeErrors(t *testing.T) {
	if _, err := DecodeRecord("   "); err == nil {
		t.Fatal("expected error for empty lineage")
	}
	if _, err := DecodeRecord("{bad"); err == nil {
		t.Fatal("expected error for malformed json")
	}
}
