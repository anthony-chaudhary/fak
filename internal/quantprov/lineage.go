package quantprov

import (
	"encoding/json"
	"fmt"
	"strings"
)

const LineageMetadataKey = "fak.edit.lineage"

func EncodeRecord(r Record) (string, error) {
	if r.Schema == "" {
		r.Schema = ContractVersion
	}
	b, err := json.Marshal(r)
	if err != nil {
		return "", fmt.Errorf("quantprov: encode lineage: %w", err)
	}
	return string(b), nil
}

func DecodeRecord(raw string) (Record, error) {
	if strings.TrimSpace(raw) == "" {
		return Record{}, fmt.Errorf("quantprov: empty lineage record")
	}
	var r Record
	if err := json.Unmarshal([]byte(raw), &r); err != nil {
		return Record{}, fmt.Errorf("quantprov: decode lineage: %w", err)
	}
	return r, nil
}
