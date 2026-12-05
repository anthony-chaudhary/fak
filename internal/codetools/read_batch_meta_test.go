package codetools

import (
	"strings"
	"testing"
)

func TestToolReadBatchCatalogAdvertisesFilePaths(t *testing.T) {
	for _, d := range Catalog() {
		if d.Name == ToolRead {
			if !strings.Contains(string(d.Parameters), "file_paths") {
				t.Fatal("Read catalog schema lacks file_paths")
			}
			return
		}
	}
	t.Fatal("Read missing from catalog")
}

func TestToolReadBatchMetaStaysUncached(t *testing.T) {
	m := CallMeta(ToolRead, "")
	if m["readOnlyHint"] != "true" || m["idempotentHint"] == "true" {
		t.Fatalf("Read meta = %v", m)
	}
}
