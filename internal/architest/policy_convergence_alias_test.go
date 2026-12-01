package architest

import (
	"go/parser"
	"go/token"
	"testing"
)

// TestAbiImportNamesResolvesImportPath (#3948): the gate discovery matches the selector
// that the internal/abi import binds, resolved from the import path. An aliased import
// is recognized under its alias, a plain one under "abi", and imports that only merely
// look like abi (a sibling package, a blank or dot import) bind no selector at all.
func TestAbiImportNamesResolvesImportPath(t *testing.T) {
	cases := []struct {
		name string
		src  string
		want []string
	}{
		{"plain", `package p
import "github.com/anthony-chaudhary/fak/internal/abi"`, []string{"abi"}},
		{"alias", `package p
import fakabi "github.com/anthony-chaudhary/fak/internal/abi"`, []string{"fakabi"}},
		{"blank", `package p
import _ "github.com/anthony-chaudhary/fak/internal/abi"`, nil},
		{"dot", `package p
import . "github.com/anthony-chaudhary/fak/internal/abi"`, nil},
		{"sibling", `package p
import "github.com/anthony-chaudhary/fak/internal/abifoo"`, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			file, err := parser.ParseFile(token.NewFileSet(), "x.go", tc.src, parser.ImportsOnly)
			if err != nil {
				t.Fatalf("parse: %v", err)
			}
			got := abiImportNames(file)
			if len(got) != len(tc.want) {
				t.Fatalf("abiImportNames = %v, want %v", got, tc.want)
			}
			for _, name := range tc.want {
				if !got[name] {
					t.Fatalf("abiImportNames = %v, missing %q", got, name)
				}
			}
		})
	}
}
