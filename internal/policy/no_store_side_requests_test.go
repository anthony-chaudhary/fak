package policy

import "testing"

func TestResolvePromptCacheAccess(t *testing.T) {
	cases := []struct {
		name      string
		raw       string
		wantRead  bool
		wantWrite bool
		wantPol   PromptCachePolicy
		wantErr   bool
	}{
		{name: "empty defaults to read_write", raw: "", wantRead: true, wantWrite: true, wantPol: PromptCacheDefault},
		{name: "default explicit", raw: "default", wantRead: true, wantWrite: true, wantPol: PromptCacheDefault},
		{name: "no_store allows read blocks write", raw: "no_store", wantRead: true, wantWrite: false, wantPol: PromptCacheNoStore},
		{name: "no_store case insensitive", raw: " NO_STORE ", wantRead: true, wantWrite: false, wantPol: PromptCacheNoStore},
		{name: "bypass disables read and write", raw: "bypass", wantRead: false, wantWrite: false, wantPol: PromptCacheBypass},
		{name: "invalid policy errors", raw: "write_only", wantErr: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ResolvePromptCacheAccess(tc.raw)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error for %q", tc.raw)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got.Policy != tc.wantPol || got.AllowRead != tc.wantRead || got.AllowWrite != tc.wantWrite {
				t.Fatalf("got %+v, want policy=%s read=%v write=%v", got, tc.wantPol, tc.wantRead, tc.wantWrite)
			}
		})
	}
}
