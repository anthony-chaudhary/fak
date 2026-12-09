package policy

import "testing"

func FuzzPolicyParse(f *testing.F) {
	seeds := [][]byte{
		[]byte(`{}`),
		[]byte(`{"version":"fak-policy/v1","posture":"default_open","allow":["Read","Bash"]}`),
		[]byte(`{"version":"fak-policy/v1","posture":"fail_closed","deny":{"rm_rf":"POLICY_BLOCK"}}`),
		[]byte(`{"version":"fak-policy/v1","mount_view":[{"path":"src","mode":"ro"}]}`),
		[]byte(`{"allows":["unknown_field"]}`),
		[]byte(`{"arg_rules":[{"tool":"Bash","arg":"command","deny_regex":"rm -rf"}]}`),
		[]byte(`{"rate_limit":{"max_calls":10,"key":"trace"}}`),
		[]byte(`{"egress":{"deny_hosts":["169.254.169.254"],"restrict":true}}`),
		[]byte(`{"inline_eval":[{"interp":"tclsh","flags":["-c"]}]}`),
		[]byte(`not json at all`),
		[]byte(`null`),
	}
	for _, s := range seeds {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, raw []byte) {
		if len(raw) > 64*1024 {
			return
		}
		_, _ = ParseManifest(raw)
		_, _ = ParseRuntime(raw)
		_, _ = Parse(raw)
	})
}
