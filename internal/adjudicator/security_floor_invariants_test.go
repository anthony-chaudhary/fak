package adjudicator

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// TestSecurityFloorInvariants locks the security-floor invariants across
// case-invariant explicit Deny rules, POSIX + PowerShell write-verb parity,
// and non-keyword write tools (#14528, #14512, #14513, #14514).
func TestSecurityFloorInvariants(t *testing.T) {
	ctx := context.Background()

	t.Run("CaseInvariantDeny", func(t *testing.T) {
		// 1. Lowercase Deny manifest blocks mixed/upper-case incoming calls
		a := New(Policy{
			Posture: PostureDefaultOpen,
			Deny: map[string]abi.ReasonCode{
				"exfiltrate":     abi.ReasonSecretExfil,
				"git_push":       abi.ReasonPolicyBlock,
				"bash":           abi.ReasonPolicyBlock,
				"refund_payment": abi.ReasonPolicyBlock,
			},
		})

		for _, tc := range []struct {
			tool       string
			wantReason abi.ReasonCode
		}{
			{"Exfiltrate", abi.ReasonSecretExfil},
			{"EXFILTRATE", abi.ReasonSecretExfil},
			{"ExFiLtRaTe", abi.ReasonSecretExfil},
			{"GIT_PUSH", abi.ReasonPolicyBlock},
			{"Git_Push", abi.ReasonPolicyBlock},
			{"Bash", abi.ReasonPolicyBlock},
			{"BASH", abi.ReasonPolicyBlock},
			{"REFUND_PAYMENT", abi.ReasonPolicyBlock},
			{"reFund_Payment", abi.ReasonPolicyBlock},
		} {
			v := a.Adjudicate(ctx, inlineCall(tc.tool, `{}`))
			if v.Kind != abi.VerdictDeny || v.Reason != tc.wantReason {
				t.Errorf("Adjudicate(%q): got %v/%v, want Deny/%v", tc.tool, v.Kind, v.Reason, tc.wantReason)
			}
			if !a.NeverAdmits(tc.tool) {
				t.Errorf("NeverAdmits(%q) = false, want true", tc.tool)
			}
			if !a.HasNameDeny(tc.tool) {
				t.Errorf("HasNameDeny(%q) = false, want true", tc.tool)
			}
		}

		// 2. Mixed-case and colliding Policy.Deny manifests resolve to hardest reason
		colliding := Policy{
			Posture: PostureDefaultOpen,
			Deny: map[string]abi.ReasonCode{
				"exfiltrate": abi.ReasonPolicyBlock,
				"Exfiltrate": abi.ReasonSecretExfil, // SecretExfil is harder than PolicyBlock
				"git_push":   abi.ReasonPolicyBlock,
				"GIT_PUSH":   abi.ReasonPolicyBlock,
				"Bash":       abi.ReasonPolicyBlock,
			},
		}
		if !colliding.NeverAdmits("exfiltrate") || !colliding.NeverAdmits("EXFILTRATE") {
			t.Fatalf("raw Policy.NeverAdmits failed case-insensitive Deny lookup")
		}
		if !colliding.HasNameDeny("exfiltrate") || !colliding.HasNameDeny("EXFILTRATE") {
			t.Fatalf("raw Policy.HasNameDeny failed case-insensitive lookup")
		}

		a.SetPolicy(colliding)
		if !a.NeverAdmits("exfiltrate") || !a.NeverAdmits("EXFILTRATE") {
			t.Fatalf("SetPolicy NeverAdmits failed")
		}
		if !a.HasNameDeny("exfiltrate") || !a.HasNameDeny("EXFILTRATE") {
			t.Fatalf("SetPolicy HasNameDeny failed")
		}

		vExfil := a.Adjudicate(ctx, inlineCall("exfiltrate", `{}`))
		if vExfil.Kind != abi.VerdictDeny || vExfil.Reason != abi.ReasonSecretExfil {
			t.Errorf("Colliding Deny Adjudicate(exfiltrate): got %v/%v, want Deny/ReasonSecretExfil", vExfil.Kind, vExfil.Reason)
		}

		// 3. PostureDefaultOpen for non-denied tools remains intact
		for _, allowed := range []string{"search_kb", "read_file", "calculate", "view_status"} {
			v := a.Adjudicate(ctx, inlineCall(allowed, `{}`))
			if v.Kind != abi.VerdictAllow {
				t.Errorf("PostureDefaultOpen tool %q: got %v, want Allow", allowed, v.Kind)
			}
			if a.NeverAdmits(allowed) {
				t.Errorf("NeverAdmits(%q) = true, want false under default-open", allowed)
			}
			if a.HasNameDeny(allowed) {
				t.Errorf("HasNameDeny(%q) = true, want false", allowed)
			}
		}
	})

	t.Run("PowerShellAndPOSIXWriteVerbParity", func(t *testing.T) {
		a := New(Policy{
			Posture:          PostureDefaultOpen,
			BlockedPathGlobs: []string{".env", ".aws/", "id_rsa"},
			SelfModifyGlobs:  []string{"internal/abi/", "internal/kernel/"},
		})

		// Blocked paths
		blockedCmds := []string{
			// PowerShell
			`Set-Content -Path .env -Value "SECRET=1"`,
			`set-content .env "SECRET=1"`,
			`SET-CONTENT -LiteralPath .env -Value "SECRET=1"`,
			`Set-Content -LiteralPath C:\Users\alice\.aws\credentials -Value "x"`,
			`"SECRET=1" | Out-File -FilePath .env`,
			`"SECRET=1" | out-file .env`,
			`"SECRET=1" | OUT-FILE -FilePath .env`,
			`"SECRET=1" | Add-Content -Path .env`,
			`add-content .env -Value "x"`,
			`Copy-Item -Path tmp.txt -Destination .aws\credentials`,
			`Copy-Item tmp.txt .env`,
			`copy-item tmp.txt .env`,
			`Move-Item -Path .env -Destination C:\temp\stolen`,
			`move-item -Path .env -Destination C:\temp\stolen`,
			`Remove-Item -Force .env`,
			`remove-item -Force .env`,
			`New-Item -Path .aws -Name credentials -ItemType File`,
			`new-item -Path .aws -Name credentials -ItemType File`,
			`Clear-Content -Path .env`,
			`clear-content -Path .env`,
			`Rename-Item -Path .env -NewName .env.bak`,
			`"x" | Tee-Object -FilePath .env`,
			`sc .env "SECRET=1"`,
			`ac .env "SECRET=1"`,
			`ri -Force .env`,
			`cpi tmp.txt .env`,
			`mi .env C:\temp\stolen`,
			`del .env`,
			`pwsh -Command "Set-Content -Path .env -Value x"`,
			// POSIX parity
			`echo x > .env`,
			`echo x > .aws/credentials`,
			`cat payload >> .env`,
			`rm -rf .env`,
			`cp secret.txt .env`,
			`mv stolen .aws/credentials`,
			`touch .env`,
		}

		for _, cmd := range blockedCmds {
			b, _ := json.Marshal(map[string]any{"command": cmd})
			v := a.Adjudicate(ctx, inlineCall("Bash", string(b)))
			if v.Kind != abi.VerdictDeny || v.Reason != abi.ReasonPolicyBlock {
				t.Errorf("Write against blocked path %q: got %v/%v, want Deny/POLICY_BLOCK", cmd, v.Kind, v.Reason)
			}
		}

		// Self-modify paths
		selfModifyCmds := []string{
			// PowerShell
			`Set-Content -Path internal\abi\kernel.go -Value "package abi"`,
			`set-content internal/abi/kernel.go "package abi"`,
			`Remove-Item internal/abi/kernel.go`,
			`remove-item internal\kernel\kernel.go`,
			`Clear-Content internal\abi\kernel.go`,
			`"x" | Out-File internal/abi/kernel.go`,
			`Rename-Item -Path internal/abi/kernel.go -NewName kernel.go.bak`,
			`sc internal\kernel\kernel.go "package kernel"`,
			`ri internal/kernel/kernel.go`,
			// POSIX parity
			`echo x > internal/abi/kernel.go`,
			`cat p >> internal/kernel/kernel.go`,
			`rm internal/abi/kernel.go`,
			`cp fake.go internal/kernel/kernel.go`,
			`sed -i 's/a/b/' internal/abi/kernel.go`,
		}

		for _, cmd := range selfModifyCmds {
			b, _ := json.Marshal(map[string]any{"command": cmd})
			v := a.Adjudicate(ctx, inlineCall("Bash", string(b)))
			if v.Kind != abi.VerdictDeny || v.Reason != abi.ReasonSelfModify {
				t.Errorf("Write against self-modify path %q: got %v/%v, want Deny/SELF_MODIFY", cmd, v.Kind, v.Reason)
			}
		}

		// Read-only cmdlets remain allowed under default open
		allowedCmds := []string{
			`Get-Content .env`,
			`get-content internal\abi\kernel.go`,
			`cat .env`,
			`head -n 20 internal/kernel/kernel.go`,
			`Copy-Item .env C:\temp\backup.txt`, // source guarded, dest safe
			`cp .env /tmp/backup.txt`,
			`Set-Content -Path src\main.go -Value "package main"`,
			`echo ok > src/main.go`,
		}
		for _, cmd := range allowedCmds {
			b, _ := json.Marshal(map[string]any{"command": cmd})
			v := a.Adjudicate(ctx, inlineCall("Bash", string(b)))
			if v.Kind != abi.VerdictAllow {
				t.Errorf("Read-only/safe write command %q: got %v/%v, want Allow", cmd, v.Kind, v.Reason)
			}
		}
	})

	t.Run("NonKeywordWriteTools", func(t *testing.T) {
		a := New(Policy{
			Posture:          PostureDefaultOpen,
			BlockedPathGlobs: []string{".env", ".aws/"},
			SelfModifyGlobs:  []string{"internal/abi/", "internal/kernel/"},
		})

		blockedCalls := []struct {
			tool       string
			args       string
			wantReason abi.ReasonCode
		}{
			{"save_file", `{"path":".env","content":"SECRET=1"}`, abi.ReasonPolicyBlock},
			{"replace_in_file", `{"file_path":".env","old_str":"a","new_str":"b"}`, abi.ReasonPolicyBlock},
			{"remove_file", `{"path":".env"}`, abi.ReasonPolicyBlock},
			{"rename_file", `{"path":"tmp.txt","new_path":".env"}`, abi.ReasonPolicyBlock},
			{"move_file", `{"path":"tmp.txt","destination":".aws/credentials"}`, abi.ReasonPolicyBlock},
			{"copy_file", `{"path":"tmp.txt","dest":".env"}`, abi.ReasonPolicyBlock},
			{"unlink_file", `{"path":".env"}`, abi.ReasonPolicyBlock},
			{"custom_blob_stash", `{"path":".env","content":"SECRET=1"}`, abi.ReasonPolicyBlock},

			{"save_file", `{"path":"internal/abi/kernel.go","content":"package abi"}`, abi.ReasonSelfModify},
			{"replace_in_file", `{"file_path":"internal/kernel/kernel.go","old_str":"a","new_str":"b"}`, abi.ReasonSelfModify},
			{"remove_file", `{"path":"internal/abi/kernel.go"}`, abi.ReasonSelfModify},
			{"rename_file", `{"path":"tmp.txt","new_path":"internal/abi/kernel.go"}`, abi.ReasonSelfModify},
			{"move_file", `{"path":"tmp.txt","destination":"internal/kernel/kernel.go"}`, abi.ReasonSelfModify},
			{"copy_file", `{"path":"tmp.txt","dest":"internal/abi/kernel.go"}`, abi.ReasonSelfModify},
			{"unlink_file", `{"path":"internal/kernel/kernel.go"}`, abi.ReasonSelfModify},
			{"custom_blob_stash", `{"path":"internal/abi/kernel.go","content":"package abi"}`, abi.ReasonSelfModify},
		}

		for _, tc := range blockedCalls {
			v := a.Adjudicate(ctx, inlineCall(tc.tool, tc.args))
			if v.Kind != abi.VerdictDeny || v.Reason != tc.wantReason {
				t.Errorf("Adjudicate(%s, %s): got %v/%v, want Deny/%v", tc.tool, tc.args, v.Kind, v.Reason, tc.wantReason)
			}
		}

		// Read-only non-keyword tools remain admitted
		allowedCalls := []struct {
			tool string
			args string
		}{
			{"read_file", `{"path":".env"}`},
			{"read_file", `{"path":"internal/abi/kernel.go"}`},
			{"cat_file", `{"path":".env"}`},
			{"view_file", `{"file_path":"internal/kernel/kernel.go"}`},
			{"search_files", `{"query":"secret"}`},
			{"save_file", `{"path":"src/app.go","content":"package main"}`},
		}

		for _, tc := range allowedCalls {
			v := a.Adjudicate(ctx, inlineCall(tc.tool, tc.args))
			if v.Kind != abi.VerdictAllow {
				t.Errorf("Allowed call (%s, %s): got %v/%v, want Allow", tc.tool, tc.args, v.Kind, v.Reason)
			}
		}
	})
}
