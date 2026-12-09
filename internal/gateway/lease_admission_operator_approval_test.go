package gateway

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
)

type approvedBashAdj struct{ approvedCmd string }

func (approvedBashAdj) Caps() []abi.Capability { return nil }
func (a approvedBashAdj) Adjudicate(ctx context.Context, call *abi.ToolCall) abi.Verdict {
	if call.Tool != "bash" {
		return (toolAdj{}).Adjudicate(ctx, call)
	}
	v := abi.Verdict{Kind: abi.VerdictAllow, By: "monitor"}
	var args map[string]any
	_ = json.Unmarshal(call.Args.Inline, &args)
	if cmd, _ := args["command"].(string); cmd == a.approvedCmd {
		v.Meta = map[string]string{
			"posture":                          adjudicator.PostureOperatorApproved,
			adjudicator.MetaOperatorApprovalID: adjudicator.OperatorApprovalID(call.Tool, args),
		}
	}
	return v
}

// fak-test:runtime fast est=1s
func TestLeaseAdmissionHonorsOperatorApproval(t *testing.T) {
	const approved = "python -c 'print(0)'"
	newTestServer(t)
	registerTestAdjudicator(t, -1, approvedBashAdj{approvedCmd: approved})
	srv, err := New(Config{EngineID: "test", Model: "test-model", VDSO: true, WorkspaceAdmission: string(WorkspaceAdmissionStrict)})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	root := t.TempDir()
	SetWorkspaceLeaseAdmissionProvider(func(context.Context) (WorkspaceLeaseAdmissionView, error) {
		return WorkspaceLeaseAdmissionView{WorkspaceRoot: root}, nil
	})
	t.Cleanup(func() { SetWorkspaceLeaseAdmissionProvider(nil) })

	ok, rpcErr := callFakAdjudicate(t, srv, `{"tool":"bash","arguments":{"command":"`+approved+`"}}`)
	if rpcErr != nil || ok.Verdict.Kind != "ALLOW" || ok.Verdict.By != "lease-admission-operator-approved" {
		t.Fatalf("approved call: response=%+v error=%+v, want ALLOW by lease-admission-operator-approved", ok, rpcErr)
	}
	if ok.Verdict.Detail["would_deny_by"] != "lease-admission" || ok.Verdict.Detail["workspace_admission"] != adjudicator.PostureOperatorApproved {
		t.Fatalf("approved call evidence = %v", ok.Verdict.Detail)
	}

	const other = "python -c 'print(1)'"
	refused, rpcErr := callFakAdjudicate(t, srv, `{"tool":"bash","arguments":{"command":"python -c 'print(1)'"}}`)
	if rpcErr != nil || refused.Verdict.Kind != "DENY" || refused.Verdict.By != "lease-admission" {
		t.Fatalf("unapproved call: response=%+v error=%+v, want DENY by lease-admission", refused, rpcErr)
	}
	want := adjudicator.OperatorApprovalID("bash", map[string]any{"command": other})
	if got := refused.Verdict.Detail[detailOperatorApprovalID]; got != want {
		t.Fatalf("unapproved lease refusal offers id %q, want %q", got, want)
	}
}

// fak-test:runtime fast est=1s
func TestLeaseAdmissionRejectsApprovalOnRestoreLeaseAuthority(t *testing.T) {
	const knownTargetCmd = "rm -rf build"
	newTestServer(t)
	registerTestAdjudicator(t, -1, approvedBashAdj{approvedCmd: knownTargetCmd})
	srv, err := New(Config{EngineID: "test", Model: "test-model", VDSO: true, WorkspaceAdmission: string(WorkspaceAdmissionStrict)})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	root := t.TempDir()
	SetWorkspaceLeaseAdmissionProvider(func(context.Context) (WorkspaceLeaseAdmissionView, error) {
		return WorkspaceLeaseAdmissionView{WorkspaceRoot: root}, nil
	})
	t.Cleanup(func() { SetWorkspaceLeaseAdmissionProvider(nil) })

	refused, rpcErr := callFakAdjudicate(t, srv, `{"tool":"bash","arguments":{"command":"`+knownTargetCmd+`"}}`)
	if rpcErr != nil || refused.Verdict.Kind != "DENY" || refused.Verdict.By != "lease-admission" {
		t.Fatalf("authority-unavailable call: response=%+v error=%+v, want DENY by lease-admission", refused, rpcErr)
	}
	if got := refused.Verdict.Detail["admission_failure"]; got != string(leaseFailureLeaseAuthorityUnavailable) {
		t.Fatalf("admission_failure = %q, want %q", got, leaseFailureLeaseAuthorityUnavailable)
	}
	if got := refused.Verdict.Detail["recovery"]; got != leaseRecoveryRestoreAuthority {
		t.Fatalf("recovery = %q, want %q", got, leaseRecoveryRestoreAuthority)
	}
	if got := refused.Verdict.Detail[detailOperatorApprovalID]; got != "" {
		t.Fatalf("RESTORE_LEASE_AUTHORITY refusal offered %s=%q, want empty", detailOperatorApprovalID, got)
	}
}

// fak-test:runtime fast est=1s
func TestLeaseAdmissionApprovalLiftableAndFailClosed(t *testing.T) {
	nonLiftable := []struct {
		reason  abi.ReasonCode
		failure leaseAdmissionFailure
	}{
		{abi.ReasonDefaultDeny, leaseFailureWorkspaceAuthorityUnavailable},
		{abi.ReasonDefaultDeny, leaseFailureWorkspaceAuthorityRead},
		{abi.ReasonDefaultDeny, leaseFailureInvalidWorkspaceRoot},
		{abi.ReasonDefaultDeny, leaseFailureWorkspaceRootCanonicalization},
		{abi.ReasonDefaultDeny, leaseFailureLeaseAuthorityUnavailable},
		{abi.ReasonDefaultDeny, leaseFailureLeaseAuthorityRead},
		{abi.ReasonDefaultDeny, leaseFailureInvalidLeaseView},
		{abi.ReasonDefaultDeny, leaseFailureInvalidWorkspaceLeaseView},
		{abi.ReasonDefaultDeny, leaseFailureInvalidLeaseTree},
		{abi.ReasonDefaultDeny, leaseFailureOutsideWorkspace},
		{abi.ReasonDefaultDeny, leaseFailureWriteTargetUnresolvable},
		{abi.ReasonLeaseHeld, leaseFailurePeerHeld},
		{abi.ReasonDefaultDeny, leaseFailureAtomicGuardUnavailable},
	}
	approvedKernel := abi.Verdict{
		Kind: abi.VerdictAllow,
		By:   "monitor",
		Meta: map[string]string{"posture": adjudicator.PostureOperatorApproved},
	}
	for _, tc := range nonLiftable {
		lease := leaseAdmissionRefusal(tc.reason, tc.failure, "denied")
		if leaseAdmissionApprovalLiftable(lease) {
			t.Fatalf("failure %q unexpectedly liftable", tc.failure)
		}
		wv := WireVerdict{Kind: "ALLOW", By: "monitor"}
		if operatorApprovedLeaseOverride(approvedKernel, &wv, lease) {
			t.Fatalf("operatorApprovedLeaseOverride lifted non-liftable failure %q", tc.failure)
		}
		offerOperatorApproval(&lease, "bash", `{"command":"rm -rf build"}`)
		if got := lease.Detail[detailOperatorApprovalID]; got != "" {
			t.Fatalf("offerOperatorApproval emitted %q for non-liftable failure %q", got, tc.failure)
		}
	}

	offerOperatorApproval(nil, "bash", `{"command":"echo hi"}`)

	for _, tc := range []struct {
		name    string
		tool    string
		rawArgs string
	}{
		{name: "empty_tool", tool: "   ", rawArgs: `{"command":"echo hi"}`},
		{name: "malformed_json", tool: "bash", rawArgs: `{"command":`},
	} {
		lease := leaseAdmissionRefusal(abi.ReasonDefaultDeny, leaseFailureUnknownFootprint, "unknown")
		offerOperatorApproval(&lease, tc.tool, tc.rawArgs)
		if got := lease.Detail[detailOperatorApprovalID]; got != "" {
			t.Fatalf("%s: offerOperatorApproval emitted %q, want empty", tc.name, got)
		}
	}

	liftable := leaseAdmissionRefusal(abi.ReasonDefaultDeny, leaseFailureUnknownFootprint, "unknown")
	offerOperatorApproval(&liftable, "bash", `{"command":"echo hi"}`)
	want := adjudicator.OperatorApprovalID("bash", map[string]any{"command": "echo hi"})
	if got := liftable.Detail[detailOperatorApprovalID]; got != want {
		t.Fatalf("liftable offer emitted %q, want %q", got, want)
	}
}
