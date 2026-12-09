package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ggufload"
	"github.com/anthony-chaudhary/fak/internal/servereceipt"
)

type syntheticGGUFTensor struct {
	name string
	dims []uint64
	typ  ggufload.TensorType
}

type syntheticGGUFKV struct {
	key string
	val any
}

func writeSyntheticGGUF(t *testing.T, path string, kvs []syntheticGGUFKV, tensors []syntheticGGUFTensor) {
	t.Helper()
	var buf bytes.Buffer
	buf.WriteString(ggufload.Magic)
	_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufload.Version))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(len(kvs)))

	writeStr := func(s string) {
		_ = binary.Write(&buf, binary.LittleEndian, uint64(len(s)))
		buf.WriteString(s)
	}
	for _, kv := range kvs {
		writeStr(kv.key)
		switch v := kv.val.(type) {
		case string:
			_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufload.TypeString))
			writeStr(v)
		case uint32:
			_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufload.TypeUint32))
			_ = binary.Write(&buf, binary.LittleEndian, v)
		case uint64:
			_ = binary.Write(&buf, binary.LittleEndian, uint32(ggufload.TypeUint64))
			_ = binary.Write(&buf, binary.LittleEndian, v)
		default:
			t.Fatalf("unsupported synthetic kv type %T", v)
		}
	}

	var offset uint64
	for _, ts := range tensors {
		writeStr(ts.name)
		_ = binary.Write(&buf, binary.LittleEndian, uint32(len(ts.dims)))
		for _, d := range ts.dims {
			_ = binary.Write(&buf, binary.LittleEndian, d)
		}
		_ = binary.Write(&buf, binary.LittleEndian, uint32(ts.typ))
		_ = binary.Write(&buf, binary.LittleEndian, offset)
		info := ggufload.TensorInfo{Name: ts.name, Dims: ts.dims, Type: ts.typ}
		sz := uint64(info.OnDiskBytes())
		offset += (sz + 31) &^ 31
	}

	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatalf("write synthetic gguf: %v", err)
	}
}

func TestServeReceiptGGUFDeriveMixedResidency(t *testing.T) {
	dir := t.TempDir()
	ggufPath := filepath.Join(dir, "qwen4-35b-a3b-iq2s.gguf")

	kvs := []syntheticGGUFKV{
		{key: "general.architecture", val: "qwen35moe"},
		{key: "general.name", val: "Qwen4-35B-A3B-GSQ-RCO-IQ2_S"},
		{key: "qwen35moe.block_count", val: uint32(41)},
		{key: "qwen35moe.nextn_predict_layers", val: uint32(1)},
		{key: "qwen35moe.full_attention_interval", val: uint32(4)},
		{key: "qwen35moe.attention.head_count", val: uint32(16)},
		{key: "qwen35moe.attention.head_count_kv", val: uint32(2)},
		{key: "qwen35moe.attention.key_length", val: uint32(256)},
		{key: "qwen35moe.attention.value_length", val: uint32(256)},
		{key: "qwen35moe.expert_count", val: uint32(128)},
		{key: "qwen35moe.expert_used_count", val: uint32(8)},
	}
	tensors := []syntheticGGUFTensor{
		{name: "blk.0.attn_q.weight", dims: []uint64{4096, 4096}, typ: ggufload.TensorIQ2_S},
		{name: "blk.0.ffn_gate_exps.weight", dims: []uint64{4096, 4096}, typ: ggufload.TensorIQ2_S},
		{name: "token_embd.weight", dims: []uint64{4096, 16384}, typ: ggufload.TensorIQ4_NL},
		{name: "per_layer_token_embd.weight", dims: []uint64{4096, 65536}, typ: ggufload.TensorIQ4_NL},
		{name: "blk.40.ffn_gate.weight", dims: []uint64{4096, 2048}, typ: ggufload.TensorQ8_0},
		{name: "mtp.fc.weight", dims: []uint64{2048, 2048}, typ: ggufload.TensorQ8_0},
	}
	writeSyntheticGGUF(t, ggufPath, kvs, tensors)

	facts, err := deriveFactsFromGGUF(ggufPath, "")
	if err != nil {
		t.Fatalf("deriveFactsFromGGUF: %v", err)
	}
	if facts.Model != "Qwen4-35B-A3B-GSQ-RCO-IQ2_S" {
		t.Fatalf("model = %q", facts.Model)
	}
	if facts.CheckpointQuant != "IQ2_S" {
		t.Fatalf("checkpoint_quant = %q, want IQ2_S", facts.CheckpointQuant)
	}
	if facts.NumAttentionHeads != 16 {
		t.Fatalf("num_attention_heads = %d, want 16", facts.NumAttentionHeads)
	}
	if facts.KV.FullAttnLayers != 10 {
		t.Fatalf("full_attn_layers = %d, want 10", facts.KV.FullAttnLayers)
	}
	if facts.RoutedExperts != 128 || facts.ExpertsPerToken != 8 {
		t.Fatalf("experts = %d/%d, want 128/8", facts.RoutedExperts, facts.ExpertsPerToken)
	}

	wantVRAM := (ggufload.TensorInfo{Name: tensors[0].name, Dims: tensors[0].dims, Type: tensors[0].typ}).OnDiskBytes() +
		(ggufload.TensorInfo{Name: tensors[1].name, Dims: tensors[1].dims, Type: tensors[1].typ}).OnDiskBytes()
	wantLookup := (ggufload.TensorInfo{Name: tensors[2].name, Dims: tensors[2].dims, Type: tensors[2].typ}).OnDiskBytes() +
		(ggufload.TensorInfo{Name: tensors[3].name, Dims: tensors[3].dims, Type: tensors[3].typ}).OnDiskBytes()
	wantMTP := (ggufload.TensorInfo{Name: tensors[4].name, Dims: tensors[4].dims, Type: tensors[4].typ}).OnDiskBytes() +
		(ggufload.TensorInfo{Name: tensors[5].name, Dims: tensors[5].dims, Type: tensors[5].typ}).OnDiskBytes()

	if facts.WeightsBytes != wantVRAM {
		t.Fatalf("weights_bytes = %d, want %d", facts.WeightsBytes, wantVRAM)
	}
	if facts.OffloadedLookupBytes != wantLookup {
		t.Fatalf("offloaded_lookup_bytes = %d, want %d", facts.OffloadedLookupBytes, wantLookup)
	}
	if facts.OptionalMTPBytes != wantMTP {
		t.Fatalf("optional_mtp_bytes = %d, want %d", facts.OptionalMTPBytes, wantMTP)
	}
}

func TestServeReceiptGGUFWithRCOAllocationSidecar(t *testing.T) {
	dir := t.TempDir()
	ggufPath := filepath.Join(dir, "model.gguf")
	sidecarPath := filepath.Join(dir, "model.rco-allocation.txt")

	kvs := []syntheticGGUFKV{
		{key: "general.architecture", val: "qwen35moe"},
		{key: "general.name", val: "Qwen4-Test-RCO"},
		{key: "qwen35moe.block_count", val: uint32(41)},
		{key: "qwen35moe.nextn_predict_layers", val: uint32(1)},
		{key: "qwen35moe.full_attention_interval", val: uint32(4)},
		{key: "qwen35moe.attention.head_count", val: uint32(16)},
		{key: "qwen35moe.attention.head_count_kv", val: uint32(2)},
		{key: "qwen35moe.attention.key_length", val: uint32(256)},
	}
	tensors := []syntheticGGUFTensor{
		{name: "blk.0.attn_q.weight", dims: []uint64{4096, 4096}, typ: ggufload.TensorIQ2_S},
		{name: "token_embd.weight", dims: []uint64{4096, 8192}, typ: ggufload.TensorIQ4_NL},
		{name: "per_layer_token_embd.weight", dims: []uint64{4096, 16384}, typ: ggufload.TensorIQ4_NL},
		{name: "blk.40.ffn_gate.weight", dims: []uint64{4096, 2048}, typ: ggufload.TensorIQ2_S},
	}
	writeSyntheticGGUF(t, ggufPath, kvs, tensors)

	sidecar := strings.Join([]string{
		"# RCO per-tensor GGUF allocation",
		"#",
		"# Repository: ISTA-DASLab/Qwen4-Test-RCO",
		"# GGUF: model.gguf",
		"# Source: https://example.invalid/model.gguf",
		"# Target bpw over the backbone: 2.56 (measured: 2.5625)",
		"# Tensor count: 4",
		"# Quant-type counts: IQ2_S=2, IQ4_NL=2",
		"blk.0.attn_q.weight: IQ2_S",
		"token_embd.weight: IQ4_NL",
		"per_layer_token_embd.weight: IQ4_NL",
		"blk.40.ffn_gate.weight: IQ2_S",
		"",
	}, "\n")
	if err := os.WriteFile(sidecarPath, []byte(sidecar), 0o644); err != nil {
		t.Fatalf("write sidecar: %v", err)
	}

	var stdout, stderr bytes.Buffer
	code := runServeReceiptPlan(&stdout, &stderr, []string{
		"--gguf", ggufPath,
		"--rco-allocation", sidecarPath,
		"--gpu", "rtx-4070-12gb",
		"--tp", "1",
		"--max-num-seqs", "1",
		"--format", "json",
	})
	if code != 0 {
		t.Fatalf("runServeReceiptPlan exit = %d, want 0; stderr=%s", code, stderr.String())
	}

	var receipt servereceipt.Receipt
	if err := json.Unmarshal(stdout.Bytes(), &receipt); err != nil {
		t.Fatalf("unmarshal receipt: %v", err)
	}
	if receipt.Verdict != servereceipt.VerdictOK {
		t.Fatalf("verdict = %s (%s), want OK", receipt.Verdict, receipt.Reason)
	}
	if receipt.Facts.CheckpointQuant != "IQ2_S" {
		t.Fatalf("checkpoint_quant = %q, want IQ2_S", receipt.Facts.CheckpointQuant)
	}
	if receipt.Arithmetic.OffloadedLookupBytes <= 0 || receipt.Arithmetic.OptionalMTPBytes <= 0 {
		t.Fatalf("expected non-zero offloaded_lookup (%d) and optional_mtp (%d)",
			receipt.Arithmetic.OffloadedLookupBytes, receipt.Arithmetic.OptionalMTPBytes)
	}
	for _, w := range receipt.Warnings {
		if w == servereceipt.WarnFP4NotNative {
			t.Fatalf("spurious WarnFP4NotNative on rtx-4070-12gb for IQ2_S")
		}
	}
	if doc := servereceipt.Validate(receipt); !doc.OK {
		t.Fatalf("Validate failed: %+v", doc.Diffs)
	}
	if len(receipt.Facts.Notes) == 0 || !strings.Contains(receipt.Facts.Notes[0], "rco-allocation:") {
		t.Fatalf("notes = %v, want rco-allocation summary", receipt.Facts.Notes)
	}
}

func TestServeReceiptGGUFRCOAllocationMismatchRefuses(t *testing.T) {
	dir := t.TempDir()
	ggufPath := filepath.Join(dir, "model.gguf")
	sidecarPath := filepath.Join(dir, "bad.rco-allocation.txt")

	kvs := []syntheticGGUFKV{
		{key: "general.architecture", val: "qwen35moe"},
		{key: "qwen35moe.block_count", val: uint32(1)},
		{key: "qwen35moe.attention.head_count", val: uint32(8)},
	}
	tensors := []syntheticGGUFTensor{
		{name: "blk.0.attn_q.weight", dims: []uint64{256, 256}, typ: ggufload.TensorIQ2_S},
	}
	writeSyntheticGGUF(t, ggufPath, kvs, tensors)

	sidecar := strings.Join([]string{
		"# RCO per-tensor GGUF allocation",
		"# Target whole-file bpw: 4.50",
		"# Tensor count: 1",
		"# Quant-type counts: Q4_K=1",
		"blk.0.attn_q.weight: Q4_K",
		"",
	}, "\n")
	if err := os.WriteFile(sidecarPath, []byte(sidecar), 0o644); err != nil {
		t.Fatalf("write sidecar: %v", err)
	}

	var stdout, stderr bytes.Buffer
	code := runServeReceiptPlan(&stdout, &stderr, []string{
		"--gguf", ggufPath,
		"--rco-allocation", sidecarPath,
		"--gpu", "rtx-5070-12gb",
		"--tp", "1",
	})
	if code != 2 {
		t.Fatalf("exit = %d, want 2", code)
	}
	if !strings.Contains(stderr.String(), "ALLOCATION_TYPE_MISMATCH") {
		t.Fatalf("stderr = %q, want ALLOCATION_TYPE_MISMATCH", stderr.String())
	}
}

func TestServeReceiptGGUFFlagValidation(t *testing.T) {
	cases := []struct {
		name string
		args []string
		want string
	}{
		{name: "missing_input", args: []string{"--gpu", "rtx-5070-12gb"}, want: "--facts or --gguf is required"},
		{name: "both_inputs", args: []string{"--facts", "a.json", "--gguf", "b.gguf", "--gpu", "rtx-5070-12gb"}, want: "mutually exclusive"},
		{name: "rco_without_gguf", args: []string{"--facts", "a.json", "--rco-allocation", "c.txt", "--gpu", "rtx-5070-12gb"}, want: "--rco-allocation requires --gguf"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := runServeReceiptPlan(&stdout, &stderr, tc.args)
			if code != 2 {
				t.Fatalf("exit = %d, want 2; stderr=%s", code, stderr.String())
			}
			if !strings.Contains(stderr.String(), tc.want) {
				t.Fatalf("stderr = %q, want %q", stderr.String(), tc.want)
			}
		})
	}
}
