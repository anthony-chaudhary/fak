package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func writeMinimalSPMGGUF(t *testing.T, path string) {
	t.Helper()
	var buf []byte
	putU32 := func(v uint32) {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], v)
		buf = append(buf, b[:]...)
	}
	putU64 := func(v uint64) {
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], v)
		buf = append(buf, b[:]...)
	}
	putStr := func(s string) {
		putU64(uint64(len(s)))
		buf = append(buf, s...)
	}
	putKVStr := func(k, v string) {
		putStr(k)
		putU32(8) // GGUF_TYPE_STRING
		putStr(v)
	}
	putKVU32 := func(k string, v uint32) {
		putStr(k)
		putU32(4) // GGUF_TYPE_UINT32
		putU32(v)
	}
	putKVBool := func(k string, v bool) {
		putStr(k)
		putU32(7) // GGUF_TYPE_BOOL
		if v {
			buf = append(buf, 1)
		} else {
			buf = append(buf, 0)
		}
	}

	pieces := []string{"<unk>", "<s>", "</s>", "a"}
	scores := []float32{0, 0, 0, 0}
	types := []int32{2, 3, 3, 1}
	for i := 0; i < 256; i++ {
		pieces = append(pieces, fmt.Sprintf("<0x%02X>", i))
		scores = append(scores, -100)
		types = append(types, 6)
	}

	buf = append(buf, "GGUF"...)
	putU32(3) // version
	putU64(0) // tensor count
	putU64(9) // kv count
	putKVStr("general.architecture", "ergo")
	putKVStr("tokenizer.ggml.model", "llama")
	putStr("tokenizer.ggml.tokens")
	putU32(9) // ARRAY
	putU32(8) // STRING
	putU64(uint64(len(pieces)))
	for _, p := range pieces {
		putStr(p)
	}
	putStr("tokenizer.ggml.scores")
	putU32(9) // ARRAY
	putU32(6) // FLOAT32
	putU64(uint64(len(scores)))
	for _, s := range scores {
		putU32(math.Float32bits(s))
	}
	putStr("tokenizer.ggml.token_type")
	putU32(9) // ARRAY
	putU32(5) // INT32
	putU64(uint64(len(types)))
	for _, ty := range types {
		putU32(uint32(ty))
	}
	putKVU32("tokenizer.ggml.bos_token_id", 1)
	putKVU32("tokenizer.ggml.eos_token_id", 2)
	putKVBool("tokenizer.ggml.add_bos_token", true)
	putKVBool("tokenizer.ggml.add_space_prefix", false)

	if err := os.WriteFile(path, buf, 0600); err != nil {
		t.Fatal(err)
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestEmbeddedGGUFTokenizerFallsBackToSPM(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ergo-spm.gguf")
	writeMinimalSPMGGUF(t, path)

	tok, err := embeddedGGUFTokenizer(path)
	if err != nil {
		t.Fatalf("embeddedGGUFTokenizer(spm): %v", err)
	}
	if !tok.IsSPM() {
		t.Fatal("tok.IsSPM() = false, want true")
	}
	ids, err := tok.EncodeSPM("a", true, false)
	if err != nil || !reflect.DeepEqual(ids, []int{1, 3}) {
		t.Fatalf("EncodeSPM = (%v, %v), want [1 3]", ids, err)
	}
}
