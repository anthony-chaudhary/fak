package main

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelengine"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

func TestHotPathPDChatExactExplicitBudget(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprint(stream), func(t *testing.T) {
			ship := &pdStubShip{t: t, tokens: []int{'a', 'b'}}
			h, cleanup := newPDTestHandler(t, ship)
			t.Cleanup(cleanup)
			body := fmt.Sprintf(`{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"stream":%t}`, stream)
			rec := postPDChat(t, h, body)
			if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"finish_reason":"length"`) {
				t.Fatalf("exact cap must finish with length: %d %s", rec.Code, rec.Body.String())
			}
		})
	}
}

func TestHotPathPDChatCompletionTokenAliasWins(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprint(stream), func(t *testing.T) {
			ship := &pdStubShip{t: t, tokens: []int{'a', 'b', 'c'}}
			h, cleanup := newPDTestHandler(t, ship)
			t.Cleanup(cleanup)
			body := fmt.Sprintf(`{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"max_completion_tokens":2,"stream":%t}`, stream)
			rec := postPDChat(t, h, body)
			if rec.Code != http.StatusOK || ship.lastReq.GenBudget != 2 {
				t.Fatalf("status=%d wire budget=%d, want 200 and budget 2: %s", rec.Code, ship.lastReq.GenBudget, rec.Body.String())
			}
			if stream {
				chunks, done, raw := parsePDSSEReplay(t, rec.Body.String())
				if !done || len(raw) != 0 || len(chunks) != 3 {
					t.Fatalf("want two token chunks and finish: %s", rec.Body.String())
				}
				requirePDHotPathStreamResult(t, chunks, "ab", "length", 2)
				return
			}
			reply := pdChatReplyOf(t, rec)
			if len(reply.Choices) != 1 || reply.Choices[0].Message.Content != "ab" || reply.Choices[0].FinishReason != "length" {
				t.Fatalf("want ab and length: %s", rec.Body.String())
			}
		})
	}
}

func TestHotPathPDChatModelEOSIsNotContent(t *testing.T) {
	cfg := modelengine.SyntheticConfig()
	cfg.EOSTokenID = 'Z'
	cfg.EOSTokenIDs = []int{'!', '?'}
	cluster := modelengine.NewNativePDCluster(fakmodel.NewSynthetic(cfg), 1)
	t.Cleanup(cluster.Close)
	h := &servePDChatHandler{
		cluster:          cluster,
		ship:             &pdStubShip{t: t, tokens: []int{'Z', '?'}},
		encode:           pdByteEncode,
		decode:           pdByteDecode,
		newStreamDecoder: func() pdStreamDecoder { return &pdByteStreamDecoder{} },
		modelLabel:       "pd-test",
	}

	rec := postPDChat(t, h, `{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d: %s", rec.Code, rec.Body.String())
	}
	reply := pdChatReplyOf(t, rec)
	if len(reply.Choices) != 1 || reply.Choices[0].Message.Content != "Z" || reply.Choices[0].FinishReason != "stop" {
		t.Fatalf("want Z and stop: %s", rec.Body.String())
	}

	rec = postPDChat(t, h, `{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"stream":true}`)
	chunks, done, raw := parsePDSSEReplay(t, rec.Body.String())
	if rec.Code != http.StatusOK || !done || len(raw) != 0 || len(chunks) != 2 {
		t.Fatalf("want one token chunk and finish: %d %s", rec.Code, rec.Body.String())
	}
	requirePDHotPathStreamResult(t, chunks, "Z", "stop", 1)
}

func TestHotPathPDChatStreamLimitCountsBufferedTokens(t *testing.T) {
	tok, err := tokenizer.ParseJSON([]byte(`{"model":{"type":"BPE","vocab":{"Ã":0,"©":1},"merges":[]},"decoder":{"type":"ByteLevel"}}`))
	if err != nil {
		t.Fatal(err)
	}
	ship := &pdStubShip{t: t, tokens: []int{0, 1}}
	h, cleanup := newPDTestHandler(t, ship)
	t.Cleanup(cleanup)
	h.newStreamDecoder = func() pdStreamDecoder { return tok.NewIncrementalDecoder() }

	rec := postPDChat(t, h, `{"messages":[{"role":"user","content":"hi"}],"max_tokens":1,"stream":true}`)
	chunks, done, raw := parsePDSSEReplay(t, rec.Body.String())
	if rec.Code != http.StatusOK || !done || len(raw) != 0 || len(chunks) != 2 {
		t.Fatalf("want one token chunk and finish: %d %s", rec.Code, rec.Body.String())
	}
	requirePDHotPathStreamResult(t, chunks, "�", "length", 1)
	if role := chunks[0].Choices[0].Delta.Role; role != "assistant" {
		t.Fatalf("first delta role = %q, want assistant", role)
	}
}

func TestHotPathPDChatStreamFinalizeErrorIsInternal(t *testing.T) {
	h, cleanup := newPDTestHandler(t, &pdStubShip{t: t})
	t.Cleanup(cleanup)
	h.newStreamDecoder = func() pdStreamDecoder { return tokenizer.NewIncrementalDecoder(nil) }
	rec := postPDChat(t, h, `{"messages":[{"role":"user","content":"hi"}],"stream":true}`)
	if rec.Code != http.StatusInternalServerError || pdChatErrorCode(t, rec) != pdChatCodeInternal {
		t.Fatalf("status=%d, want typed 500: %s", rec.Code, rec.Body.String())
	}
}

func requirePDHotPathStreamResult(t *testing.T, chunks []pdSSEChunk, content, finish string, completed int) {
	t.Helper()
	var text strings.Builder
	for _, chunk := range chunks[:len(chunks)-1] {
		if chunk.Error != nil || len(chunk.Choices) != 1 {
			t.Fatalf("want a content choice: %+v", chunk)
		}
		text.WriteString(chunk.Choices[0].Delta.Content)
	}
	last := chunks[len(chunks)-1]
	if text.String() != content || len(last.Choices) != 1 || last.Choices[0].FinishReason == nil ||
		*last.Choices[0].FinishReason != finish || last.Usage == nil ||
		last.Usage.PromptTokens != 2 || last.Usage.CompletionTokens != completed || last.Usage.TotalTokens != 2+completed {
		t.Fatalf("got content %q with final event %+v and usage %+v, want %q, finish %q, %d completion tokens",
			text.String(), last, last.Usage, content, finish, completed)
	}
}

func TestHotPathPDChatStreamInvalidTokenIsInternal(t *testing.T) {
	tok, err := tokenizer.ParseJSON([]byte(`{"model":{"type":"BPE","vocab":{"a":0},"merges":[]},"decoder":{"type":"ByteLevel"}}`))
	if err != nil {
		t.Fatal(err)
	}
	t.Run("before stream starts", func(t *testing.T) {
		h, cleanup := newPDTestHandler(t, &pdStubShip{t: t, tokens: []int{1}})
		t.Cleanup(cleanup)
		h.newStreamDecoder = func() pdStreamDecoder { return tok.NewIncrementalDecoder() }
		rec := postPDChat(t, h, `{"messages":[{"role":"user","content":"hi"}],"stream":true}`)
		if rec.Code != http.StatusInternalServerError || pdChatErrorCode(t, rec) != pdChatCodeInternal {
			t.Fatalf("status=%d, want typed 500: %s", rec.Code, rec.Body.String())
		}
	})
	t.Run("after stream starts", func(t *testing.T) {
		h, cleanup := newPDTestHandler(t, &pdStubShip{t: t, tokens: []int{0, 1}})
		t.Cleanup(cleanup)
		h.newStreamDecoder = func() pdStreamDecoder { return tok.NewIncrementalDecoder() }
		rec := postPDChat(t, h, `{"messages":[{"role":"user","content":"hi"}],"stream":true}`)
		chunks, done, raw := parsePDSSEReplay(t, rec.Body.String())
		if rec.Code != http.StatusOK || done || len(raw) != 0 || len(chunks) != 2 ||
			len(chunks[0].Choices) != 1 || chunks[0].Choices[0].Delta.Content != "a" ||
			chunks[1].Error == nil || chunks[1].Error.Code != pdChatCodeInternal {
			t.Fatalf("status=%d, want visible token then typed error: %s", rec.Code, rec.Body.String())
		}
	})
}
