package ctxmmu

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"strings"
	"unsafe"
)

const (
	// FallbackReasonEmptyPayload is set when the observation carried no bytes.
	FallbackReasonEmptyPayload        = "empty_payload"
	FallbackReasonNonPageAligned      = "non_page_aligned"
	FallbackReasonUnsupportedEncoding = "unsupported_encoding"
)

var unsupportedMIMEs = map[string]bool{
	"application/gzip":    true,
	"application/x-gzip":  true,
	"application/zip":     true,
	"application/x-tar":   true,
	"application/x-bzip2": true,
	"application/x-xz":    true,
	"application/zstd":    true,
}

const DefaultAdmissionAlign = 4096

type ObservationPager interface {
	AdmitRaw(raw []byte) (nodeRef uintptr, tokens []int, pages int, zeroCopy bool, err error)
}

type ToolObservation struct {
	Name  string
	Bytes []byte
	MIME  string
}

type AdmissionReceipt struct {
	Admitted       bool
	ZeroCopy       bool
	Fallback       bool
	FallbackReason string
	Bytes          int
	Tokens         int
	Pages          int
	Alignment      int
	Digest         string
	NodeRef        uintptr
}

type ZeroCopyAdmission struct {
	mmu      *MMU
	pager    ObservationPager
	align    int
	fallback func([]byte) []int
}

func NewZeroCopyAdmission(m *MMU, pager ObservationPager, pageAlign int) *ZeroCopyAdmission {
	if pageAlign <= 0 {
		pageAlign = DefaultAdmissionAlign
	}
	return &ZeroCopyAdmission{mmu: m, pager: pager, align: pageAlign}
}

func (z *ZeroCopyAdmission) SetFallback(f func([]byte) []int) {
	if z != nil {
		z.fallback = f
	}
}

// Pager returns the pager backing this gate.
func (z *ZeroCopyAdmission) Pager() ObservationPager {
	if z == nil {
		return nil
	}
	return z.pager
}

func fallbackTokens(b []byte) []int {
	if len(b) == 0 {
		return nil
	}
	n := (len(b) + 3) / 4
	out := make([]int, 0, n)
	var word [4]byte
	for i := 0; i < len(b); i += 4 {
		word = [4]byte{}
		copy(word[:], b[i:min(i+4, len(b))])
		out = append(out, int(binary.LittleEndian.Uint32(word[:])))
	}
	return out
}

func (z *ZeroCopyAdmission) Admit(obs ToolObservation) (AdmissionReceipt, error) {
	if z == nil {
		return AdmissionReceipt{Fallback: true, FallbackReason: FallbackReasonEmptyPayload, Bytes: len(obs.Bytes), Tokens: len(fallbackTokens(obs.Bytes))}, nil
	}
	rec := AdmissionReceipt{Bytes: len(obs.Bytes), Alignment: z.align, Digest: digestHex(obs.Bytes)}

	reason := ""
	switch {
	case len(obs.Bytes) == 0:
		reason = FallbackReasonEmptyPayload
	case unsupportedMIME(obs.MIME):
		reason = FallbackReasonUnsupportedEncoding
	case !aligned(obs.Bytes, z.align):
		reason = FallbackReasonNonPageAligned
	}

	if reason == "" && z.pager != nil {
		nodeRef, tokens, pages, zeroCopy, err := z.pager.AdmitRaw(obs.Bytes)
		if err == nil && zeroCopy {
			rec.Admitted = true
			rec.ZeroCopy = true
			rec.Tokens = len(tokens)
			rec.Pages = pages
			rec.NodeRef = nodeRef
			return rec, nil
		}
		if err != nil {
			reason = FallbackReasonUnsupportedEncoding
		} else if !zeroCopy {
			reason = FallbackReasonNonPageAligned
		}
	}
	if reason == "" {
		reason = FallbackReasonUnsupportedEncoding
	}

	tokens := z.tokenizeFallback(obs.Bytes)
	rec.Fallback = true
	rec.FallbackReason = reason
	rec.ZeroCopy = false
	rec.Tokens = len(tokens)
	rec.Pages = (len(obs.Bytes) + z.align - 1) / z.align
	return rec, nil
}

func (z *ZeroCopyAdmission) tokenizeFallback(b []byte) []int {
	if z.fallback != nil {
		if toks := z.fallback(b); toks != nil {
			return toks
		}
	}
	return fallbackTokens(b)
}

func unsupportedMIME(mime string) bool {
	if mime == "" {
		return false
	}
	if i := strings.IndexByte(mime, ';'); i >= 0 {
		mime = mime[:i]
	}
	return unsupportedMIMEs[strings.ToLower(strings.TrimSpace(mime))]
}

// aligned reports whether b is non-empty and starts on an align-byte boundary.
func aligned(b []byte, align int) bool {
	if len(b) == 0 {
		return false
	}
	if align <= 0 {
		align = DefaultAdmissionAlign
	}
	return (uintptr(unsafe.Pointer(&b[0])) % uintptr(align)) == 0
}

// digestHex returns the lowercase hex sha256 of b, or "" for empty input.
func digestHex(b []byte) string {
	if len(b) == 0 {
		return ""
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
