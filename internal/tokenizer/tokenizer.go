package tokenizer

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// ErrEncodeUnsupported marks tokenizer.json shapes outside this leaf's current gate.
var ErrEncodeUnsupported = errors.New("tokenizer: encode unsupported for this tokenizer")

// Encoder is the tokenizer leaf contract. The model proof path remains token-id-in;
// this interface is for offline text/id conversion and kvmmu span precision.
type Encoder interface {
	Encode(text string) ([]int, error)
	Decode(ids []int) (string, error)
	Vocab() int
	SpecialTokens() map[int]string
}

// Tokenizer encodes and decodes a HuggingFace fast tokenizer.json with a BPE model,
// tokenizer.json merge ranks, added special tokens, and a ByteLevel decoder. The
// pre-tokenizer is chosen from tokenizer.json's pre_tokenizer field: an explicit
// Split(Regex) (Qwen2.5/Qwen3.6 family) vs the ByteLevel/Digits default
// (GPT-2/SmolLM2) — they differ on whether a non-space, non-alnum char attaches to
// a following letter run ("(n", "_case"), so the wrong one mis-tokenizes one family.
type Tokenizer struct {
	spm              *spmVocabulary // immutable selected GGUF score-based SPM family; nil preserves BPE
	idToToken        []string
	tokenToID        map[string]int
	special          map[int]string
	addedLiteral     map[int]string
	addedByContent   []specialToken
	specialByContent []specialToken
	mergeRank        map[tokenPair]int
	preTokKind       preTokKind
	split            func(string) []string
	customSplit      bool
	// metaspace selects SentencePiece-style tokenization (Gemma 4): the vocab/merges
	// use ▁ (U+2581) for a space and store literal UTF-8 rather than the GPT-2 byte-level
	// alphabet, so encode replaces spaces with ▁ (no byte-level remap) and decode maps ▁
	// back to a space. false (default) keeps the GPT-2 ByteLevel path.
	metaspace             bool
	hfByteLevel           hfByteLevelMode
	prefixSpace           bool
	ignoreMerges          bool // prefer complete encoded vocabulary pieces before BPE
	byteIDsOnce           sync.Once
	byteIDs               *[256]int
	identityOnce          sync.Once
	identity              string
	addedMatcherOnce      sync.Once
	addedMatcher          *addedMatcher
	spmUserDefinedOnce    sync.Once
	spmUserDefinedMatcher *addedMatcher
	decodedVocabOnce      sync.Once
	decodedVocab          *decodedVocab
	bpeEngineOnce         sync.Once
	bpeEngine             *bpeEngine
}

func (t *Tokenizer) getAddedMatcher() *addedMatcher {
	t.addedMatcherOnce.Do(func() {
		t.addedMatcher = compileAddedMatcher(t.addedByContent, len(t.idToToken))
	})
	return t.addedMatcher
}

func (t *Tokenizer) getSPMUserDefinedMatcher() *addedMatcher {
	t.spmUserDefinedOnce.Do(func() {
		if t.spm == nil || len(t.addedByContent) == 0 {
			return
		}
		var userDefined []specialToken
		for _, sp := range t.addedByContent {
			if t.spm.types[sp.id] == spmUserDefined {
				userDefined = append(userDefined, sp)
			}
		}
		if len(userDefined) > 0 {
			t.spmUserDefinedMatcher = compileAddedMatcher(userDefined, len(t.idToToken))
		}
	})
	return t.spmUserDefinedMatcher
}

func (t *Tokenizer) getDecodedVocab() *decodedVocab {
	t.decodedVocabOnce.Do(func() {
		t.decodedVocab = compileDecodedVocab(t)
	})
	return t.decodedVocab
}

func (t *Tokenizer) getBPEEngine() *bpeEngine {
	t.bpeEngineOnce.Do(func() {
		t.bpeEngine = compileBPEEngine(t)
	})
	return t.bpeEngine
}

// metaspaceRune is SentencePiece's visible space marker U+2581 (▁).
const metaspaceRune = '▁'

// metaspaceEncode replaces ASCII spaces with the ▁ marker, leaving all other bytes as
// literal UTF-8 (Gemma 4's BPE operates on this form, not the GPT-2 byte-level alphabet).
func metaspaceEncode(s string) string {
	return strings.ReplaceAll(s, " ", string(metaspaceRune))
}

// byteFallback decodes a SentencePiece byte-fallback token of the form "<0xNN>" into the
// raw byte it represents. ok is false for any other token.
func byteFallback(piece string) (byte, bool) {
	if len(piece) != 6 || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' || piece[5] != '>' {
		return 0, false
	}
	hexVal := func(c byte) (int, bool) {
		switch {
		case c >= '0' && c <= '9':
			return int(c - '0'), true
		case c >= 'a' && c <= 'f':
			return int(c-'a') + 10, true
		case c >= 'A' && c <= 'F':
			return int(c-'A') + 10, true
		}
		return 0, false
	}
	hi, ok1 := hexVal(piece[3])
	lo, ok2 := hexVal(piece[4])
	if !ok1 || !ok2 {
		return 0, false
	}
	return byte(hi*16 + lo), true
}

func (t *Tokenizer) metaspaceByteID(b byte) (int, bool) {
	t.byteIDsOnce.Do(func() {
		t.byteIDs = new([256]int)
		added := make(map[int]bool, len(t.addedByContent))
		for _, tok := range t.addedByContent {
			added[tok.id] = true
		}
		for id, piece := range t.idToToken {
			if _, special := t.special[id]; special || added[id] {
				continue
			}
			if value, ok := byteFallback(piece); ok && t.byteIDs[value] == 0 {
				t.byteIDs[value] = id + 1
			}
		}
	})
	id := t.byteIDs[b] - 1
	return id, id >= 0
}

type tokenizerJSON struct {
	Model struct {
		Type         string         `json:"type"`
		Vocab        map[string]int `json:"vocab"`
		Merges       jsonMerges     `json:"merges"`
		IgnoreMerges bool           `json:"ignore_merges"`
	} `json:"model"`
	Decoder struct {
		Type string `json:"type"`
	} `json:"decoder"`
	PreTokenizer preTokConfig     `json:"pre_tokenizer"`
	AddedTokens  []addedTokenJSON `json:"added_tokens"`
}

// jsonMerges reads tokenizer.json BPE merges in either serialization: the legacy
// "left right" strings or the newer ["left", "right"] pairs, which can carry a
// piece containing a space.
type jsonMerges []tokenPair

func (m *jsonMerges) UnmarshalJSON(b []byte) error {
	var raw []json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	out := make(jsonMerges, 0, len(raw))
	for _, r := range raw {
		var pair tokenPair
		var s string
		var parts []string
		switch {
		case json.Unmarshal(r, &s) == nil:
			fields := strings.Split(s, " ")
			if len(fields) != 2 {
				return fmt.Errorf("tokenizer: unsupported merge %q", s)
			}
			pair = tokenPair{left: fields[0], right: fields[1]}
		case json.Unmarshal(r, &parts) == nil && len(parts) == 2:
			pair = tokenPair{left: parts[0], right: parts[1]}
		default:
			return fmt.Errorf("tokenizer: unsupported merge %s", r)
		}
		if pair.left == "" || pair.right == "" {
			return fmt.Errorf("tokenizer: unsupported merge %s", r)
		}
		out = append(out, pair)
	}
	*m = out
	return nil
}

// preTokConfig captures only the pre_tokenizer shape we dispatch on.
type preTokConfig struct {
	Type           string         `json:"type"`
	Pattern        preTokPattern  `json:"pattern"`
	Pretokenizers  []preTokConfig `json:"pretokenizers"`
	AddPrefixSpace *bool          `json:"add_prefix_space"`
	UseRegex       *bool          `json:"use_regex"`
}

// preTokPattern is a Split stage's pattern, which HF serializes as {"Regex": "..."}.
// Only the Regex text is read — to tell a GLM-4 digit-grouping Split (\p{N}{1,3}) apart
// from the Qwen one (\p{N}), since both families are otherwise marked only by hasSplit.
type preTokPattern struct {
	Regex string `json:"Regex"`
}

// hasSplit reports whether the pre_tokenizer (possibly a Sequence) contains an
// explicit Split stage — the marker of the Qwen/Llama explicit-regex family.
func (c preTokConfig) hasSplit() bool {
	if c.Type == "Split" {
		return true
	}
	for _, p := range c.Pretokenizers {
		if p.hasSplit() {
			return true
		}
	}
	return false
}

type addedTokenJSON struct {
	ID         int    `json:"id"`
	Content    string `json:"content"`
	Special    bool   `json:"special"`
	SingleWord bool   `json:"single_word"`
	LStrip     bool   `json:"lstrip"`
	RStrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
}

type specialToken struct {
	content    string
	id         int
	singleWord bool
	lstrip     bool
	rstrip     bool
	normalized bool
}

type tokenPair struct {
	left  string
	right string
}

// LoadJSON loads the subset of HF fast tokenizer.json needed for text/id
// conversion: BPE vocab/merge ranks, added tokens, and a ByteLevel decoder.
func LoadJSON(path string) (*Tokenizer, error) {
	clean := filepath.Clean(path)
	b, err := os.ReadFile(clean)
	if err != nil {
		return nil, err
	}
	return ParseJSON(b)
}

// ParseJSON parses a HuggingFace fast tokenizer.json payload.
func ParseJSON(b []byte) (*Tokenizer, error) {
	// Select the explicit profile before decoding any legacy BPE-shaped fields.
	var selected struct {
		Profile json.RawMessage `json:"fak_tokenizer_profile"`
	}
	if err := json.Unmarshal(b, &selected); err != nil {
		return nil, err
	}
	if selected.Profile != nil {
		return parseNativeSPMJSON(b)
	}
	var doc tokenizerJSON
	if err := json.Unmarshal(b, &doc); err != nil {
		return nil, err
	}
	if doc.Model.Type != "BPE" {
		return nil, fmt.Errorf("tokenizer: unsupported model type %q", doc.Model.Type)
	}
	if doc.Decoder.Type != "ByteLevel" {
		return nil, fmt.Errorf("tokenizer: unsupported decoder type %q", doc.Decoder.Type)
	}
	maxID := -1
	for tok, id := range doc.Model.Vocab {
		if tok == "" {
			return nil, fmt.Errorf("tokenizer: empty token at id %d", id)
		}
		if id < 0 {
			return nil, fmt.Errorf("tokenizer: negative id %d for token %q", id, tok)
		}
		if id > maxID {
			maxID = id
		}
	}
	for _, tok := range doc.AddedTokens {
		if tok.ID < 0 {
			return nil, fmt.Errorf("tokenizer: negative added token id %d", tok.ID)
		}
		if tok.ID > maxID {
			maxID = tok.ID
		}
	}
	if maxID < 0 {
		return nil, errors.New("tokenizer: empty vocab")
	}

	idToToken := make([]string, maxID+1)
	tokenToID := make(map[string]int, len(doc.Model.Vocab))
	for tok, id := range doc.Model.Vocab {
		if idToToken[id] != "" {
			return nil, fmt.Errorf("tokenizer: duplicate id %d", id)
		}
		idToToken[id] = tok
		tokenToID[tok] = id
	}
	special := make(map[int]string)
	addedLiteral := make(map[int]string)
	addedByContent := make([]specialToken, 0, len(doc.AddedTokens))
	specialByContent := make([]specialToken, 0, len(doc.AddedTokens))
	for _, tok := range doc.AddedTokens {
		if tok.Content == "" {
			return nil, fmt.Errorf("tokenizer: empty added token at id %d", tok.ID)
		}
		if existing := idToToken[tok.ID]; existing != "" && existing != tok.Content {
			return nil, fmt.Errorf("tokenizer: added token id %d has content %q, vocab has %q", tok.ID, tok.Content, existing)
		}
		idToToken[tok.ID] = tok.Content
		addedByContent = append(addedByContent, specialToken{
			content: tok.Content, id: tok.ID, singleWord: tok.SingleWord, lstrip: tok.LStrip, rstrip: tok.RStrip, normalized: tok.Normalized,
		})
		if tok.Special {
			special[tok.ID] = tok.Content
			specialByContent = append(specialByContent, specialToken{content: tok.Content, id: tok.ID})
		} else {
			addedLiteral[tok.ID] = tok.Content
		}
	}
	sort.Slice(addedByContent, func(i, j int) bool {
		return len(addedByContent[i].content) > len(addedByContent[j].content)
	})
	sort.Slice(specialByContent, func(i, j int) bool {
		return len(specialByContent[i].content) > len(specialByContent[j].content)
	})

	mergeRank := make(map[tokenPair]int, len(doc.Model.Merges))
	for rank, pair := range doc.Model.Merges {
		if _, exists := mergeRank[pair]; exists {
			return nil, fmt.Errorf("tokenizer: duplicate merge %q", pair.left+" "+pair.right)
		}
		mergeRank[pair] = rank
	}

	// Dispatch the pre-tokenizer through the single shared resolver both loaders use,
	// keyed on a closed kind (#4265). The JSON path maps its pre_tokenizer config to that
	// kind; before unification it had no GLM-4 branch and silently routed a GLM-4
	// tokenizer.json to the Qwen splitter (wrong digit grouping) — the FromGGML path
	// avoided the drift, so the same model tokenized differently by load path.
	preKind := jsonPreTokKind(doc.PreTokenizer)
	split, metaspace := resolvePreTokenizer(preKind)
	byteLevel, prefixSpace := doc.PreTokenizer.hfByteLevelOptions()

	return &Tokenizer{
		idToToken:        idToToken,
		tokenToID:        tokenToID,
		special:          special,
		addedLiteral:     addedLiteral,
		addedByContent:   addedByContent,
		specialByContent: specialByContent,
		mergeRank:        mergeRank,
		preTokKind:       preKind,
		split:            split,
		metaspace:        metaspace,
		hfByteLevel:      byteLevel,
		prefixSpace:      prefixSpace,
		ignoreMerges:     doc.Model.IgnoreMerges,
	}, nil
}

// Identity returns a canonical digest of every field that affects Encode. It
// identifies operational tokenizer behavior rather than a source path or model.
func (t *Tokenizer) Identity() string {
	if t == nil {
		return ""
	}
	t.identityOnce.Do(func() {
		h := sha256.New()
		writeIdentityPart(h, "fak.tokenizer.operational.v1")
		t.spmIdentity(h)
		writeIdentityPart(h, fmt.Sprint(int(t.preTokKind)))
		writeIdentityPart(h, fmt.Sprint(t.metaspace))
		if t.hfByteLevel != legacyByteLevel {
			writeIdentityPart(h, fmt.Sprintf("hf-byte-level:%d/%t", t.hfByteLevel, t.prefixSpace))
		}
		if t.ignoreMerges {
			// Keep legacy false-mode digests stable while binding the new semantics.
			writeIdentityPart(h, "ignore-merges:true")
		}
		for id, token := range t.idToToken {
			writeIdentityPart(h, fmt.Sprintf("token:%d", id))
			writeIdentityPart(h, token)
		}
		tokenKeys := make([]string, 0, len(t.tokenToID))
		for token := range t.tokenToID {
			tokenKeys = append(tokenKeys, token)
		}
		sort.Strings(tokenKeys)
		for _, token := range tokenKeys {
			writeIdentityPart(h, "lookup:"+token)
			writeIdentityPart(h, fmt.Sprint(t.tokenToID[token]))
		}
		type rankedPair struct {
			pair tokenPair
			rank int
		}
		merges := make([]rankedPair, 0, len(t.mergeRank))
		for pair, rank := range t.mergeRank {
			merges = append(merges, rankedPair{pair: pair, rank: rank})
		}
		sort.Slice(merges, func(i, j int) bool {
			if merges[i].rank != merges[j].rank {
				return merges[i].rank < merges[j].rank
			}
			if merges[i].pair.left != merges[j].pair.left {
				return merges[i].pair.left < merges[j].pair.left
			}
			return merges[i].pair.right < merges[j].pair.right
		})
		for _, merge := range merges {
			writeIdentityPart(h, fmt.Sprintf("merge:%d", merge.rank))
			writeIdentityPart(h, merge.pair.left)
			writeIdentityPart(h, merge.pair.right)
		}
		// Preserve this slice's effective match order. Equal-length duplicate
		// entries can select different IDs, so re-sorting would hide behavior.
		for _, token := range t.addedByContent {
			writeIdentityPart(h, fmt.Sprintf("added:%d", token.id))
			writeIdentityPart(h, token.content)
			if token.singleWord || token.lstrip || token.rstrip {
				writeIdentityPart(h, fmt.Sprintf("match:%t/%t/%t", token.singleWord, token.lstrip, token.rstrip))
			}
		}
		specialIDs := make([]int, 0, len(t.special))
		for id := range t.special {
			specialIDs = append(specialIDs, id)
		}
		sort.Ints(specialIDs)
		for _, id := range specialIDs {
			writeIdentityPart(h, fmt.Sprintf("special:%d", id))
			writeIdentityPart(h, t.special[id])
		}
		t.identity = "sha256:" + hex.EncodeToString(h.Sum(nil))
	})
	return t.identity
}

func writeIdentityPart(h interface{ Write([]byte) (int, error) }, value string) {
	var size [8]byte
	binary.BigEndian.PutUint64(size[:], uint64(len(value)))
	_, _ = h.Write(size[:])
	_, _ = h.Write([]byte(value))
}

// Encode applies the HF fast ByteLevel-BPE path this leaf supports: added special
// tokens are matched literally, normal text is split by the model's pre-tokenizer,
// then merged by tokenizer.json ranks.
func (t *Tokenizer) Encode(text string) ([]int, error) {
	return t.encode(text, nil)
}

func (t *Tokenizer) encode(text string, memo *encodeRunMemo) ([]int, error) {
	if t.spm != nil {
		return t.EncodeSPM(text, false, true)
	}
	if t.mergeRank == nil {
		return nil, ErrEncodeUnsupported
	}
	if memo == nil && len(text) > parallelEncodeMinBytes && !t.metaspace {
		if ids, err := t.encodeParallel(text); err != nil || ids != nil {
			return ids, err
		}
	}
	var ids []int
	end := len(text)
	if end > 0 {
		ids = make([]int, 0, end/3+8)
	}
	for run, search := 0, 0; run < end || search < end; {
		match, found := t.nextAddedMatch(text, run, search, end)
		chunk := ""
		if found {
			if run < match.start {
				chunk = text[run:match.start]
			}
		} else if run < end {
			chunk = text[run:end]
		}
		if chunk != "" {
			if cached, ok := memo.lookup(chunk); ok {
				ids = append(ids, cached...)
			} else {
				chunkStart := len(ids)
				var err error
				ids, err = t.appendOrdinary(ids, chunk, nil)
				if err != nil {
					return nil, err
				}
				memo.remember(chunk, ids[chunkStart:])
			}
		}
		if !found {
			break
		}
		ids = append(ids, match.id)
		run, search = match.end, match.next
	}
	return ids, nil
}

// ErrOrdinaryAddedToken marks ordinary text whose only vocabulary spelling is an
// added token, so it cannot be encoded without emitting that token's id.
var ErrOrdinaryAddedToken = errors.New("tokenizer: ordinary text resolves only to an added token")

// Segment is one span of text for EncodeSegments. Only Trusted text may spell an
// added or control token; the zero value is ordinary text.
type Segment struct {
	Text    string
	Trusted bool
}

// EncodeSegments encodes the concatenated segment text as Encode would, except that
// an added token is matched only where every byte of the match is Trusted. Text
// between matches stays one BPE chunk across segment seams, so benign text keeps
// Encode's ids, and that chunk never yields an added-token id. Behavior from the
// DeepInfer deployment notes at 774ce244; see third_party/deepinfer-token-injection/NOTICE.
func (t *Tokenizer) EncodeSegments(segs []Segment) ([]int, error) {
	if t.spm != nil {
		return t.spmEncodeSegments(segs, false, true)
	}
	if t.mergeRank == nil {
		return nil, ErrEncodeUnsupported
	}
	type span struct{ start, end int }
	var full strings.Builder
	var trusted []span
	for _, seg := range segs {
		start := full.Len()
		full.WriteString(seg.Text)
		if !seg.Trusted || seg.Text == "" {
			continue
		}
		if n := len(trusted); n > 0 && trusted[n-1].end == start {
			trusted[n-1].end = full.Len()
			continue
		}
		trusted = append(trusted, span{start, full.Len()})
	}
	text := full.String()
	var addedCheck func(int) bool
	if len(t.addedByContent) > 0 {
		addedCheck = t.getAddedMatcher().isAddedID
	}
	var ids []int
	if len(text) > 0 {
		ids = make([]int, 0, len(text)/3+8)
	}
	var err error
	run := 0
	for _, r := range trusted {
		for pos := r.start; pos < r.end; {
			match, found := t.nextAddedMatch(text, max(run, r.start), pos, r.end)
			if !found {
				break
			}
			if run < match.start {
				if ids, err = t.appendOrdinary(ids, text[run:match.start], addedCheck); err != nil {
					return nil, err
				}
			}
			ids = append(ids, match.id)
			run, pos = match.end, match.next
		}
	}
	return t.appendOrdinary(ids, text[run:], addedCheck)
}

func (t *Tokenizer) appendOrdinary(ids []int, chunk string, addedCheck func(int) bool) ([]int, error) {
	if chunk == "" {
		return ids, nil
	}
	if !t.metaspace && len(chunk) > parallelEncodeMinBytes {
		return t.appendOrdinaryParallel(ids, chunk, addedCheck)
	}
	return t.appendOrdinarySerial(ids, chunk, addedCheck)
}

func (t *Tokenizer) appendOrdinarySerial(ids []int, chunk string, addedCheck func(int) bool) ([]int, error) {
	if chunk == "" {
		return ids, nil
	}
	engine := t.getBPEEngine()
	sc := engine.getScratch()
	defer engine.putScratch(sc)
	return t.appendOrdinarySerialScratch(engine, sc, ids, chunk, addedCheck)
}

func (t *Tokenizer) appendOrdinarySerialScratch(engine *bpeEngine, sc *bpeScratch, ids []int, chunk string, addedCheck func(int) bool) ([]int, error) {
	if !t.metaspace {
		err := t.forEachOrdinaryPiece(chunk, func(piece string) error {
			var err error
			ids, err = engine.appendByteLevelPieceScratch(t, ids, piece, addedCheck, sc)
			return err
		})
		if err != nil {
			return nil, err
		}
		return ids, nil
	}
	isAdded := func(id int) bool {
		return addedCheck != nil && addedCheck(id)
	}
	err := t.forEachOrdinaryPiece(chunk, func(piece string) error {
		encoded := metaspaceEncode(piece)
		if t.ignoreMerges {
			if id, ok := t.tokenToID[encoded]; ok && !isAdded(id) {
				ids = append(ids, id)
				return nil
			}
		}
		syms, err := engine.bpeSymbolsScratch(t, encoded, sc)
		if err != nil {
			return err
		}
		for _, sym := range syms {
			id, ok := t.tokenToID[sym]
			if !ok {
				for i := 0; i < len(sym); i++ {
					bid, found := t.metaspaceByteID(sym[i])
					if !found || isAdded(bid) {
						return fmt.Errorf("tokenizer: no byte fallback for %q", sym)
					}
					ids = append(ids, bid)
				}
				continue
			}
			if !isAdded(id) {
				ids = append(ids, id)
				continue
			}
			for _, r := range sym {
				rid, ok := t.tokenToID[string(r)]
				if !ok || isAdded(rid) {
					return fmt.Errorf("%w: %q", ErrOrdinaryAddedToken, sym)
				}
				ids = append(ids, rid)
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return ids, nil
}

// Decode converts ids to text using the ByteLevel byte-to-unicode inverse mapping.
func (t *Tokenizer) Decode(ids []int) (string, error) {
	return t.getDecodedVocab().decodeFast(t, ids)
}

// TokenBytes returns the exact byte sequence token id decodes to, independent of
// any surrounding context — the raw bytes Decode emits for the single-id slice
// []int{id}. It is the id->bytes accessor the guided-decode logit-mask adapter
// (internal/model, #26) needs to test a candidate token against the byte-level
// guideddecode FSM: given a decoded prefix, a token may extend it only if its
// TokenBytes keep the decode on a valid tool-call-envelope path.
//
// Determinism (why this is unambiguous). BPE merge ranks affect only ENCODING
// (text->ids); the reverse id->bytes map is a plain per-token table lookup — the
// GPT-2 ByteLevel rune->byte inverse for a normal piece, the literal UTF-8 content
// bytes for a special token, or the SentencePiece byte-fallback / ▁->space mapping
// in metaspace mode — so there is no merge ambiguity on the decode side. A special
// token returns the bytes of its literal content (e.g. "<|im_end|>"), matching
// Decode, which emits special content verbatim.
//
// TokenBytes returns nil for an out-of-range id, a missing/sparse vocab slot, or a
// piece carrying a non-ByteLevel rune — i.e. any id that is not a decodable token.
// Every real token yields at least one byte, so nil unambiguously means "not an
// emittable token" (which the adapter masks out).
func (t *Tokenizer) TokenBytes(id int) []byte {
	return t.getDecodedVocab().tokenBytesFast(id)
}

// Vocab returns the number of id slots in the tokenizer.
func (t *Tokenizer) Vocab() int {
	return len(t.idToToken)
}

// SpecialTokens returns a copy of the special-token id->content table.
func (t *Tokenizer) SpecialTokens() map[int]string {
	cp := make(map[int]string, len(t.special))
	for id, tok := range t.special {
		cp[id] = tok
	}
	return cp
}

var byteLevelDecode = makeByteLevelDecode()

func makeByteLevelDecode() map[rune]byte {
	bs := make([]byte, 0, 256)
	for b := int('!'); b <= int('~'); b++ {
		bs = append(bs, byte(b))
	}
	for b := 0xA1; b <= 0xAC; b++ {
		bs = append(bs, byte(b))
	}
	for b := 0xAE; b <= 0xFF; b++ {
		bs = append(bs, byte(b))
	}
	seen := make(map[byte]bool, 256)
	for _, b := range bs {
		seen[b] = true
	}
	out := make(map[rune]byte, 256)
	for _, b := range bs {
		out[rune(b)] = b
	}
	n := 0
	for b := 0; b < 256; b++ {
		bb := byte(b)
		if seen[bb] {
			continue
		}
		out[rune(256+n)] = bb
		n++
	}
	return out
}

var byteLevelEncodeRune = makeByteLevelEncode()

func makeByteLevelEncode() map[byte]rune {
	out := make(map[byte]rune, len(byteLevelDecode))
	for r, b := range byteLevelDecode {
		out[b] = r
	}
	return out
}

func byteLevelEncode(s string) string {
	return byteLevelEncodeFast(s)
}

// bpe (the incremental merge-frontier implementation) lives in bpe_merge.go (#4263).

// preTokenizeByteLevel implements the GPT-2 ByteLevel(+Digits) pre-tokenizer used
// by SmolLM2 and bare-BPE fixtures: a leading space attaches only to a following
// letter/symbol run (` ?\p{L}+`), digits are isolated.
func preTokenizeByteLevel(s string) []string {
	var out []string
	for len(s) > 0 {
		if spaces := leadingSpaces(s); spaces > 0 {
			if spaces == len(s) {
				out = append(out, s)
				break
			}
			nextRune, _ := utf8.DecodeRuneInString(s[spaces:])
			nextIsNum := unicode.IsNumber(nextRune)
			if nextIsNum {
				out = append(out, s[:spaces])
				s = s[spaces:]
				continue
			}
			lastSize := 1
			if s[spaces-1] >= utf8.RuneSelf {
				_, lastSize = utf8.DecodeLastRuneInString(s[:spaces])
			}
			if spaces > lastSize {
				emit := spaces - lastSize
				out = append(out, s[:emit])
				s = s[emit:]
				continue
			}
			if s[0] == ' ' {
				piece, n := consumeNonSpaceWithOptionalSpace(s)
				out = append(out, piece)
				s = s[n:]
				continue
			}
			out = append(out, s[:spaces])
			s = s[spaces:]
			continue
		}
		if piece, n, ok := consumeContraction(s); ok {
			out = append(out, piece)
			s = s[n:]
			continue
		}
		r, size := utf8.DecodeRuneInString(s)
		if unicode.IsNumber(r) {
			out = append(out, s[:size])
			s = s[size:]
			continue
		}
		if unicode.IsLetter(r) {
			n := consumeRun(s, unicode.IsLetter)
			out = append(out, s[:n])
			s = s[n:]
			continue
		}
		if !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) {
			n := consumeRun(s, func(rr rune) bool {
				return !unicode.IsSpace(rr) && !unicode.IsLetter(rr) && !unicode.IsNumber(rr)
			})
			out = append(out, s[:n])
			s = s[n:]
			continue
		}
		out = append(out, s[:size])
		s = s[size:]
	}
	return out
}

func leadingSpaces(s string) int {
	return consumeRun(s, unicode.IsSpace)
}

func consumeNonSpaceWithOptionalSpace(s string) (string, int) {
	if s == "" || s[0] != ' ' {
		return "", 0
	}
	r, size := utf8.DecodeRuneInString(s[1:])
	if r == utf8.RuneError && size == 0 {
		return s[:1], 1
	}
	if unicode.IsLetter(r) {
		n := 1 + consumeRun(s[1:], unicode.IsLetter)
		return s[:n], n
	}
	if !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) {
		n := 1 + consumeRun(s[1:], func(rr rune) bool {
			return !unicode.IsSpace(rr) && !unicode.IsLetter(rr) && !unicode.IsNumber(rr)
		})
		return s[:n], n
	}
	return s[:1], 1
}

func consumeContraction(s string) (string, int, bool) {
	for _, suffix := range []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"} {
		if strings.HasPrefix(s, suffix) {
			return suffix, len(suffix), true
		}
	}
	return "", 0, false
}

func consumeRun(s string, pred func(rune) bool) int {
	n := 0
	for n < len(s) {
		r, size := utf8.DecodeRuneInString(s[n:])
		if !pred(r) {
			break
		}
		n += size
	}
	return n
}

// preTokenizeQwen implements the explicit Qwen2.5/Qwen3.6 Split regex:
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d)
//	  | [^\r\n\p{L}\p{N}]?\p{L}+
//	  | \p{N}
//	  |  ?[^\s\p{L}\p{N}]+[\r\n]*
//	  | \s*[\r\n]+
//	  | \s+(?!\S)
//	  | \s+
//
// applied left-to-right ("Isolated"). Go's RE2 cannot express the \s+(?!\S)
// negative lookahead, and the repo avoids non-vendored deps, so this is a
// hand-written scanner, gated byte-exact against llama.cpp in oracle_qwen_test.go.
// Unlike the ByteLevel default it attaches ANY non-newline/non-alnum char to a
// following letter run ("(n", "_case", "\tand").
func preTokenizeQwen(text string) []string { return preTokenizeWith(text, matchQwenAt) }

// preTokenizeWith is the shared left-to-right pre-tokenizer loop: at each position it
// greedily consumes the run matched by matchAt and, defensively (unreachable for valid
// input), emits a lone rune when nothing matches. The Qwen2 and GLM-4 pre-tokenizers
// differ ONLY in their per-position matcher, so both delegate here.
func preTokenizeWith(text string, matchAt func(rs []rune, i int) int) []string {
	rs := []rune(text)
	n := len(rs)
	var out []string
	for i := 0; i < n; {
		if m := matchAt(rs, i); m > 0 {
			out = append(out, string(rs[i:i+m]))
			i += m
		} else {
			out = append(out, string(rs[i:i+1]))
			i++
		}
	}
	return out
}

func isL(r rune) bool     { return unicode.IsLetter(r) }
func isQwenL(r rune) bool { return unicode.IsLetter(r) || unicode.IsMark(r) }
func isN(r rune) bool     { return unicode.IsNumber(r) }
func isWS(r rune) bool    { return unicode.IsSpace(r) }

// preTokenizeGLM4 implements the GLM-4 / ChatGLM4 (llama.cpp LLAMA_VOCAB_PRE_TYPE_CHATGLM4)
// pre-tokenizer. Its regex is IDENTICAL to Qwen2's EXCEPT the number alternative: GLM-4 groups
// digits in runs of 1-3 (`\p{N}{1,3}`) where Qwen2 emits one digit at a time (`\p{N}`). GLM-5.2's
// GGUF carries tokenizer.ggml.pre=glm4; before this it fell through to GPT-2 ByteLevel (a different
// regex family), so GLM-5.2 prompts tokenized WRONG and the model produced garbage output.
func preTokenizeGLM4(text string) []string { return preTokenizeWith(text, matchGLM4At) }

// matchGLM4At is matchQwenAt with the number alternative widened to \p{N}{1,3}. A leading digit is
// never consumed by the contraction or letter alternatives, so intercepting it here — before
// delegating the rest to matchQwenAt — reproduces GLM-4's digit-triplet grouping while sharing
// Qwen's (byte-exact, oracle-gated) handling of every other alternative.
func matchGLM4At(rs []rune, i int) int {
	if isN(rs[i]) {
		j := i
		for j < len(rs) && j-i < 3 && isN(rs[j]) {
			j++
		}
		return j - i
	}
	return matchQwenAt(rs, i)
}

// matchQwenAt returns the rune length of the first Qwen alternative matching at i.
func matchQwenAt(rs []rune, i int) int {
	n := len(rs)
	r := rs[i]

	// 1. contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
	if r == '\'' && i+1 < n {
		c1 := unicode.ToLower(rs[i+1])
		if i+2 < n {
			c2 := unicode.ToLower(rs[i+2])
			if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
				return 3
			}
		}
		if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
			return 2
		}
	}

	// 2. [^\r\n\p{L}\p{N}]?\p{L}+
	{
		j := i
		if r != '\r' && r != '\n' && !isQwenL(r) && !isN(r) {
			j++
		}
		k := j
		for k < n && isQwenL(rs[k]) {
			k++
		}
		if k > j {
			return k - i
		}
	}

	// 3. \p{N}
	if isN(r) {
		return 1
	}

	// 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
	{
		j := i
		if r == ' ' {
			j++
		}
		start := j
		for j < n && !isWS(rs[j]) && !isQwenL(rs[j]) && !isN(rs[j]) {
			j++
		}
		if j > start {
			for j < n && (rs[j] == '\r' || rs[j] == '\n') {
				j++
			}
			return j - i
		}
	}

	// 5. \s*[\r\n]+
	if isWS(r) {
		j := i
		lastNL := -1
		for j < n && isWS(rs[j]) {
			if rs[j] == '\r' || rs[j] == '\n' {
				lastNL = j
			}
			j++
		}
		if lastNL >= 0 {
			return lastNL - i + 1
		}
	}

	// 6. \s+(?!\S)  and  7. \s+
	if isWS(r) {
		j := i
		for j < n && isWS(rs[j]) {
			j++
		}
		runLen := j - i
		if j == n {
			return runLen
		}
		if runLen >= 2 {
			return runLen - 1
		}
		return runLen
	}

	return 0
}
