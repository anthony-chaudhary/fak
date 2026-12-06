package tokenizer

import "strings"

// preTokKind is the CLOSED set of pre-tokenizer/metaspace backends this leaf
// dispatches on. Both loaders — ParseJSON (tokenizer.json) and FromGGML (a GGUF
// checkpoint) — map their own input to one of these kinds, then resolvePreTokenizer
// turns the kind into the concrete split function and metaspace flag. Keeping the
// dispatch in one exhaustive switch is the point: before this, the two loaders each
// carried their own inline dispatch and silently diverged — a GLM-4 tokenizer loaded
// through the JSON path missed the GLM-4 branch the GGML path had and got the GPT-2
// ByteLevel splitter instead, a wrong-tokens bug (#4265). Adding a family now means
// one new kind + one case here, and both loaders pick it up.
type preTokKind int

const (
	// preTokByteLevel is the GPT-2 ByteLevel/Digits default (GPT-2, SmolLM2, bare-BPE).
	preTokByteLevel preTokKind = iota
	// preTokQwen is the explicit Split-regex family (Qwen2.5/Qwen3.6): one digit at a time.
	preTokQwen
	// preTokGLM4 is GLM-4/ChatGLM4: Qwen's split with digits grouped in runs of 1-3.
	preTokGLM4
	// preTokMetaspace is the SentencePiece metaspace BPE (Gemma 4): ▁-marked literal text.
	preTokMetaspace
	// preTokDeepSeek3 is llama.cpp's DeepSeek-V3/JoyAI three-regex sequence
	// (DeepSeek-V4.1-Flash GGUFs carry tokenizer.ggml.pre=joyai-llm).
	preTokDeepSeek3
	// preTokO200k is the o200k Split regex (Inkling 2): case-aware letter words,
	// combining marks kept with their letters, digits in runs of 1-3.
	preTokO200k
)

// resolvePreTokenizer maps a closed pre-tokenizer kind to the split function and the
// metaspace flag both loaders install on the Tokenizer. This is the SINGLE dispatch
// seam: it is exhaustive over preTokKind, so a call site can never silently miss a
// family. The default arm is preTokByteLevel, the GPT-2 fallback both loaders already used.
func resolvePreTokenizer(kind preTokKind) (split func(string) []string, metaspace bool) {
	switch kind {
	case preTokQwen:
		return preTokenizeQwen, false
	case preTokGLM4:
		return preTokenizeGLM4, false
	case preTokDeepSeek3:
		return preTokenizeDeepSeek3, false
	case preTokO200k:
		return preTokenizeO200k, false
	case preTokMetaspace:
		// Gemma BPEs the ▁-marked literal chunk directly; Encode keys off metaspace and
		// does not regex-split, so the ByteLevel splitter is the inert placeholder here
		// (matching the pre-unification FromGGML behavior exactly).
		return preTokenizeByteLevel, true
	default: // preTokByteLevel
		return preTokenizeByteLevel, false
	}
}

func forEachPieceByKind(kind preTokKind, text string, emit func(string) error) error {
	switch kind {
	case preTokQwen:
		return forEachPieceQwen(text, emit)
	case preTokGLM4:
		return forEachPieceGLM4(text, emit)
	case preTokDeepSeek3:
		return forEachPieceDeepSeek3(text, emit)
	case preTokO200k:
		return forEachPieceO200k(text, emit)
	default:
		return forEachPieceByteLevel(text, emit)
	}
}

// jsonPreTokKind maps a tokenizer.json pre_tokenizer config to the closed kind. A Split
// stage marks the explicit-regex family (Qwen/GLM-4); within it, GLM-4 is the variant
// whose regex groups digits in runs of 1-3. Anything without a Split is the GPT-2
// ByteLevel default. (Gemma's Metaspace never reaches here — ParseJSON requires a
// ByteLevel decoder and rejects the Gemma tokenizer.json upstream.)
func jsonPreTokKind(c preTokConfig) preTokKind {
	if !c.hasSplit() {
		return preTokByteLevel
	}
	// o200k also groups digits as \p{N}{1,3}, so it must be recognized before GLM-4.
	if c.hasO200kLetterClasses() {
		return preTokO200k
	}
	if c.hasGLM4DigitGrouping() {
		return preTokGLM4
	}
	return preTokQwen
}

// ggmlPreTokKind maps a GGUF pre-tokenizer/arch hint (tokenizer.ggml.pre, or the
// general.architecture fallback) to the closed kind, keeping FromGGML byte-exact with
// llama.cpp's own hint-driven dispatch. Order mirrors the pre-unification FromGGML:
// Qwen and GLM-4 select their explicit splitters; the Gemma hint selects metaspace;
// the exact deepseek-v3/joyai-llm hints select the DeepSeek-V3 sequence; everything
// else is the GPT-2 ByteLevel default.
func ggmlPreTokKind(pre string) preTokKind {
	switch {
	case isQwenPreTokenizer(pre):
		return preTokQwen
	case isGLM4PreTokenizer(pre):
		return preTokGLM4
	case isMetaspaceTokenizer(pre):
		return preTokMetaspace
	case isDeepSeek3PreTokenizer(pre):
		return preTokDeepSeek3
	case isO200kPreTokenizer(pre):
		return preTokO200k
	default:
		return preTokByteLevel
	}
}

// hasGLM4DigitGrouping reports whether any Split stage's regex carries GLM-4's
// digit-triplet grouping marker (\p{N}{1,3}) — the ONE feature that distinguishes a
// GLM-4/ChatGLM4 tokenizer.json from a Qwen one. Both families use an explicit Split,
// so hasSplit alone cannot tell them apart; before this the JSON path routed every
// Split tokenizer to the Qwen splitter and mis-grouped GLM-4 digits (#4265). It walks
// a Sequence recursively, matching the shape hasSplit already trusts.
func (c preTokConfig) hasGLM4DigitGrouping() bool {
	if c.Type == "Split" && strings.Contains(c.Pattern.Regex, `\p{N}{1,3}`) {
		return true
	}
	for _, p := range c.Pretokenizers {
		if p.hasGLM4DigitGrouping() {
			return true
		}
	}
	return false
}

// hasO200kLetterClasses reports whether any Split stage uses o200k's case-split
// letter classes, the feature that separates it from the Qwen and GLM-4 regexes.
func (c preTokConfig) hasO200kLetterClasses() bool {
	if c.Type == "Split" && strings.Contains(c.Pattern.Regex, `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`) {
		return true
	}
	for _, p := range c.Pretokenizers {
		if p.hasO200kLetterClasses() {
			return true
		}
	}
	return false
}

// isO200kPreTokenizer matches the GGUF hints that carry the o200k split. Only
// inkling2 is mapped: it is the hint with a reference corpus in testdata.
func isO200kPreTokenizer(pre string) bool {
	return strings.EqualFold(pre, "inkling2")
}
