package ctxmmu

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"hash"
	"math/bits"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/canon"
)

const (
	DefaultStagingRingCapacity = 64
	DefaultHazardOverlapBytes  = 128
	minRepeatDetectBytes       = 512
	repeatChunkBytes           = 16
	swarWordSize               = 8
	tokenPackBytes             = 4
	minMarkerPrefixBytes       = 3
	maxMarkerPrefixBytes       = 4
	asciiLowerMaskByte         = 0x20
	asciiUpperMin              = 'A'
	asciiUpperMax              = 'Z'
	byteTableSize              = 256
	swarBroadcastCase          = uint64(0x2020202020202020)
	swarLoMask                 = uint64(0x0101010101010101)
	swarHiMask                 = uint64(0x8080808080808080)
	shiftBits32                = 32

	blake3BlockBytes     = 64
	blake3ChunkBytes     = 1024
	blake3OutBytes       = 32
	blake3WordsPerCV     = 8
	blake3WordsPerBlock  = 16
	blake3MaxStackDepth  = 54
	blake3Rounds         = 7
	blake3Rot16          = -16
	blake3Rot12          = -12
	blake3Rot8           = -8
	blake3Rot7           = -7
	blake3FlagChunkStart = uint32(1)
	blake3FlagChunkEnd   = uint32(2)
	blake3FlagParent     = uint32(4)
	blake3FlagRoot       = uint32(8)

	blake3IV0 = uint32(0x6A09E667)
	blake3IV1 = uint32(0xBB67AE85)
	blake3IV2 = uint32(0x3C6EF372)
	blake3IV3 = uint32(0xA54FF53A)
	blake3IV4 = uint32(0x510E527F)
	blake3IV5 = uint32(0x9B05688C)
	blake3IV6 = uint32(0x1F83D9AB)
	blake3IV7 = uint32(0x5BE0CD19)

	blake3Idx0  = 0
	blake3Idx1  = 1
	blake3Idx2  = 2
	blake3Idx3  = 3
	blake3Idx4  = 4
	blake3Idx5  = 5
	blake3Idx6  = 6
	blake3Idx7  = 7
	blake3Idx8  = 8
	blake3Idx9  = 9
	blake3Idx10 = 10
	blake3Idx11 = 11
	blake3Idx12 = 12
	blake3Idx13 = 13
	blake3Idx14 = 14
	blake3Idx15 = 15
)

type ShadowLeafState uint32

const (
	ShadowStateEmpty ShadowLeafState = iota
	ShadowStateStaging
	ShadowStateStaged
	ShadowStateResident
	ShadowStateAbandoned
)

var (
	ErrStagingClosed   = errors.New("ctxmmu: async staging session closed")
	ErrShadowNotStaged = errors.New("ctxmmu: shadow leaf is not in staged state")
)

var blake3IV = [blake3WordsPerCV]uint32{
	blake3IV0, blake3IV1, blake3IV2, blake3IV3,
	blake3IV4, blake3IV5, blake3IV6, blake3IV7,
}

var blake3Perm = [blake3WordsPerBlock]int{
	blake3Idx2, blake3Idx6, blake3Idx3, blake3Idx10,
	blake3Idx7, blake3Idx0, blake3Idx4, blake3Idx13,
	blake3Idx1, blake3Idx11, blake3Idx12, blake3Idx5,
	blake3Idx9, blake3Idx14, blake3Idx15, blake3Idx8,
}

var hazardShortPrefixes [][]byte
var hazardLeadMask [byteTableSize]bool
var swarLeadTargets []byte

func init() {
	seeds := []string{"sk-", "akia", "----", "ghp_", "xoxb", "xoxa", "xoxp", "xoxr", "xoxs"}
	for _, m := range canon.InjectionMarkers {
		trimmed := strings.ToLower(m)
		if len(trimmed) >= maxMarkerPrefixBytes {
			seeds = append(seeds, trimmed[:maxMarkerPrefixBytes])
		} else if len(trimmed) >= minMarkerPrefixBytes {
			seeds = append(seeds, trimmed)
		} else if len(trimmed) > 0 {
			seeds = append(seeds, trimmed)
		}
	}
	seenPrefix := map[string]bool{}
	seenLead := map[byte]bool{}
	for _, s := range seeds {
		low := strings.ToLower(s)
		if low == "" || seenPrefix[low] {
			continue
		}
		seenPrefix[low] = true
		b := []byte(low)
		hazardShortPrefixes = append(hazardShortPrefixes, b)
		lead := foldLowerASCII(b[0])
		hazardLeadMask[lead] = true
		if !seenLead[lead] {
			seenLead[lead] = true
			swarLeadTargets = append(swarLeadTargets, lead)
		}
	}
}

func foldLowerASCII(b byte) byte {
	if b >= asciiUpperMin && b <= asciiUpperMax {
		return b | asciiLowerMaskByte
	}
	return b
}

func swarBroadcastByte(b byte) uint64 {
	return uint64(b) * swarLoMask
}

func swarHasZeroByte(x uint64) bool {
	return ((x - swarLoMask) & ^x & swarHiMask) != 0
}

func SWARMayContainHazard(b []byte) bool {
	n := len(b)
	if n == 0 {
		return false
	}
	if n >= minRepeatDetectBytes && string(b[:repeatChunkBytes]) == string(b[repeatChunkBytes:repeatChunkBytes*2]) {
		return true
	}

	i := 0
	for ; i+swarWordSize <= n; i += swarWordSize {
		word := binary.LittleEndian.Uint64(b[i : i+swarWordSize])
		folded := word | swarBroadcastCase
		hitWord := false
		for _, lead := range swarLeadTargets {
			if swarHasZeroByte(folded ^ swarBroadcastByte(lead)) {
				hitWord = true
				break
			}
		}
		if !hitWord {
			continue
		}
		for pos := i; pos < i+swarWordSize; pos++ {
			if hazardPrefixAt(b, pos) {
				return true
			}
		}
	}
	for ; i < n; i++ {
		if hazardPrefixAt(b, i) {
			return true
		}
	}
	return false
}

func hazardPrefixAt(b []byte, pos int) bool {
	lead := foldLowerASCII(b[pos])
	if !hazardLeadMask[lead] {
		return false
	}
	rem := b[pos:]
	for _, p := range hazardShortPrefixes {
		if len(rem) < len(p) || foldLowerASCII(rem[0]) != p[0] {
			continue
		}
		matched := true
		for j := 1; j < len(p); j++ {
			if foldLowerASCII(rem[j]) != p[j] {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

type Blake3Hasher struct {
	chunkCV      [blake3WordsPerCV]uint32
	chunkCounter uint64
	buf          [blake3BlockBytes]byte
	bufLen       int
	blocksDone   int
	cvStack      [blake3MaxStackDepth][blake3WordsPerCV]uint32
	stackLen     int
}

func NewBlake3Hasher() *Blake3Hasher {
	return &Blake3Hasher{chunkCV: blake3IV}
}

func (h *Blake3Hasher) chunkStartFlag() uint32 {
	if h.blocksDone == 0 {
		return blake3FlagChunkStart
	}
	return 0
}

func (h *Blake3Hasher) WriteZeroCopy(p []byte) {
	for len(p) > 0 {
		if h.blocksDone*blake3BlockBytes+h.bufLen == blake3ChunkBytes {
			chunkCV := h.finishCurrentChunk(false)
			h.addChunkCV(chunkCV, h.chunkCounter+1)
			h.chunkCV = blake3IV
			h.chunkCounter++
			h.bufLen = 0
			h.blocksDone = 0
		}

		if h.bufLen == blake3BlockBytes {
			var words [blake3WordsPerBlock]uint32
			decodeLittleEndianWords(&words, h.buf[:])
			out := blake3Compress(h.chunkCV, words, h.chunkCounter, blake3BlockBytes, h.chunkStartFlag())
			copy(h.chunkCV[:], out[:blake3WordsPerCV])
			h.blocksDone++
			h.bufLen = 0
		}

		if h.bufLen == 0 && len(p) > blake3BlockBytes && (h.blocksDone+1)*blake3BlockBytes < blake3ChunkBytes {
			var words [blake3WordsPerBlock]uint32
			decodeLittleEndianWords(&words, p[:blake3BlockBytes])
			out := blake3Compress(h.chunkCV, words, h.chunkCounter, blake3BlockBytes, h.chunkStartFlag())
			copy(h.chunkCV[:], out[:blake3WordsPerCV])
			h.blocksDone++
			p = p[blake3BlockBytes:]
			continue
		}

		chunkRem := blake3ChunkBytes - (h.blocksDone*blake3BlockBytes + h.bufLen)
		blockRem := blake3BlockBytes - h.bufLen
		take := len(p)
		if take > blockRem {
			take = blockRem
		}
		if take > chunkRem {
			take = chunkRem
		}
		copy(h.buf[h.bufLen:h.bufLen+take], p[:take])
		h.bufLen += take
		p = p[take:]
	}
}

func (h *Blake3Hasher) finishCurrentChunk(isSingleRoot bool) [blake3WordsPerCV]uint32 {
	var padded [blake3BlockBytes]byte
	copy(padded[:h.bufLen], h.buf[:h.bufLen])
	var words [blake3WordsPerBlock]uint32
	decodeLittleEndianWords(&words, padded[:])
	flags := h.chunkStartFlag() | blake3FlagChunkEnd
	if isSingleRoot {
		flags |= blake3FlagRoot
	}
	out := blake3Compress(h.chunkCV, words, h.chunkCounter, uint32(h.bufLen), flags)
	var cv [blake3WordsPerCV]uint32
	copy(cv[:], out[:blake3WordsPerCV])
	return cv
}

func (h *Blake3Hasher) addChunkCV(newCV [blake3WordsPerCV]uint32, totalChunks uint64) {
	for totalChunks&1 == 0 && h.stackLen > 0 {
		h.stackLen--
		left := h.cvStack[h.stackLen]
		newCV = blake3ParentCV(left, newCV, false)
		totalChunks >>= 1
	}
	h.cvStack[h.stackLen] = newCV
	h.stackLen++
}

func (h *Blake3Hasher) Sum256() [blake3OutBytes]byte {
	snap := *h
	if snap.stackLen == 0 {
		cv := snap.finishCurrentChunk(true)
		return encodeLittleEndianCV(cv)
	}
	cv := snap.finishCurrentChunk(false)
	for snap.stackLen > 0 {
		snap.stackLen--
		left := snap.cvStack[snap.stackLen]
		isRoot := snap.stackLen == 0
		cv = blake3ParentCV(left, cv, isRoot)
	}
	return encodeLittleEndianCV(cv)
}

func (h *Blake3Hasher) SumHex() string {
	sum := h.Sum256()
	return hex.EncodeToString(sum[:])
}

func Blake3Sum256(b []byte) [blake3OutBytes]byte {
	h := NewBlake3Hasher()
	h.WriteZeroCopy(b)
	return h.Sum256()
}

func Blake3Hex(b []byte) string {
	sum := Blake3Sum256(b)
	return hex.EncodeToString(sum[:])
}

func blake3ParentCV(left, right [blake3WordsPerCV]uint32, isRoot bool) [blake3WordsPerCV]uint32 {
	var block [blake3WordsPerBlock]uint32
	copy(block[:blake3WordsPerCV], left[:])
	copy(block[blake3WordsPerCV:], right[:])
	flags := blake3FlagParent
	if isRoot {
		flags |= blake3FlagRoot
	}
	out := blake3Compress(blake3IV, block, 0, blake3BlockBytes, flags)
	var cv [blake3WordsPerCV]uint32
	copy(cv[:], out[:blake3WordsPerCV])
	return cv
}

func decodeLittleEndianWords(dst *[blake3WordsPerBlock]uint32, src []byte) {
	for i := 0; i < blake3WordsPerBlock; i++ {
		off := i * tokenPackBytes
		dst[i] = binary.LittleEndian.Uint32(src[off : off+tokenPackBytes])
	}
}

func encodeLittleEndianCV(cv [blake3WordsPerCV]uint32) [blake3OutBytes]byte {
	var out [blake3OutBytes]byte
	for i := 0; i < blake3WordsPerCV; i++ {
		off := i * tokenPackBytes
		binary.LittleEndian.PutUint32(out[off:off+tokenPackBytes], cv[i])
	}
	return out
}

func blake3MixG(s *[blake3WordsPerBlock]uint32, a, b, c, d int, mx, my uint32) {
	s[a] = s[a] + s[b] + mx
	s[d] = bits.RotateLeft32(s[d]^s[a], blake3Rot16)
	s[c] = s[c] + s[d]
	s[b] = bits.RotateLeft32(s[b]^s[c], blake3Rot12)
	s[a] = s[a] + s[b] + my
	s[d] = bits.RotateLeft32(s[d]^s[a], blake3Rot8)
	s[c] = s[c] + s[d]
	s[b] = bits.RotateLeft32(s[b]^s[c], blake3Rot7)
}

func blake3Round(s *[blake3WordsPerBlock]uint32, m *[blake3WordsPerBlock]uint32) {
	blake3MixG(s, blake3Idx0, blake3Idx4, blake3Idx8, blake3Idx12, m[blake3Idx0], m[blake3Idx1])
	blake3MixG(s, blake3Idx1, blake3Idx5, blake3Idx9, blake3Idx13, m[blake3Idx2], m[blake3Idx3])
	blake3MixG(s, blake3Idx2, blake3Idx6, blake3Idx10, blake3Idx14, m[blake3Idx4], m[blake3Idx5])
	blake3MixG(s, blake3Idx3, blake3Idx7, blake3Idx11, blake3Idx15, m[blake3Idx6], m[blake3Idx7])
	blake3MixG(s, blake3Idx0, blake3Idx5, blake3Idx10, blake3Idx15, m[blake3Idx8], m[blake3Idx9])
	blake3MixG(s, blake3Idx1, blake3Idx6, blake3Idx11, blake3Idx12, m[blake3Idx10], m[blake3Idx11])
	blake3MixG(s, blake3Idx2, blake3Idx7, blake3Idx8, blake3Idx13, m[blake3Idx12], m[blake3Idx13])
	blake3MixG(s, blake3Idx3, blake3Idx4, blake3Idx9, blake3Idx14, m[blake3Idx14], m[blake3Idx15])
}

func blake3Compress(cv [blake3WordsPerCV]uint32, block [blake3WordsPerBlock]uint32, counter uint64, blockLen, flags uint32) [blake3WordsPerBlock]uint32 {
	state := [blake3WordsPerBlock]uint32{
		cv[blake3Idx0], cv[blake3Idx1], cv[blake3Idx2], cv[blake3Idx3],
		cv[blake3Idx4], cv[blake3Idx5], cv[blake3Idx6], cv[blake3Idx7],
		blake3IV0, blake3IV1, blake3IV2, blake3IV3,
		uint32(counter), uint32(counter >> shiftBits32), blockLen, flags,
	}
	msg := block
	for r := 0; r < blake3Rounds; r++ {
		blake3Round(&state, &msg)
		if r+1 < blake3Rounds {
			var permuted [blake3WordsPerBlock]uint32
			for i := 0; i < blake3WordsPerBlock; i++ {
				permuted[i] = msg[blake3Perm[i]]
			}
			msg = permuted
		}
	}
	for i := 0; i < blake3WordsPerCV; i++ {
		state[i] ^= state[i+blake3WordsPerCV]
		state[i+blake3WordsPerCV] ^= cv[i]
	}
	return state
}

type ShadowLeaf struct {
	Key          string
	Tokens       []int
	Bytes        int
	Blake3Digest string
	SHA256Digest string
	PagedHandle  abi.Ref
	state        atomic.Uint32
}

func (l *ShadowLeaf) State() ShadowLeafState {
	if l == nil {
		return ShadowStateEmpty
	}
	return ShadowLeafState(l.state.Load())
}

type shadowSlot struct {
	staged   atomic.Pointer[ShadowLeaf]
	resident atomic.Pointer[ShadowLeaf]
}

type ShadowLeafSink interface {
	OnShadowPromoted(key string, tokens []int, blake3Digest string)
}

type ShadowRadixTree struct {
	slots sync.Map
	trie  *PromptTrie
	sink  ShadowLeafSink
}

func NewShadowRadixTree(trie *PromptTrie) *ShadowRadixTree {
	return &ShadowRadixTree{trie: trie}
}

func (t *ShadowRadixTree) SetSink(s ShadowLeafSink) {
	if t != nil {
		t.sink = s
	}
}

func (t *ShadowRadixTree) slotFor(key string) *shadowSlot {
	if existing, ok := t.slots.Load(key); ok {
		return existing.(*shadowSlot)
	}
	fresh := &shadowSlot{}
	actual, _ := t.slots.LoadOrStore(key, fresh)
	return actual.(*shadowSlot)
}

func (t *ShadowRadixTree) StageShadowLeaf(leaf *ShadowLeaf) {
	if t == nil || leaf == nil || leaf.Key == "" {
		return
	}
	leaf.state.Store(uint32(ShadowStateStaged))
	slot := t.slotFor(leaf.Key)
	if prev := slot.staged.Swap(leaf); prev != nil && prev != leaf {
		prev.state.Store(uint32(ShadowStateAbandoned))
	}
}

func (t *ShadowRadixTree) PromoteShadowLeaf(key string) (*ShadowLeaf, error) {
	if t == nil || key == "" {
		return nil, ErrShadowNotStaged
	}
	slot := t.slotFor(key)
	staged := slot.staged.Swap(nil)
	if staged == nil {
		return nil, ErrShadowNotStaged
	}
	if !staged.state.CompareAndSwap(uint32(ShadowStateStaged), uint32(ShadowStateResident)) {
		return nil, ErrShadowNotStaged
	}
	slot.resident.Store(staged)
	if t.sink != nil {
		t.sink.OnShadowPromoted(key, staged.Tokens, staged.Blake3Digest)
	}
	return staged, nil
}

func (t *ShadowRadixTree) AbandonShadowLeaf(key string) bool {
	if t == nil || key == "" {
		return false
	}
	slot := t.slotFor(key)
	staged := slot.staged.Swap(nil)
	if staged == nil {
		return false
	}
	staged.state.Store(uint32(ShadowStateAbandoned))
	return true
}

func (t *ShadowRadixTree) ResidentLeaf(key string) (*ShadowLeaf, bool) {
	if t == nil || key == "" {
		return nil, false
	}
	raw, ok := t.slots.Load(key)
	if !ok {
		return nil, false
	}
	leaf := raw.(*shadowSlot).resident.Load()
	if leaf == nil || leaf.State() != ShadowStateResident {
		return nil, false
	}
	return leaf, true
}

func (t *ShadowRadixTree) StagedLeaf(key string) (*ShadowLeaf, bool) {
	if t == nil || key == "" {
		return nil, false
	}
	raw, ok := t.slots.Load(key)
	if !ok {
		return nil, false
	}
	leaf := raw.(*shadowSlot).staged.Load()
	if leaf == nil || leaf.State() != ShadowStateStaged {
		return nil, false
	}
	return leaf, true
}

type StagingRing struct {
	slots    []atomic.Pointer[[]byte]
	mask     uint64
	head     atomic.Uint64
	tail     atomic.Uint64
	slotSeq  []atomic.Uint64
	overflow atomic.Int64
}

func NewStagingRing(capacity int) *StagingRing {
	capPow2 := normalizePow2(capacity)
	r := &StagingRing{
		slots:   make([]atomic.Pointer[[]byte], capPow2),
		mask:    uint64(capPow2 - 1),
		slotSeq: make([]atomic.Uint64, capPow2),
	}
	for i := 0; i < capPow2; i++ {
		r.slotSeq[i].Store(uint64(i))
	}
	return r
}

func normalizePow2(n int) int {
	if n <= 2 {
		return DefaultStagingRingCapacity
	}
	p := 1
	for p < n {
		p <<= 1
	}
	return p
}

func (r *StagingRing) TryPush(chunk []byte) bool {
	box := new([]byte)
	*box = chunk
	for {
		pos := r.head.Load()
		idx := pos & r.mask
		seq := r.slotSeq[idx].Load()
		diff := int64(seq) - int64(pos)
		if diff == 0 {
			if r.head.CompareAndSwap(pos, pos+1) {
				r.slots[idx].Store(box)
				r.slotSeq[idx].Store(pos + 1)
				return true
			}
		} else if diff < 0 {
			r.overflow.Add(1)
			return false
		}
	}
}

func (r *StagingRing) TryPop() ([]byte, bool) {
	for {
		pos := r.tail.Load()
		idx := pos & r.mask
		seq := r.slotSeq[idx].Load()
		diff := int64(seq) - int64(pos+1)
		if diff == 0 {
			if r.tail.CompareAndSwap(pos, pos+1) {
				box := r.slots[idx].Swap(nil)
				r.slotSeq[idx].Store(pos + r.mask + 1)
				if box == nil {
					return nil, true
				}
				return *box, true
			}
		} else if diff < 0 {
			return nil, false
		}
	}
}

func (r *StagingRing) OverflowCount() int64 {
	if r == nil {
		return 0
	}
	return r.overflow.Load()
}

type AsyncStagingConfig struct {
	Key          string
	Tool         string
	RingCapacity int
	Tokenizer    func([]byte) []int
	Tree         *ShadowRadixTree
}

type AsyncCommitReceipt struct {
	Key              string
	Bytes            int
	Tokens           int
	ChunksStaged     int
	RingOverflows    int64
	Blake3Digest     string
	SHA256Digest     string
	ShadowPromoted   bool
	Quarantined      bool
	HazardCandidate  bool
	Reason           abi.ReasonCode
	TurnTransitionNS int64
}

type AsyncStagingPipeline struct {
	mmu      *MMU
	key      string
	toolName string
	ring     *StagingRing
	tree     *ShadowRadixTree
	tokenize func([]byte) []int
	notify   chan struct{}
	stopCh   chan struct{}
	doneCh   chan struct{}
	closed   atomic.Bool

	spillMu     sync.Mutex
	overflowBuf [][]byte

	chunksStaged     int
	hazardCandidate  bool
	unsafeReason     abi.ReasonCode
	unsafeDetected   bool
	sawDurableFrame  bool
	sawSessionFrame  bool
	blake3           *Blake3Hasher
	sha256Hash       hash.Hash
	bodyBuf          []byte
	overlapTail      []byte
	tokenCarry       [tokenPackBytes]byte
	tokenCarryLen    int
	stagedTokens     []int
	stagedSHA256Hex  string
	stagedBlake3Hex  string
	stagedDurability string
	durabilityReady  bool
	prePagedHandle   abi.Ref
}

func (m *MMU) NewAsyncStagingPipeline(cfg AsyncStagingConfig) *AsyncStagingPipeline {
	key := strings.TrimSpace(cfg.Key)
	if key == "" {
		key = "shadow-default"
	}
	tree := cfg.Tree
	if tree == nil {
		tree = defaultShadowRadixTree
	}
	ringCap := cfg.RingCapacity
	if ringCap <= 0 {
		ringCap = DefaultStagingRingCapacity
	}
	p := &AsyncStagingPipeline{
		mmu:        m,
		key:        key,
		toolName:   cfg.Tool,
		ring:       NewStagingRing(ringCap),
		tree:       tree,
		tokenize:   cfg.Tokenizer,
		notify:     make(chan struct{}, 1),
		stopCh:     make(chan struct{}),
		doneCh:     make(chan struct{}),
		blake3:     NewBlake3Hasher(),
		sha256Hash: sha256.New(),
	}
	go p.workerLoop()
	return p
}

var defaultShadowRadixTree = NewShadowRadixTree(NewPromptTrie())

func DefaultShadowRadixTree() *ShadowRadixTree {
	return defaultShadowRadixTree
}

func (p *AsyncStagingPipeline) OfferChunk(chunk []byte) bool {
	if p == nil || p.closed.Load() {
		return false
	}
	if len(chunk) == 0 {
		return true
	}
	copied := make([]byte, len(chunk))
	copy(copied, chunk)
	if p.ring.TryPush(copied) {
		p.signalWorker()
		return true
	}
	p.spillMu.Lock()
	p.overflowBuf = append(p.overflowBuf, copied)
	p.spillMu.Unlock()
	p.signalWorker()
	return false
}

func (p *AsyncStagingPipeline) OfferChunkZeroCopy(chunk []byte) bool {
	if p == nil || p.closed.Load() {
		return false
	}
	if len(chunk) == 0 {
		return true
	}
	if p.ring.TryPush(chunk) {
		p.signalWorker()
		return true
	}
	p.spillMu.Lock()
	p.overflowBuf = append(p.overflowBuf, chunk)
	p.spillMu.Unlock()
	p.signalWorker()
	return false
}

func (p *AsyncStagingPipeline) signalWorker() {
	select {
	case p.notify <- struct{}{}:
	default:
	}
}

func (p *AsyncStagingPipeline) workerLoop() {
	defer close(p.doneCh)
	for {
		drained := p.drainPending()
		if p.closed.Load() {
			p.drainPending()
			p.finalizeWorkerStage()
			return
		}
		if drained > 0 {
			continue
		}
		select {
		case <-p.notify:
		case <-p.stopCh:
		}
	}
}

func (p *AsyncStagingPipeline) drainPending() int {
	count := 0
	for {
		chunk, ok := p.ring.TryPop()
		if !ok {
			break
		}
		p.processChunk(chunk)
		count++
	}
	p.spillMu.Lock()
	spilled := p.overflowBuf
	p.overflowBuf = nil
	p.spillMu.Unlock()
	for _, chunk := range spilled {
		p.processChunk(chunk)
		count++
	}
	return count
}

func (p *AsyncStagingPipeline) processChunk(chunk []byte) {
	if len(chunk) == 0 {
		return
	}
	p.chunksStaged++
	p.blake3.WriteZeroCopy(chunk)
	_, _ = p.sha256Hash.Write(chunk)
	p.bodyBuf = append(p.bodyBuf, chunk...)

	window := chunk
	if len(p.overlapTail) > 0 {
		window = make([]byte, len(p.overlapTail)+len(chunk))
		copy(window, p.overlapTail)
		copy(window[len(p.overlapTail):], chunk)
	}

	if !p.unsafeDetected && SWARMayContainHazard(window) {
		p.hazardCandidate = true
		if reason, bad := ScreenBytes(window); bad {
			p.unsafeDetected = true
			p.unsafeReason = reason
		}
	}

	if !p.sawDurableFrame {
		if durableFrame.Match(window) {
			p.sawDurableFrame = true
		} else if !p.sawSessionFrame && sessionFrame.Match(window) {
			p.sawSessionFrame = true
		}
	}

	if len(p.bodyBuf) <= DefaultHazardOverlapBytes {
		p.overlapTail = append(p.overlapTail[:0], p.bodyBuf...)
	} else {
		p.overlapTail = append(p.overlapTail[:0], p.bodyBuf[len(p.bodyBuf)-DefaultHazardOverlapBytes:]...)
	}

	if p.tokenize == nil && !p.unsafeDetected {
		p.appendIncrementalWords(chunk)
	}
}

func (p *AsyncStagingPipeline) appendIncrementalWords(chunk []byte) {
	idx := 0
	if p.tokenCarryLen > 0 {
		need := tokenPackBytes - p.tokenCarryLen
		if len(chunk) < need {
			copy(p.tokenCarry[p.tokenCarryLen:], chunk)
			p.tokenCarryLen += len(chunk)
			return
		}
		copy(p.tokenCarry[p.tokenCarryLen:], chunk[:need])
		p.stagedTokens = append(p.stagedTokens, int(binary.LittleEndian.Uint32(p.tokenCarry[:])))
		p.tokenCarryLen = 0
		idx = need
	}
	for idx+tokenPackBytes <= len(chunk) {
		p.stagedTokens = append(p.stagedTokens, int(binary.LittleEndian.Uint32(chunk[idx:idx+tokenPackBytes])))
		idx += tokenPackBytes
	}
	if idx < len(chunk) {
		p.tokenCarryLen = len(chunk) - idx
		copy(p.tokenCarry[:p.tokenCarryLen], chunk[idx:])
	}
}

func (p *AsyncStagingPipeline) finalizeWorkerStage() {
	if !p.unsafeDetected && len(p.bodyBuf) >= minRepeatDetectBytes {
		if repeats(p.bodyBuf) {
			p.unsafeDetected = true
			p.unsafeReason = abi.ReasonOversize
		} else if p.hazardCandidate {
			if reason, bad := ScreenBytes(p.bodyBuf); bad {
				p.unsafeDetected = true
				p.unsafeReason = reason
			}
		}
	}

	p.stagedSHA256Hex = hex.EncodeToString(p.sha256Hash.Sum(nil))
	p.stagedBlake3Hex = p.blake3.SumHex()

	if p.unsafeDetected {
		p.tree.AbandonShadowLeaf(p.key)
		return
	}

	if p.tokenize != nil {
		p.stagedTokens = p.tokenize(p.bodyBuf)
	} else if p.tokenCarryLen > 0 {
		var tailWord [tokenPackBytes]byte
		copy(tailWord[:], p.tokenCarry[:p.tokenCarryLen])
		p.stagedTokens = append(p.stagedTokens, int(binary.LittleEndian.Uint32(tailWord[:])))
		p.tokenCarryLen = 0
	}

	switch {
	case p.sawDurableFrame:
		p.stagedDurability = DurabilityDurable
	case p.sawSessionFrame:
		p.stagedDurability = DurabilitySession
	default:
		p.stagedDurability = DurabilityTurn
	}
	p.durabilityReady = true

	var stagedCall *abi.ToolCall
	if p.toolName != "" {
		stagedCall = &abi.ToolCall{Tool: p.toolName}
	}
	var paged abi.Ref
	limit := OversizeBytes
	if p.mmu != nil {
		limit = p.mmu.oversizeThreshold(stagedCall, nil)
	}
	if p.mmu != nil && len(p.bodyBuf) > limit {
		paged = p.mmu.pageOut(context.Background(), p.bodyBuf)
		if paged.Digest != "" {
			p.mmu.stagePaged(paged.Digest, p.bodyBuf)
		}
	}
	p.prePagedHandle = paged

	leaf := &ShadowLeaf{
		Key:          p.key,
		Tokens:       p.stagedTokens,
		Bytes:        len(p.bodyBuf),
		Blake3Digest: p.stagedBlake3Hex,
		SHA256Digest: p.stagedSHA256Hex,
		PagedHandle:  paged,
	}
	p.tree.StageShadowLeaf(leaf)
}

func (p *AsyncStagingPipeline) FinishStaging() {
	if p == nil {
		return
	}
	if p.closed.CompareAndSwap(false, true) {
		close(p.stopCh)
	}
	<-p.doneCh
}

func (m *MMU) AdmitStaged(ctx context.Context, c *abi.ToolCall, r *abi.Result, p *AsyncStagingPipeline) (abi.Verdict, AsyncCommitReceipt) {
	commitBegan := time.Now()
	if p == nil {
		var v abi.Verdict
		if m != nil && r != nil {
			v = m.Admit(ctx, c, r)
		}
		return v, AsyncCommitReceipt{TurnTransitionNS: time.Since(commitBegan).Nanoseconds()}
	}

	p.FinishStaging()

	receipt := AsyncCommitReceipt{
		Key:             p.key,
		Bytes:           len(p.bodyBuf),
		ChunksStaged:    p.chunksStaged,
		RingOverflows:   p.ring.OverflowCount(),
		Blake3Digest:    p.stagedBlake3Hex,
		SHA256Digest:    p.stagedSHA256Hex,
		HazardCandidate: p.hazardCandidate,
	}

	if r == nil {
		r = &abi.Result{}
	}
	if r.Payload.Kind == 0 && len(r.Payload.Inline) == 0 && r.Payload.Digest == "" {
		r.Payload = abi.Ref{Kind: abi.RefInline, Inline: p.bodyBuf, Len: int64(len(p.bodyBuf))}
	}

	if m != nil && (m.Normalizer() != nil || len(abi.SemanticScreens()) > 0 || p.unsafeDetected) {
		p.tree.AbandonShadowLeaf(p.key)
		verdict := m.Admit(ctx, c, r)
		receipt.Reason = verdict.Reason
		receipt.Quarantined = verdict.Kind == abi.VerdictQuarantine
		receipt.TurnTransitionNS = time.Since(commitBegan).Nanoseconds()
		return verdict, receipt
	}

	promoted, err := p.tree.PromoteShadowLeaf(p.key)
	if err == nil && promoted != nil {
		receipt.ShadowPromoted = true
		receipt.Tokens = len(promoted.Tokens)
	}

	if m == nil {
		receipt.TurnTransitionNS = time.Since(commitBegan).Nanoseconds()
		return abi.Verdict{Kind: abi.VerdictAllow, By: "ctxmmu"}, receipt
	}

	atomic.AddInt64(&m.total, 1)
	class := p.stagedDurability
	if !p.durabilityReady {
		class = classifyDurability(c, p.bodyBuf)
	}
	limit := m.oversizeThreshold(c, r)
	if len(p.bodyBuf) > limit && m.oversizePagingSuppressed(ctx) {
		receipt.TurnTransitionNS = time.Since(commitBegan).Nanoseconds()
		return abi.Verdict{
			Kind: abi.VerdictAllow,
			By:   "ctxmmu",
			Meta: map[string]string{DurabilityKey: class, "oversize_paging_suppressed": OversizePagingSuppressedReason(ctx)},
		}, receipt
	}
	if len(p.bodyBuf) > limit {
		ptr, ok := m.commitPrePagedPointer(ctx, p.prePagedHandle, r.Payload, p.bodyBuf, "oversize")
		if ok {
			atomic.AddInt64(&m.paged, 1)
			receipt.TurnTransitionNS = time.Since(commitBegan).Nanoseconds()
			return abi.Verdict{
				Kind:    abi.VerdictTransform,
				By:      "ctxmmu",
				Payload: abi.TransformPayload{NewArgs: ptr},
				Meta:    map[string]string{DurabilityKey: class},
			}, receipt
		}
	}

	receipt.TurnTransitionNS = time.Since(commitBegan).Nanoseconds()
	return abi.Verdict{
		Kind: abi.VerdictAllow,
		By:   "ctxmmu",
		Meta: map[string]string{DurabilityKey: class},
	}, receipt
}

func (m *MMU) commitPrePagedPointer(ctx context.Context, prePaged, orig abi.Ref, body []byte, hint string) (abi.Ref, bool) {
	handle := prePaged
	if handle.Digest == "" {
		return m.pageToPointer(ctx, orig, body, hint)
	}
	stub := map[string]any{
		"_paged":         true,
		"ref":            handle.Digest,
		"retrieval_tool": "fak_context_restore",
		"size":           len(body),
		"len":            len(body),
		"retrieval_call": map[string]any{"id": handle.Digest},
		"hint":           hint,
	}
	ref, ok := putJSON(ctx, stub)
	if !ok || ref.Len >= PointerMax {
		return abi.Ref{}, false
	}
	digest := handle.Digest
	m.mu.Lock()
	if m.held != nil {
		if _, exists := m.held[digest]; !exists {
			m.held[digest] = handle
			m.order = append(m.order, digest)
			abi.PinResolved(handle)
		}
		if m.cleared != nil {
			m.cleared[digest] = true
		}
		m.touchLocked(digest, holdNowMillis())
		m.evictExcessLocked()
	}
	m.mu.Unlock()
	return ref, true
}
