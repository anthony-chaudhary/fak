package orchestration

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"time"
)

const swarmTailAnchorBytes = 128

type SwarmJSONLDelta struct {
	Lines      []string `json:"lines"`
	Offset     int64    `json:"offset"`
	DeltaBytes int64    `json:"delta_bytes"`
	Reset      bool     `json:"reset"`
	FileSize   int64    `json:"file_size"`
}

type SwarmJSONLTailer struct {
	Path     string
	Offset   int64
	HeadLen  int
	HeadHash [32]byte
	TailLen  int
	TailHash [32]byte
	lastInfo os.FileInfo
}

func NewSwarmJSONLTailer(path string) *SwarmJSONLTailer {
	return &SwarmJSONLTailer{Path: strings.TrimSpace(path)}
}

func (t *SwarmJSONLTailer) Reset() {
	if t == nil {
		return
	}
	t.Offset = 0
	t.HeadLen = 0
	t.HeadHash = [32]byte{}
	t.TailLen = 0
	t.TailHash = [32]byte{}
	t.lastInfo = nil
}

func (t *SwarmJSONLTailer) ReadDelta() (SwarmJSONLDelta, error) {
	if t == nil || strings.TrimSpace(t.Path) == "" {
		return SwarmJSONLDelta{}, fmt.Errorf("%w: tailer path is required", ErrSwarmInvalidRequest)
	}
	f, err := os.Open(t.Path)
	if err != nil {
		return SwarmJSONLDelta{}, err
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		return SwarmJSONLDelta{}, err
	}

	reset := false
	if t.Offset > 0 && !t.verifyAnchor(f, info) {
		t.Reset()
		reset = true
	}

	size := info.Size()
	if size == t.Offset {
		t.lastInfo = info
		return SwarmJSONLDelta{
			Offset:   t.Offset,
			Reset:    reset,
			FileSize: size,
		}, nil
	}

	if _, err := f.Seek(t.Offset, io.SeekStart); err != nil {
		return SwarmJSONLDelta{}, err
	}
	deltaBuf, err := io.ReadAll(f)
	if err != nil {
		return SwarmJSONLDelta{}, err
	}

	lastNL := bytes.LastIndexByte(deltaBuf, '\n')
	if lastNL < 0 {
		t.lastInfo = info
		return SwarmJSONLDelta{
			Offset:     t.Offset,
			DeltaBytes: int64(len(deltaBuf)),
			Reset:      reset,
			FileSize:   size,
		}, nil
	}

	complete := deltaBuf[:lastNL+1]
	newOffset := t.Offset + int64(len(complete))
	rawLines := bytes.Split(complete[:lastNL], []byte{'\n'})
	lines := make([]string, 0, len(rawLines))
	for _, line := range rawLines {
		trimmed := bytes.TrimSuffix(line, []byte{'\r'})
		lines = append(lines, string(trimmed))
	}

	if err := t.captureAnchors(f, newOffset); err != nil {
		return SwarmJSONLDelta{}, err
	}
	t.Offset = newOffset
	t.lastInfo = info

	return SwarmJSONLDelta{
		Lines:      lines,
		Offset:     newOffset,
		DeltaBytes: int64(len(deltaBuf)),
		Reset:      reset,
		FileSize:   size,
	}, nil
}

func (t *SwarmJSONLTailer) verifyAnchor(f *os.File, info os.FileInfo) bool {
	if info.Size() < t.Offset {
		return false
	}
	if t.lastInfo != nil && !os.SameFile(t.lastInfo, info) {
		return false
	}
	if t.HeadLen > 0 {
		buf := make([]byte, t.HeadLen)
		if _, err := f.ReadAt(buf, 0); err != nil {
			return false
		}
		if sha256.Sum256(buf) != t.HeadHash {
			return false
		}
	}
	if t.TailLen > 0 {
		buf := make([]byte, t.TailLen)
		if _, err := f.ReadAt(buf, t.Offset-int64(t.TailLen)); err != nil {
			return false
		}
		if sha256.Sum256(buf) != t.TailHash {
			return false
		}
	}
	return true
}

func (t *SwarmJSONLTailer) captureAnchors(f *os.File, offset int64) error {
	if offset <= 0 {
		t.Reset()
		return nil
	}
	headLen := swarmTailAnchorBytes
	if offset < int64(headLen) {
		headLen = int(offset)
	}
	headBuf := make([]byte, headLen)
	if _, err := f.ReadAt(headBuf, 0); err != nil {
		return err
	}
	t.HeadLen = headLen
	t.HeadHash = sha256.Sum256(headBuf)

	tailLen := swarmTailAnchorBytes
	if offset < int64(tailLen) {
		tailLen = int(offset)
	}
	tailBuf := make([]byte, tailLen)
	if _, err := f.ReadAt(tailBuf, offset-int64(tailLen)); err != nil {
		return err
	}
	t.TailLen = tailLen
	t.TailHash = sha256.Sum256(tailBuf)
	return nil
}

type SwarmTranscriptTailer struct {
	tailer           *SwarmJSONLTailer
	totalLines       int
	nonEmptyLines    int
	lastStep         *transcriptStep
	lastStepLineIdx  int
	activity         string
	activityKind     string
	turnBroken       bool
	turnPlanner      *transcriptStep
	turnGenericCount int
	turnWaitIdx      int
	turnWaitDone     bool
	summary          SwarmTranscriptSummary
	hasSum           bool
}

func NewSwarmTranscriptTailer(path string) *SwarmTranscriptTailer {
	return &SwarmTranscriptTailer{
		tailer:      NewSwarmJSONLTailer(path),
		turnWaitIdx: -1,
	}
}

func (t *SwarmTranscriptTailer) resetSummary() {
	t.totalLines = 0
	t.nonEmptyLines = 0
	t.lastStep = nil
	t.lastStepLineIdx = 0
	t.activity = ""
	t.activityKind = ""
	t.turnBroken = false
	t.turnPlanner = nil
	t.turnGenericCount = 0
	t.turnWaitIdx = -1
	t.turnWaitDone = false
	t.summary = SwarmTranscriptSummary{}
	t.hasSum = false
}

func (t *SwarmTranscriptTailer) breakTurn() {
	t.turnBroken = true
	t.turnPlanner = nil
	t.turnGenericCount = 0
	t.turnWaitIdx = -1
	t.turnWaitDone = false
}

func (t *SwarmTranscriptTailer) foldLines(lines []string) {
	for _, raw := range lines {
		idx := t.totalLines
		t.totalLines++
		if strings.TrimSpace(raw) == "" {
			t.breakTurn()
			continue
		}
		t.nonEmptyLines++
		var st transcriptStep
		if err := json.Unmarshal([]byte(raw), &st); err != nil || st.Type == "" {
			t.breakTurn()
			continue
		}
		stepCopy := st
		t.lastStep = &stepCopy
		t.lastStepLineIdx = idx
		switch st.Type {
		case "USER_INPUT":
			t.activity = ""
			t.activityKind = ""
			t.breakTurn()
		case "PLANNER_RESPONSE":
			hasWait := false
			var lastLabel string
			waitIdx := -1
			for tcIdx, tc := range st.ToolCalls {
				if tc.Name == "swarm_wait" {
					hasWait = true
					if waitIdx < 0 {
						waitIdx = tcIdx
					}
				}
				if lbl := describeTranscriptToolCall(tc); lbl != "" {
					lastLabel = lbl
				}
			}
			if hasWait {
				t.activity = ""
				t.activityKind = ""
			} else if lastLabel != "" {
				t.activity = lastLabel
				t.activityKind = "tool"
			} else if heading := thinkingHeading(st.Thinking); heading != "" {
				t.activity = heading
				t.activityKind = "thinking"
			}
			t.turnBroken = false
			t.turnPlanner = &stepCopy
			t.turnGenericCount = 0
			t.turnWaitIdx = waitIdx
			t.turnWaitDone = false
		case "GENERIC":
			if t.turnPlanner != nil && !t.turnBroken {
				if t.turnWaitIdx >= 0 && t.turnGenericCount == t.turnWaitIdx {
					t.turnWaitDone = st.Status == "DONE"
				}
				t.turnGenericCount++
			}
		default:
			t.breakTurn()
		}
	}
}

func (t *SwarmTranscriptTailer) buildSummary(mtime time.Time) SwarmTranscriptSummary {
	out := SwarmTranscriptSummary{
		Steps:        t.nonEmptyLines,
		Activity:     t.activity,
		ActivityKind: t.activityKind,
		ModTime:      mtime.UTC(),
	}
	if t.lastStep != nil {
		out.LastType = t.lastStep.Type
		out.LastStatus = t.lastStep.Status
		out.LastError = oneLine(t.lastStep.Error, 240)
		if t.lastStep.StepIndex != nil && *t.lastStep.StepIndex >= 0 {
			inferred := *t.lastStep.StepIndex + 1 + (t.totalLines - 1 - t.lastStepLineIdx)
			if inferred > out.Steps {
				out.Steps = inferred
			}
		}
		if t.lastStep.Type == "PLANNER_RESPONSE" && len(t.lastStep.ToolCalls) == 0 {
			out.Replied = true
			out.ReplyAsk = extractReplyQuestion(t.lastStep.Content)
		}
	}
	if !t.turnBroken && t.turnPlanner != nil {
		if len(t.turnPlanner.ToolCalls) == 0 {
			out.Idle = t.turnGenericCount == 0
		} else {
			out.Idle = t.turnWaitIdx >= 0 && t.turnGenericCount >= len(t.turnPlanner.ToolCalls) && t.turnWaitDone
		}
	}
	return out
}

func (t *SwarmTranscriptTailer) Refresh() (SwarmTranscriptSummary, SwarmJSONLDelta, error) {
	if t == nil || t.tailer == nil {
		return SwarmTranscriptSummary{}, SwarmJSONLDelta{}, fmt.Errorf("%w: nil transcript tailer", ErrSwarmInvalidRequest)
	}
	delta, err := t.tailer.ReadDelta()
	if err != nil {
		return SwarmTranscriptSummary{}, delta, err
	}
	if delta.Reset {
		t.resetSummary()
	}
	if len(delta.Lines) == 0 && t.hasSum && !delta.Reset {
		return t.summary, delta, nil
	}
	if len(delta.Lines) > 0 {
		t.foldLines(delta.Lines)
	}
	var mtime time.Time
	if t.tailer.lastInfo != nil {
		mtime = t.tailer.lastInfo.ModTime().UTC()
	}
	t.summary = t.buildSummary(mtime)
	t.hasSum = true
	return t.summary, delta, nil
}

type SwarmBoardLine struct {
	Seq     uint64 `json:"seq"`
	Agent   string `json:"agent"`
	Text    string `json:"text"`
	Time    string `json:"time"`
	Channel string `json:"channel,omitempty"`
}

func (l SwarmBoardLine) ToPost() SwarmPost {
	ts, _ := time.Parse(time.RFC3339Nano, l.Time)
	return SwarmPost{
		Seq:       l.Seq,
		Author:    l.Agent,
		Kind:      SwarmPostMessage,
		Channel:   l.Channel,
		Mentions:  ParseSwarmMentions(l.Text),
		Body:      l.Text,
		CreatedAt: ts.UTC(),
	}
}

type SwarmBoardTailer struct {
	tailer *SwarmJSONLTailer
	posts  []SwarmPost
}

func NewSwarmBoardTailer(path string) *SwarmBoardTailer {
	return &SwarmBoardTailer{tailer: NewSwarmJSONLTailer(path)}
}

func (t *SwarmBoardTailer) Poll() ([]SwarmPost, bool, SwarmJSONLDelta, error) {
	if t == nil || t.tailer == nil {
		return nil, false, SwarmJSONLDelta{}, fmt.Errorf("%w: nil board tailer", ErrSwarmInvalidRequest)
	}
	delta, err := t.tailer.ReadDelta()
	if err != nil {
		return nil, false, delta, err
	}
	if delta.Reset {
		t.posts = nil
	}
	if len(delta.Lines) == 0 {
		return nil, delta.Reset, delta, nil
	}
	added := make([]SwarmPost, 0, len(delta.Lines))
	for _, raw := range delta.Lines {
		if strings.TrimSpace(raw) == "" {
			continue
		}
		var line SwarmBoardLine
		if err := json.Unmarshal([]byte(raw), &line); err != nil {
			var post SwarmPost
			if err2 := json.Unmarshal([]byte(raw), &post); err2 == nil && post.Seq > 0 {
				t.posts = append(t.posts, post)
				added = append(added, post)
			}
			continue
		}
		if line.Seq == 0 {
			continue
		}
		post := line.ToPost()
		t.posts = append(t.posts, post)
		added = append(added, post)
	}
	return added, delta.Reset, delta, nil
}
