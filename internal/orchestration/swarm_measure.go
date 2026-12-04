package orchestration

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strings"
	"time"
)

const (
	DefaultSwarmErrorSettleWindow = 60 * time.Second
	DefaultSwarmStuckThreshold    = 10 * time.Minute
	SwarmAnalyticsSchema          = "fak.ultracode.swarm.analytics.v1"
)

type SwarmStepFailure struct {
	Kind string `json:"kind"`
	Text string `json:"text"`
}

type SwarmTranscriptSummary struct {
	Steps        int       `json:"steps"`
	Activity     string    `json:"activity,omitempty"`
	ActivityKind string    `json:"activity_kind,omitempty"`
	Idle         bool      `json:"idle"`
	Replied      bool      `json:"replied"`
	ReplyAsk     string    `json:"reply_ask,omitempty"`
	LastType     string    `json:"last_type,omitempty"`
	LastStatus   string    `json:"last_status,omitempty"`
	LastError    string    `json:"last_error,omitempty"`
	ModTime      time.Time `json:"mod_time,omitempty"`
}

type SwarmAttentionItem struct {
	ID     string     `json:"id"`
	Kind   string     `json:"kind"`
	Member string     `json:"member"`
	Text   string     `json:"text"`
	Detail string     `json:"detail,omitempty"`
	Since  *time.Time `json:"since,omitempty"`
}

type SwarmStallCause string

const (
	SwarmStallNone              SwarmStallCause = "none"
	SwarmStallResultUnaddressed SwarmStallCause = "result_unaddressed"
	SwarmStallCoordinatorUnread SwarmStallCause = "coordinator_unread"
	SwarmStallUnansweredMention SwarmStallCause = "unanswered_mention"
	SwarmStallChannelDeadlock   SwarmStallCause = "channel_deadlock"
	SwarmStallIdleStalled       SwarmStallCause = "idle_stalled"
)

type SwarmMonitorState struct {
	LastSignature   string `json:"last_signature,omitempty"`
	AlertCount      int    `json:"alert_count,omitempty"`
	TicksSinceAlert int    `json:"ticks_since_alert,omitempty"`
	IdleTicks       int    `json:"idle_ticks,omitempty"`
	LastHead        uint64 `json:"last_head,omitempty"`
	Dormant         bool   `json:"dormant,omitempty"`
}

type SwarmStallVerdict struct {
	Stalled               bool            `json:"stalled"`
	Cause                 SwarmStallCause `json:"cause"`
	Target                string          `json:"target,omitempty"`
	CitedSeqs             []uint64        `json:"cited_seqs,omitempty"`
	Message               string          `json:"message,omitempty"`
	ShouldPost            bool            `json:"should_post"`
	Dormant               bool            `json:"dormant"`
	Reason                string          `json:"reason,omitempty"`
	EscalateToCoordinator bool            `json:"escalate_to_coordinator,omitempty"`
}

type SwarmMemberMetrics struct {
	Name         string            `json:"name"`
	Role         SwarmRole         `json:"role"`
	State        SwarmMemberState  `json:"state"`
	WakeMode     SwarmWakeMode     `json:"wake_mode,omitempty"`
	Posts        int               `json:"posts"`
	LastPostSeq  uint64            `json:"last_post_seq,omitempty"`
	LastPostAt   *time.Time        `json:"last_post_at,omitempty"`
	Unread       int               `json:"unread"`
	Steps        int               `json:"steps,omitempty"`
	Activity     string            `json:"activity,omitempty"`
	ActivityKind string            `json:"activity_kind,omitempty"`
	Failure      *SwarmStepFailure `json:"failure,omitempty"`
	StuckSince   *time.Time        `json:"stuck_since,omitempty"`
	Channels     []string          `json:"channels,omitempty"`
}

type SwarmEdge struct {
	From   string `json:"from"`
	To     string `json:"to"`
	Count  int    `json:"count"`
	Direct int    `json:"direct"`
	ViaAll int    `json:"via_all"`
}

type SwarmAnalytics struct {
	Schema          string               `json:"schema"`
	ID              string               `json:"id"`
	Head            uint64               `json:"head"`
	RosterKey       string               `json:"roster_key"`
	TaskWorkerCount int                  `json:"task_worker_count"`
	WorkingCount    int                  `json:"working_count"`
	WaitingCount    int                  `json:"waiting_count"`
	StoppedCount    int                  `json:"stopped_count"`
	KilledCount     int                  `json:"killed_count"`
	Members         []SwarmMemberMetrics `json:"members"`
	Edges           []SwarmEdge          `json:"edges,omitempty"`
	SystemAttention []SwarmAttentionItem `json:"system_attention,omitempty"`
	ChannelCounts   map[string]int       `json:"channel_counts,omitempty"`
}

type SwarmTailProjection struct {
	Messages       []SwarmPost `json:"messages"`
	MessagesOffset int         `json:"messages_offset"`
	TotalMessages  int         `json:"total_messages"`
	PinnedMessages []SwarmPost `json:"pinned_messages,omitempty"`
	FirstUnreadSeq uint64      `json:"first_unread_seq,omitempty"`
	RosterKey      string      `json:"roster_key"`
}

type transcriptToolCall struct {
	Name        string `json:"name"`
	ToolSummary string `json:"toolSummary"`
}

type transcriptStep struct {
	StepIndex *int                 `json:"step_index"`
	Type      string               `json:"type"`
	Status    string               `json:"status"`
	Error     string               `json:"error"`
	Content   string               `json:"content"`
	Thinking  string               `json:"thinking"`
	ToolCalls []transcriptToolCall `json:"tool_calls"`
}

var (
	quotaErrorPattern    = regexp.MustCompile(`(?i)(RESOURCE_EXHAUSTED|\b429\b|quota)`)
	fencedCodePattern    = regexp.MustCompile("(?s)```.*?```")
	detailsBlockPattern  = regexp.MustCompile(`(?is)^[ \t]*<details\b.*?</details>`)
	blockquotePattern    = regexp.MustCompile(`(?m)^[ \t]*>.*$`)
	markdownTablePattern = regexp.MustCompile(`(?m)^[ \t]*\|.*\|[ \t]*$`)
	markdownHeadPattern  = regexp.MustCompile(`(?m)^[ \t]*#{1,6}\s+.*$`)
	inlineCodePattern    = regexp.MustCompile("`([^`\\n]*)`")
	markdownLinkPattern  = regexp.MustCompile(`!?\[([^\]]*)\]\([^)]*\)`)
	urlPattern           = regexp.MustCompile(`https?://\S+`)
	quotedDoublePattern  = regexp.MustCompile(`"[^"\n]*"|“[^”\n]*”`)
	quotedSinglePattern  = regexp.MustCompile(`(^|[\s(])'([^'\n]*)'`)
	stallMarkerPattern   = regexp.MustCompile(`(?i)\[stall\]`)
	doneMarkerPattern    = regexp.MustCompile(`(?i)\[done\]`)
)

func oneLine(s string, maxLen int) string {
	collapsed := strings.Join(strings.Fields(s), " ")
	if maxLen > 0 && len(collapsed) > maxLen {
		return collapsed[:maxLen]
	}
	return collapsed
}

func describeTranscriptToolCall(tc transcriptToolCall) string {
	if s := oneLine(tc.ToolSummary, 96); s != "" {
		return s
	}
	return oneLine(tc.Name, 96)
}

func thinkingHeading(thinking string) string {
	for _, line := range strings.Split(thinking, "\n") {
		trimmed := strings.TrimSpace(strings.TrimLeft(line, "#* \t"))
		if trimmed != "" {
			return oneLine(trimmed, 96)
		}
	}
	return ""
}

func extractReplyQuestion(text string) string {
	plain := fencedCodePattern.ReplaceAllString(text, " ")
	plain = detailsBlockPattern.ReplaceAllString(plain, " ")
	plain = blockquotePattern.ReplaceAllString(plain, " ")
	plain = markdownTablePattern.ReplaceAllString(plain, " ")
	plain = markdownHeadPattern.ReplaceAllString(plain, " ")
	plain = inlineCodePattern.ReplaceAllStringFunc(plain, func(m string) string {
		return strings.ReplaceAll(m[1:len(m)-1], "?", "")
	})
	plain = markdownLinkPattern.ReplaceAllString(plain, "$1")
	plain = urlPattern.ReplaceAllString(plain, " ")
	plain = quotedDoublePattern.ReplaceAllString(plain, " ")
	plain = quotedSinglePattern.ReplaceAllStringFunc(plain, func(m string) string {
		return strings.ReplaceAll(m, "?", "")
	})
	plain = strings.ReplaceAll(plain, "**", "")
	plain = strings.ReplaceAll(plain, "__", "")

	var lastQ string
	for _, chunk := range strings.FieldsFunc(plain, func(r rune) bool { return r == '\n' }) {
		trimmed := strings.TrimSpace(strings.TrimLeft(chunk, " \t*-"))
		if strings.HasSuffix(trimmed, "?") && len(trimmed) > 3 {
			lastQ = oneLine(trimmed, 200)
		}
	}
	return lastQ
}

func isTranscriptTurnEnded(steps []*transcriptStep) bool {
	var results []*transcriptStep
	for i := len(steps) - 1; i >= 0; i-- {
		st := steps[i]
		if st == nil {
			return false
		}
		if st.Type == "GENERIC" {
			results = append([]*transcriptStep{st}, results...)
			continue
		}
		if st.Type != "PLANNER_RESPONSE" {
			return false
		}
		if len(st.ToolCalls) == 0 {
			return len(results) == 0
		}
		waitIdx := -1
		for idx, tc := range st.ToolCalls {
			if tc.Name == "swarm_wait" {
				waitIdx = idx
				break
			}
		}
		return waitIdx >= 0 && len(results) >= len(st.ToolCalls) && results[waitIdx].Status == "DONE"
	}
	return false
}

func SummarizeTranscriptLines(lines []string, mtime time.Time) SwarmTranscriptSummary {
	parsed := make([]*transcriptStep, len(lines))
	nonEmpty := 0
	for i, raw := range lines {
		if strings.TrimSpace(raw) == "" {
			continue
		}
		nonEmpty++
		var st transcriptStep
		if err := json.Unmarshal([]byte(raw), &st); err == nil && st.Type != "" {
			parsed[i] = &st
		}
	}

	out := SwarmTranscriptSummary{
		Steps:   nonEmpty,
		ModTime: mtime.UTC(),
	}

	hasLast := false
	for i := len(parsed) - 1; i >= 0; i-- {
		st := parsed[i]
		if st == nil {
			continue
		}
		if !hasLast {
			hasLast = true
			out.LastType = st.Type
			out.LastStatus = st.Status
			out.LastError = oneLine(st.Error, 240)
			if st.StepIndex != nil && *st.StepIndex >= 0 {
				inferred := *st.StepIndex + 1 + (len(parsed) - 1 - i)
				if inferred > out.Steps {
					out.Steps = inferred
				}
			}
			if st.Type == "PLANNER_RESPONSE" && len(st.ToolCalls) == 0 {
				out.Replied = true
				out.ReplyAsk = extractReplyQuestion(st.Content)
			}
		}
		if st.Type == "USER_INPUT" {
			break
		}
		if st.Type != "PLANNER_RESPONSE" {
			continue
		}
		hasWait := false
		var lastLabel string
		for _, tc := range st.ToolCalls {
			if tc.Name == "swarm_wait" {
				hasWait = true
			}
			if lbl := describeTranscriptToolCall(tc); lbl != "" {
				lastLabel = lbl
			}
		}
		if hasWait {
			break
		}
		if lastLabel != "" {
			out.Activity = lastLabel
			out.ActivityKind = "tool"
			break
		}
		if heading := thinkingHeading(st.Thinking); heading != "" {
			out.Activity = heading
			out.ActivityKind = "thinking"
			break
		}
	}

	out.Idle = isTranscriptTurnEnded(parsed)
	return out
}

func SummarizeTranscriptFile(path string) (SwarmTranscriptSummary, error) {
	info, err := os.Stat(path)
	if err != nil {
		return SwarmTranscriptSummary{}, err
	}
	f, err := os.Open(path)
	if err != nil {
		return SwarmTranscriptSummary{}, err
	}
	defer f.Close()

	var lines []string
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		lines = append(lines, scanner.Text())
	}
	if err := scanner.Err(); err != nil {
		return SwarmTranscriptSummary{}, err
	}
	return SummarizeTranscriptLines(lines, info.ModTime()), nil
}

func ClassifyStepFailure(tr *SwarmTranscriptSummary, now time.Time, settleWindow time.Duration) *SwarmStepFailure {
	if tr == nil || tr.LastType == "" {
		return nil
	}
	if settleWindow <= 0 {
		settleWindow = DefaultSwarmErrorSettleWindow
	}
	modelErr := tr.LastType == "ERROR_MESSAGE"
	settledToolErr := tr.LastStatus == "ERROR" && !tr.ModTime.IsZero() && now.Sub(tr.ModTime) >= settleWindow
	if !modelErr && !settledToolErr {
		return nil
	}
	text := tr.LastError
	if text == "" {
		if modelErr {
			text = "model error"
		} else {
			text = "step failed"
		}
	}
	kind := "error"
	if quotaErrorPattern.MatchString(text) {
		kind = "quota"
	}
	return &SwarmStepFailure{Kind: kind, Text: text}
}

func DeriveMemberState(m SwarmMember, tr *SwarmTranscriptSummary) SwarmMemberState {
	if m.State == SwarmStateKilled {
		return SwarmStateKilled
	}
	if tr != nil {
		if tr.Idle {
			return SwarmStateWaiting
		}
		return SwarmStateWorking
	}
	if m.WakeMode == SwarmWakeMentions || m.WakeMode == SwarmWakeAnything {
		return SwarmStateWaiting
	}
	if m.State == "" {
		return SwarmStateWaiting
	}
	return m.State
}

func ComputeSystemAttention(s *SwarmState, transcripts map[string]*SwarmTranscriptSummary, now time.Time, stuckThreshold, errorSettle time.Duration) []SwarmAttentionItem {
	if s == nil {
		return nil
	}
	if stuckThreshold <= 0 {
		stuckThreshold = DefaultSwarmStuckThreshold
	}
	if errorSettle <= 0 {
		errorSettle = DefaultSwarmErrorSettleWindow
	}
	var out []SwarmAttentionItem
	for _, m := range s.Members {
		if m.State == SwarmStateKilled || IsRoleWorker(m.Name, m.Role) {
			continue
		}
		var tr *SwarmTranscriptSummary
		if transcripts != nil {
			tr = transcripts[m.Name]
		}
		if f := ClassifyStepFailure(tr, now, errorSettle); f != nil {
			out = append(out, SwarmAttentionItem{
				ID:     fmt.Sprintf("sys-%s-%s", m.Name, f.Kind),
				Kind:   f.Kind,
				Member: m.Name,
				Text:   fmt.Sprintf("%s: last step failed (%s)", m.Name, f.Kind),
				Detail: f.Text,
			})
			continue
		}
		state := DeriveMemberState(m, tr)
		if state == SwarmStateWorking && tr != nil && !tr.ModTime.IsZero() && now.Sub(tr.ModTime) > stuckThreshold {
			since := tr.ModTime.UTC()
			out = append(out, SwarmAttentionItem{
				ID:     fmt.Sprintf("sys-%s-stuck", m.Name),
				Kind:   "stuck",
				Member: m.Name,
				Text:   fmt.Sprintf("%s: no progress, and not waiting on the board", m.Name),
				Since:  &since,
			})
		}
	}
	return out
}

func EvaluateSwarmStall(s *SwarmState, transcripts map[string]*SwarmTranscriptSummary, now time.Time) SwarmStallVerdict {
	if s == nil {
		return SwarmStallVerdict{Cause: SwarmStallNone, Reason: "nil swarm"}
	}
	if s.Monitor == nil {
		s.Monitor = &SwarmMonitorState{}
	}
	mon := s.Monitor

	for i := len(s.Board) - 1; i >= 0; i-- {
		p := s.Board[i]
		if p.Author == SwarmCoordinatorName && doneMarkerPattern.MatchString(p.Body) {
			mon.Dormant = true
			mon.LastHead = s.NextSeq
			return SwarmStallVerdict{Cause: SwarmStallNone, Dormant: true, Reason: "coordinator posted [done]"}
		}
	}

	taskLive := 0
	for _, m := range s.Members {
		if m.State == SwarmStateKilled || IsRoleWorker(m.Name, m.Role) {
			continue
		}
		if EffectiveRole(m.Name, m.Role) != SwarmRoleCoordinator {
			taskLive++
		}
		var tr *SwarmTranscriptSummary
		if transcripts != nil {
			tr = transcripts[m.Name]
		}
		if DeriveMemberState(m, tr) == SwarmStateWorking {
			mon.IdleTicks = 0
			mon.LastHead = s.NextSeq
			mon.Dormant = false
			return SwarmStallVerdict{Cause: SwarmStallNone, Reason: fmt.Sprintf("%s is working", m.Name)}
		}
	}
	if taskLive == 0 {
		mon.Dormant = true
		mon.LastHead = s.NextSeq
		return SwarmStallVerdict{Cause: SwarmStallNone, Dormant: true, Reason: "no live task workers"}
	}

	if s.NextSeq == mon.LastHead {
		mon.IdleTicks++
	} else {
		mon.IdleTicks = 0
	}

	var cause SwarmStallCause
	var target string
	var cited []uint64
	var msg string
	var escalate bool

	for _, m := range s.Members {
		if m.State == SwarmStateKilled || IsRoleWorker(m.Name, m.Role) || EffectiveRole(m.Name, m.Role) == SwarmRoleCoordinator {
			continue
		}
		var lastPostSeq uint64
		for _, p := range s.Board {
			if p.Author == m.Name && p.Control == nil {
				lastPostSeq = p.Seq
			}
		}
		activeAt := ActiveChannelsAt(s.Channels, s.Board)
		sets := ChannelsAt(m.Name, m.Channels, s.Board)
		var latestMentionSeq uint64
		for i, p := range s.Board {
			if p.Seq <= lastPostSeq || p.Author == m.Name || p.Control != nil || stallMarkerPattern.MatchString(p.Body) {
				continue
			}
			eff := EffectiveChannels(m.Role, sets[i], m.Name)
			if MentionsIn(p.Body, m.Name, eff, activeAt[i]) {
				latestMentionSeq = p.Seq
			}
		}
		if latestMentionSeq > 0 {
			cause = SwarmStallUnansweredMention
			cited = []uint64{latestMentionSeq}
			if m.LastNudgedSeq >= latestMentionSeq {
				target = SwarmCoordinatorName
				escalate = true
				msg = fmt.Sprintf("@%s [stall] #%d for @%s went unanswered after re-ping; consider model switch", SwarmCoordinatorName, latestMentionSeq, m.Name)
			} else {
				target = m.Name
				msg = fmt.Sprintf("@%s [stall] #%d is for you", m.Name, latestMentionSeq)
			}
			break
		}
	}

	if cause == "" {
		coordIdx := s.memberIndex(SwarmCoordinatorName)
		var coordRead uint64
		if coordIdx >= 0 {
			coordRead = s.Members[coordIdx].LastReadSeq
		}
		var unaddressed []uint64
		var coordUnread []uint64
		for _, p := range s.Board {
			if p.Seq <= coordRead || p.Control != nil || p.Author == SwarmCoordinatorName || IsRoleWorker(p.Author, "") {
				continue
			}
			coordUnread = append(coordUnread, p.Seq)
			if !MatchesSwarmMention(p.Body, SwarmCoordinatorName) {
				unaddressed = append(unaddressed, p.Seq)
			}
		}
		if len(unaddressed) > 0 {
			cause = SwarmStallResultUnaddressed
			target = SwarmCoordinatorName
			cited = unaddressed
			msg = fmt.Sprintf("@%s [stall] #%d was addressed to nobody; everyone is waiting", SwarmCoordinatorName, unaddressed[len(unaddressed)-1])
		} else if len(coordUnread) > 0 {
			cause = SwarmStallCoordinatorUnread
			target = SwarmCoordinatorName
			cited = coordUnread
			msg = fmt.Sprintf("@%s [stall] unread posts starting at #%d while everyone is waiting", SwarmCoordinatorName, coordUnread[0])
		}
	}

	if cause == "" {
		cause = SwarmStallIdleStalled
		target = SwarmCoordinatorName
		if s.NextSeq > 0 {
			cited = []uint64{s.NextSeq}
		}
		msg = fmt.Sprintf("@%s [stall] all %d workers are waiting with head #%d", SwarmCoordinatorName, taskLive, s.NextSeq)
	}

	sig := fmt.Sprintf("%s:%s:%d:%v", cause, target, s.NextSeq, cited)
	shouldPost := false
	if sig != mon.LastSignature {
		mon.LastSignature = sig
		mon.AlertCount = 1
		mon.TicksSinceAlert = 0
		shouldPost = true
	} else {
		mon.TicksSinceAlert++
		if mon.AlertCount < 3 && mon.TicksSinceAlert >= 3 {
			mon.AlertCount++
			mon.TicksSinceAlert = 0
			shouldPost = true
		}
	}
	mon.LastHead = s.NextSeq
	if !shouldPost && mon.IdleTicks >= 5 {
		mon.Dormant = true
	}

	return SwarmStallVerdict{
		Stalled:               true,
		Cause:                 cause,
		Target:                target,
		CitedSeqs:             cited,
		Message:               msg,
		ShouldPost:            shouldPost,
		Dormant:               mon.Dormant,
		EscalateToCoordinator: escalate,
	}
}

func computeRosterKey(s *SwarmState) string {
	parts := make([]string, 0, len(s.Members))
	for _, m := range s.Members {
		parts = append(parts, fmt.Sprintf("%s|%s|%v|%s", m.Name, EffectiveRole(m.Name, m.Role), IsRoleWorker(m.Name, m.Role), strings.Join(m.Channels, ",")))
	}
	sort.Strings(parts)
	sum := sha256.Sum256([]byte(strings.Join(parts, "\n")))
	return hex.EncodeToString(sum[:16])
}

func ComputeSwarmAnalytics(s *SwarmState, transcripts map[string]*SwarmTranscriptSummary, now time.Time) SwarmAnalytics {
	if s == nil {
		return SwarmAnalytics{Schema: SwarmAnalyticsSchema}
	}
	roleMap := make(map[string]SwarmRole, len(s.Members))
	names := make([]string, 0, len(s.Members))
	for _, m := range s.Members {
		roleMap[m.Name] = EffectiveRole(m.Name, m.Role)
		names = append(names, m.Name)
	}

	type postStat struct {
		count   int
		lastSeq uint64
		lastAt  *time.Time
	}
	stats := make(map[string]*postStat, len(s.Members))
	edges := make(map[string]*SwarmEdge)
	chanCounts := make(map[string]int)
	activeAt := ActiveChannelsAt(s.Channels, s.Board)

	for i, p := range s.Board {
		ch := ChannelOf(p)
		chanCounts[ch]++
		if p.Control != nil || p.Kind == SwarmPostControl {
			continue
		}
		st := stats[p.Author]
		if st == nil {
			st = &postStat{}
			stats[p.Author] = st
		}
		st.count++
		st.lastSeq = p.Seq
		ts := p.CreatedAt
		st.lastAt = &ts

		if IsRoleWorker(p.Author, roleMap[p.Author]) {
			continue
		}
		mentionAll := hasSwarmNamedToken(strings.ToLower(p.Body), "all")
		for _, m := range s.Members {
			if m.Name == p.Author || IsRoleWorker(m.Name, m.Role) {
				continue
			}
			sets := ChannelsAt(m.Name, m.Channels, s.Board[:i+1])
			eff := EffectiveChannels(m.Role, sets[len(sets)-1], m.Name)
			direct := hasSwarmNamedToken(strings.ToLower(p.Body), strings.ToLower(m.Name))
			if !direct {
				if cm := swarmCopyPrefixPattern.FindStringSubmatch(strings.ToLower(m.Name)); len(cm) == 2 {
					direct = hasSwarmNamedToken(strings.ToLower(p.Body), cm[1])
				}
			}
			if !direct && activeAt[i] != nil {
				hasAll := containsString(eff, SwarmChannelAll)
				for _, c := range ParseChannelMentions(p.Body) {
					if c != SwarmChannelMain && (hasAll || containsString(eff, c)) && activeAt[i](c) {
						direct = true
						break
					}
				}
			}
			if !direct && !mentionAll {
				continue
			}
			key := p.Author + "\x00" + m.Name
			e := edges[key]
			if e == nil {
				e = &SwarmEdge{From: p.Author, To: m.Name}
				edges[key] = e
			}
			e.Count++
			if direct {
				e.Direct++
			} else {
				e.ViaAll++
			}
		}
	}

	attention := ComputeSystemAttention(s, transcripts, now, DefaultSwarmStuckThreshold, DefaultSwarmErrorSettleWindow)
	stuckByMember := make(map[string]*time.Time)
	for _, item := range attention {
		if item.Kind == "stuck" && item.Since != nil {
			stuckByMember[item.Member] = item.Since
		}
	}

	out := SwarmAnalytics{
		Schema:          SwarmAnalyticsSchema,
		ID:              s.ID,
		Head:            s.NextSeq,
		RosterKey:       computeRosterKey(s),
		SystemAttention: attention,
		ChannelCounts:   chanCounts,
	}

	for _, m := range s.Members {
		role := EffectiveRole(m.Name, m.Role)
		var tr *SwarmTranscriptSummary
		if transcripts != nil {
			tr = transcripts[m.Name]
		}
		state := DeriveMemberState(m, tr)
		if !IsRoleWorker(m.Name, role) && role != SwarmRoleCoordinator {
			out.TaskWorkerCount++
			switch state {
			case SwarmStateWorking:
				out.WorkingCount++
			case SwarmStateWaiting:
				out.WaitingCount++
			case SwarmStateStopped:
				out.StoppedCount++
			case SwarmStateKilled:
				out.KilledCount++
			}
		}
		st := stats[m.Name]
		mm := SwarmMemberMetrics{
			Name:       m.Name,
			Role:       role,
			State:      state,
			WakeMode:   m.WakeMode,
			Unread:     VisibleUnreadCount(s, m.Name),
			Channels:   EffectiveChannels(role, m.Channels, m.Name),
			StuckSince: stuckByMember[m.Name],
		}
		if st != nil {
			mm.Posts = st.count
			mm.LastPostSeq = st.lastSeq
			mm.LastPostAt = st.lastAt
		}
		if tr != nil {
			mm.Steps = tr.Steps
			mm.Activity = tr.Activity
			mm.ActivityKind = tr.ActivityKind
			mm.Failure = ClassifyStepFailure(tr, now, DefaultSwarmErrorSettleWindow)
		}
		out.Members = append(out.Members, mm)
	}

	edgeList := make([]SwarmEdge, 0, len(edges))
	for _, e := range edges {
		edgeList = append(edgeList, *e)
	}
	sort.Slice(edgeList, func(i, j int) bool {
		if edgeList[i].From != edgeList[j].From {
			return edgeList[i].From < edgeList[j].From
		}
		return edgeList[i].To < edgeList[j].To
	})
	out.Edges = edgeList
	return out
}

func BuildTailProjection(s *SwarmState, memberName string, tailCount int) SwarmTailProjection {
	if s == nil {
		return SwarmTailProjection{}
	}
	total := len(s.Board)
	proj := SwarmTailProjection{
		TotalMessages: total,
		RosterKey:     computeRosterKey(s),
	}
	if memberName != "" {
		if idx := s.memberIndex(memberName); idx >= 0 {
			m := s.Members[idx]
			view := ComputeMemberView(m.Name, m.Role, m.Channels, s.Board, s.Channels)
			for i, p := range s.Board {
				if p.Seq > m.LastReadSeq && p.Author != m.Name && view.Unread[i] {
					proj.FirstUnreadSeq = p.Seq
					break
				}
			}
		}
	}
	if tailCount <= 0 || tailCount >= total {
		proj.Messages = append([]SwarmPost(nil), s.Board...)
		return proj
	}

	offset := total - tailCount
	proj.MessagesOffset = offset
	proj.Messages = append([]SwarmPost(nil), s.Board[offset:]...)

	pinnedIdx := make(map[int]struct{})
	addIdx := func(i int) {
		if i >= 0 && i < offset {
			pinnedIdx[i] = struct{}{}
		}
	}
	firstTeam := -1
	lastStall := -1
	firstBrief := make(map[string]int)
	lastMemberMsg := make(map[string]int)
	for i := 0; i < offset; i++ {
		p := s.Board[i]
		if p.Control != nil || p.Kind == SwarmPostControl {
			continue
		}
		if EffectiveRole(p.Author, "") == SwarmRoleMonitor && stallMarkerPattern.MatchString(p.Body) {
			lastStall = i
		}
		if IsRoleWorker(p.Author, "") {
			continue
		}
		if firstTeam < 0 {
			firstTeam = i
		}
		lastMemberMsg[p.Author] = i
		if p.Author == SwarmCoordinatorName && p.Kind == SwarmPostBrief && len(p.Mentions) > 0 {
			if _, ok := firstBrief[p.Mentions[0]]; !ok {
				firstBrief[p.Mentions[0]] = i
			}
		}
	}
	addIdx(firstTeam)
	addIdx(lastStall)
	for _, i := range firstBrief {
		addIdx(i)
	}
	for _, i := range lastMemberMsg {
		addIdx(i)
	}

	idxs := make([]int, 0, len(pinnedIdx))
	for i := range pinnedIdx {
		idxs = append(idxs, i)
	}
	sort.Ints(idxs)
	for _, i := range idxs {
		proj.PinnedMessages = append(proj.PinnedMessages, s.Board[i])
	}
	return proj
}
