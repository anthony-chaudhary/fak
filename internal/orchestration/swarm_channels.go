package orchestration

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	SwarmChannelMain = "main"
	SwarmChannelAll  = "*"
)

var swarmChannelNamePattern = regexp.MustCompile(`^[a-z][a-z0-9-]{0,23}$`)

type SwarmChannel struct {
	Name        string    `json:"name"`
	Topic       string    `json:"topic,omitempty"`
	CreatedSeq  uint64    `json:"created_seq"`
	Archived    bool      `json:"archived,omitempty"`
	ArchivedSeq uint64    `json:"archived_seq,omitempty"`
	CreatedBy   string    `json:"created_by"`
	CreatedAt   time.Time `json:"created_at"`
}

type SwarmChannelControl struct {
	Op      string              `json:"op"`
	Channel string              `json:"channel"`
	Topic   string              `json:"topic,omitempty"`
	Members []string            `json:"members,omitempty"`
	Prev    map[string][]string `json:"prev,omitempty"`
	Next    map[string][]string `json:"next,omitempty"`
}

type SwarmMemberView struct {
	Visible []bool `json:"visible"`
	Unread  []bool `json:"unread"`
}

func ValidateSwarmChannelName(name string) error {
	trimmed := strings.TrimSpace(name)
	if trimmed == SwarmChannelMain || trimmed == "all" || trimmed == "here" {
		return fmt.Errorf("%w: %q is reserved", ErrSwarmInvalidChannel, trimmed)
	}
	if !swarmChannelNamePattern.MatchString(trimmed) {
		return fmt.Errorf("%w: %q must match ^[a-z][a-z0-9-]{0,23}$", ErrSwarmInvalidChannel, trimmed)
	}
	return nil
}

func ChannelOf(post SwarmPost) string {
	if strings.TrimSpace(post.Channel) == "" {
		return SwarmChannelMain
	}
	return post.Channel
}

func EffectiveChannels(role SwarmRole, stored []string, name string) []string {
	if stored != nil {
		return stored
	}
	eff := EffectiveRole(name, role)
	if eff == SwarmRoleCoordinator || eff == SwarmRoleMonitor || eff == SwarmRoleNarrator {
		return []string{SwarmChannelAll}
	}
	return nil
}

func ParseChannelMentions(text string) []string {
	lower := strings.ToLower(text)
	var out []string
	seen := make(map[string]struct{})
	for offset := 0; offset < len(lower); {
		rel := strings.Index(lower[offset:], "@#")
		if rel < 0 {
			break
		}
		i := offset + rel
		offset = i + 2
		if i > 0 {
			prev, _ := utf8.DecodeLastRuneInString(lower[:i])
			if isSwarmNameRune(prev) {
				continue
			}
		}
		j := i + 2
		for j < len(lower) {
			r, size := utf8.DecodeRuneInString(lower[j:])
			if !isSwarmNameRune(r) {
				break
			}
			j += size
		}
		name := lower[i+2 : j]
		if name == "" {
			continue
		}
		if name != SwarmChannelMain && ValidateSwarmChannelName(name) != nil {
			continue
		}
		if _, ok := seen[name]; ok {
			continue
		}
		seen[name] = struct{}{}
		out = append(out, name)
	}
	return out
}

func controlTouchesMember(c *SwarmChannelControl, name string) bool {
	if c == nil || (c.Op != "subscribe" && c.Op != "unsubscribe") {
		return false
	}
	for _, m := range c.Members {
		if m == name {
			return true
		}
	}
	return false
}

func ChannelsAt(name string, current []string, posts []SwarmPost) [][]string {
	var set []string
	if current != nil {
		set = append([]string(nil), current...)
	}
	for _, p := range posts {
		if controlTouchesMember(p.Control, name) {
			if p.Control.Prev != nil {
				if prev, ok := p.Control.Prev[name]; ok && prev != nil {
					set = append([]string(nil), prev...)
				} else {
					set = nil
				}
			}
			break
		}
	}
	out := make([][]string, len(posts))
	for i, p := range posts {
		if controlTouchesMember(p.Control, name) {
			if p.Control.Next != nil {
				if next, ok := p.Control.Next[name]; ok && next != nil {
					set = append([]string(nil), next...)
				} else {
					set = nil
				}
			} else {
				set = nil
			}
		}
		if set != nil {
			out[i] = append([]string(nil), set...)
		}
	}
	return out
}

func ActiveChannelsAt(registry []SwarmChannel, posts []SwarmPost) []func(string) bool {
	if len(registry) == 0 {
		return make([]func(string) bool, len(posts))
	}
	regMap := make(map[string]SwarmChannel, len(registry))
	for _, ch := range registry {
		regMap[ch.Name] = ch
	}
	created := make(map[string]uint64)
	archived := make(map[string]uint64)
	for _, p := range posts {
		if p.Control == nil {
			continue
		}
		switch p.Control.Op {
		case "create":
			created[p.Control.Channel] = p.Seq
		case "archive":
			archived[p.Control.Channel] = p.Seq
		}
	}
	out := make([]func(string) bool, len(posts))
	for i, p := range posts {
		seq := p.Seq
		out[i] = func(chName string) bool {
			ch, ok := regMap[chName]
			if !ok {
				return false
			}
			if cSeq, hasC := created[chName]; hasC && seq < cSeq {
				return false
			}
			if ch.Archived {
				aSeq, hasA := archived[chName]
				if !hasA {
					aSeq = ch.ArchivedSeq
				}
				return aSeq > 0 && seq < aSeq
			}
			return true
		}
	}
	return out
}

func containsString(list []string, target string) bool {
	for _, s := range list {
		if s == target {
			return true
		}
	}
	return false
}

func MentionsIn(text, name string, effectiveSet []string, active func(string) bool) bool {
	if MatchesSwarmMention(text, name) {
		return true
	}
	if active == nil {
		return false
	}
	hasAll := containsString(effectiveSet, SwarmChannelAll)
	for _, ch := range ParseChannelMentions(text) {
		if ch != SwarmChannelMain && (hasAll || containsString(effectiveSet, ch)) && active(ch) {
			return true
		}
	}
	return false
}

func SeesIn(name string, effectiveSet []string, post SwarmPost, active func(string) bool) bool {
	ch := ChannelOf(post)
	if ch == SwarmChannelMain || post.Author == name {
		return true
	}
	if containsString(effectiveSet, SwarmChannelAll) || containsString(effectiveSet, ch) {
		return true
	}
	return MentionsIn(post.Body, name, effectiveSet, active)
}

func ComputeMemberView(name string, role SwarmRole, current []string, posts []SwarmPost, registry []SwarmChannel) SwarmMemberView {
	sets := ChannelsAt(name, current, posts)
	active := ActiveChannelsAt(registry, posts)
	visible := make([]bool, len(posts))
	unread := make([]bool, len(posts))
	for i, p := range posts {
		eff := EffectiveChannels(role, sets[i], name)
		v := SeesIn(name, eff, p, active[i])
		visible[i] = v
		unread[i] = v && p.Control == nil && p.Kind != SwarmPostControl
	}
	return SwarmMemberView{Visible: visible, Unread: unread}
}

func VisibleUnreadCount(s *SwarmState, memberName string) int {
	if s == nil {
		return 0
	}
	idx := s.memberIndex(memberName)
	if idx < 0 {
		return 0
	}
	m := s.Members[idx]
	view := ComputeMemberView(m.Name, m.Role, m.Channels, s.Board, s.Channels)
	count := 0
	for i, p := range s.Board {
		if p.Seq > m.LastReadSeq && p.Author != m.Name && view.Unread[i] {
			count++
		}
	}
	return count
}

func (s *SwarmState) channelIndex(name string) int {
	for i := range s.Channels {
		if s.Channels[i].Name == name {
			return i
		}
	}
	return -1
}

func (s *SwarmState) CreateChannel(actor, name, topic string, now time.Time) (SwarmChannel, SwarmPost, error) {
	if s == nil {
		return SwarmChannel{}, SwarmPost{}, fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	actorName := normalizeSwarmActor(actor)
	idx := s.memberIndex(actorName)
	if idx < 0 {
		return SwarmChannel{}, SwarmPost{}, fmt.Errorf("%w: actor %q", ErrSwarmUnknownMember, actorName)
	}
	if s.Members[idx].State == SwarmStateKilled {
		return SwarmChannel{}, SwarmPost{}, fmt.Errorf("%w: killed actor %q cannot create channel", ErrSwarmInvalidState, actorName)
	}
	chName := strings.TrimSpace(strings.ToLower(name))
	if err := ValidateSwarmChannelName(chName); err != nil {
		return SwarmChannel{}, SwarmPost{}, err
	}
	if s.channelIndex(chName) >= 0 {
		return SwarmChannel{}, SwarmPost{}, fmt.Errorf("%w: channel %q already exists", ErrSwarmInvalidChannel, chName)
	}

	ts := now.UTC()
	ctrl := &SwarmChannelControl{
		Op:      "create",
		Channel: chName,
		Topic:   strings.TrimSpace(topic),
	}
	body := fmt.Sprintf("created #%s", chName)
	if ctrl.Topic != "" {
		body = fmt.Sprintf("created #%s (%s)", chName, ctrl.Topic)
	}
	post := s.appendPost(actorName, SwarmPostControl, SwarmChannelMain, ctrl, nil, body, ts)
	ch := SwarmChannel{
		Name:       chName,
		Topic:      ctrl.Topic,
		CreatedSeq: post.Seq,
		CreatedBy:  actorName,
		CreatedAt:  ts,
	}
	s.Channels = append(s.Channels, ch)
	s.UpdatedAt = ts
	return ch, post, nil
}

func (s *SwarmState) ArchiveChannel(actor, name string, now time.Time) (SwarmChannel, SwarmPost, error) {
	if s == nil {
		return SwarmChannel{}, SwarmPost{}, fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	actorName := normalizeSwarmActor(actor)
	idx := s.memberIndex(actorName)
	if idx < 0 {
		return SwarmChannel{}, SwarmPost{}, fmt.Errorf("%w: actor %q", ErrSwarmUnknownMember, actorName)
	}
	if s.Members[idx].State == SwarmStateKilled {
		return SwarmChannel{}, SwarmPost{}, fmt.Errorf("%w: killed actor %q cannot archive channel", ErrSwarmInvalidState, actorName)
	}
	chName := strings.TrimSpace(strings.ToLower(name))
	chIdx := s.channelIndex(chName)
	if chIdx < 0 {
		return SwarmChannel{}, SwarmPost{}, fmt.Errorf("%w: unknown channel %q", ErrSwarmInvalidChannel, chName)
	}
	if s.Channels[chIdx].Archived {
		return SwarmChannel{}, SwarmPost{}, fmt.Errorf("%w: channel %q already archived", ErrSwarmInvalidChannel, chName)
	}

	ts := now.UTC()
	ctrl := &SwarmChannelControl{
		Op:      "archive",
		Channel: chName,
	}
	post := s.appendPost(actorName, SwarmPostControl, SwarmChannelMain, ctrl, nil, fmt.Sprintf("archived #%s", chName), ts)
	s.Channels[chIdx].Archived = true
	s.Channels[chIdx].ArchivedSeq = post.Seq
	s.UpdatedAt = ts
	return s.Channels[chIdx], post, nil
}

func (s *SwarmState) SubscribeChannel(actor, channel string, members []string, now time.Time) (SwarmPost, error) {
	return s.updateChannelSubscription(actor, channel, members, true, now)
}

func (s *SwarmState) UnsubscribeChannel(actor, channel string, members []string, now time.Time) (SwarmPost, error) {
	return s.updateChannelSubscription(actor, channel, members, false, now)
}

func (s *SwarmState) updateChannelSubscription(actor, channel string, members []string, subscribe bool, now time.Time) (SwarmPost, error) {
	if s == nil {
		return SwarmPost{}, fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	actorName := normalizeSwarmActor(actor)
	if s.memberIndex(actorName) < 0 {
		return SwarmPost{}, fmt.Errorf("%w: actor %q", ErrSwarmUnknownMember, actorName)
	}
	chName := strings.TrimSpace(strings.ToLower(channel))
	chIdx := s.channelIndex(chName)
	if chIdx < 0 {
		return SwarmPost{}, fmt.Errorf("%w: unknown channel %q", ErrSwarmInvalidChannel, chName)
	}
	if len(members) == 0 {
		return SwarmPost{}, fmt.Errorf("%w: members are required", ErrSwarmInvalidRequest)
	}

	prevMap := make(map[string][]string, len(members))
	nextMap := make(map[string][]string, len(members))
	cleanMembers := make([]string, 0, len(members))
	seen := make(map[string]struct{}, len(members))
	for _, raw := range members {
		mName := strings.TrimSpace(raw)
		if mName == "" {
			continue
		}
		if _, dup := seen[mName]; dup {
			continue
		}
		mIdx := s.memberIndex(mName)
		if mIdx < 0 {
			return SwarmPost{}, fmt.Errorf("%w: member %q", ErrSwarmUnknownMember, mName)
		}
		seen[mName] = struct{}{}
		cleanMembers = append(cleanMembers, mName)
		m := &s.Members[mIdx]
		if m.Channels != nil {
			prevMap[mName] = append([]string(nil), m.Channels...)
		} else {
			prevMap[mName] = nil
		}
		var next []string
		if subscribe {
			next = append([]string(nil), m.Channels...)
			if !containsString(next, chName) {
				next = append(next, chName)
			}
		} else {
			for _, c := range m.Channels {
				if c != chName {
					next = append(next, c)
				}
			}
			if next == nil {
				next = []string{}
			}
		}
		m.Channels = next
		nextMap[mName] = append([]string(nil), next...)
	}
	if len(cleanMembers) == 0 {
		return SwarmPost{}, fmt.Errorf("%w: members are required", ErrSwarmInvalidRequest)
	}

	op := "unsubscribe"
	if subscribe {
		op = "subscribe"
	}
	ts := now.UTC()
	ctrl := &SwarmChannelControl{
		Op:      op,
		Channel: chName,
		Members: cleanMembers,
		Prev:    prevMap,
		Next:    nextMap,
	}
	post := s.appendPost(actorName, SwarmPostControl, SwarmChannelMain, ctrl, nil,
		fmt.Sprintf("%sd %s on #%s", op, strings.Join(cleanMembers, ", "), chName), ts)
	s.UpdatedAt = ts
	return post, nil
}

func (s *SwarmState) PostInChannel(actor, channel, body string, now time.Time) (SwarmPost, []string, error) {
	if s == nil {
		return SwarmPost{}, nil, fmt.Errorf("%w: nil swarm", ErrSwarmInvalidRequest)
	}
	actorName := normalizeSwarmActor(actor)
	actorIdx := s.memberIndex(actorName)
	if actorIdx < 0 {
		return SwarmPost{}, nil, fmt.Errorf("%w: actor %q", ErrSwarmUnknownMember, actorName)
	}
	if s.Members[actorIdx].State == SwarmStateKilled {
		return SwarmPost{}, nil, fmt.Errorf("%w: killed member %q cannot post", ErrSwarmInvalidState, actorName)
	}
	chName := strings.TrimSpace(strings.ToLower(channel))
	if chName == "" {
		chName = SwarmChannelMain
	}
	if chName != SwarmChannelMain {
		chIdx := s.channelIndex(chName)
		if chIdx < 0 {
			return SwarmPost{}, nil, fmt.Errorf("%w: unknown channel %q", ErrSwarmInvalidChannel, chName)
		}
		if s.Channels[chIdx].Archived {
			return SwarmPost{}, nil, fmt.Errorf("%w: channel %q is archived", ErrSwarmInvalidChannel, chName)
		}
	}
	trimmed := strings.TrimSpace(body)
	if trimmed == "" {
		return SwarmPost{}, nil, fmt.Errorf("%w: post body is required", ErrSwarmInvalidRequest)
	}

	ts := now.UTC()
	tokens := ParseSwarmMentions(trimmed)
	activeLookup := func(c string) bool {
		idx := s.channelIndex(c)
		return idx >= 0 && !s.Channels[idx].Archived
	}

	wokenSet := make(map[string]struct{})
	for i := range s.Members {
		m := &s.Members[i]
		if m.Name == actorName || m.State == SwarmStateKilled {
			continue
		}
		eff := EffectiveChannels(m.Role, m.Channels, m.Name)
		wakes := MentionsIn(trimmed, m.Name, eff, activeLookup)
		if !wakes && chName != SwarmChannelMain && m.WakeMode == SwarmWakeAnything {
			wakes = containsString(eff, SwarmChannelAll) || containsString(eff, chName)
		}
		if !wakes && chName == SwarmChannelMain && m.WakeMode == SwarmWakeAnything {
			wakes = true
		}
		if !wakes {
			continue
		}
		if m.State == SwarmStateStopped {
			m.State = SwarmStateWaiting
			m.UpdatedAt = ts
		}
		if m.State == SwarmStateWaiting {
			wokenSet[m.Name] = struct{}{}
		}
	}

	woken := make([]string, 0, len(wokenSet))
	for name := range wokenSet {
		woken = append(woken, name)
	}
	sort.Strings(woken)

	post := s.appendPost(actorName, SwarmPostMessage, chName, nil, tokens, trimmed, ts)
	s.UpdatedAt = ts
	return post, woken, nil
}
