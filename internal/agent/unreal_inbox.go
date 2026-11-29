package agent

// UnrealInbox deduplicates incoming inputs by caller-supplied stable input IDs
// and can be seeded from persisted session history on resume.
type UnrealInbox struct {
	seen  map[string]struct{}
	queue []UnrealInboxItem
}

type UnrealInboxItem struct {
	InputID string
	Payload string
}

// NewUnrealInbox creates an inbox seeded with previously persisted input IDs.
func NewUnrealInbox(persistedInputIDs []string) *UnrealInbox {
	seen := make(map[string]struct{}, len(persistedInputIDs))
	for _, id := range persistedInputIDs {
		if id != "" {
			seen[id] = struct{}{}
		}
	}
	return &UnrealInbox{seen: seen}
}

// Enqueue admits item if its InputID is empty or has not been seen before.
// Returns true if admitted, false if deduplicated.
func (in *UnrealInbox) Enqueue(item UnrealInboxItem) bool {
	if item.InputID != "" {
		if _, dup := in.seen[item.InputID]; dup {
			return false
		}
		in.seen[item.InputID] = struct{}{}
	}
	in.queue = append(in.queue, item)
	return true
}

// Drain returns all queued items and clears the queue while retaining seen IDs.
func (in *UnrealInbox) Drain() []UnrealInboxItem {
	out := in.queue
	in.queue = nil
	return out
}
