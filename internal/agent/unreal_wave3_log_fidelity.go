package agent

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
)

var (
	ErrLogStreamMismatch  = errors.New("agent: stdout stream bytes differ from persisted log")
	ErrLogShrunkOnResume  = errors.New("agent: persisted log shrunk across resume")
	ErrDuplicateMessageID = errors.New("agent: duplicate message_id survived deduplication")
)

type UnrealLogEntry struct {
	MessageID string `json:"message_id"`
	Seq       int    `json:"seq"`
	Body      string `json:"body"`
}

// VerifyUnrealLogEqualsExecution checks that streamed bytes match file bytes,
// log length is monotonically non-decreasing across resumes, and each
// non-empty MessageID appears at most once in the deduplicated history.
func VerifyUnrealLogEqualsExecution(streamBytes, fileBytes []byte, prevFileLen int) ([]UnrealLogEntry, error) {
	if !bytes.Equal(streamBytes, fileBytes) {
		return nil, fmt.Errorf("%w: stream=%d file=%d", ErrLogStreamMismatch, len(streamBytes), len(fileBytes))
	}
	if len(fileBytes) < prevFileLen {
		return nil, fmt.Errorf("%w: %d < %d", ErrLogShrunkOnResume, len(fileBytes), prevFileLen)
	}
	seen := make(map[string]struct{})
	var out []UnrealLogEntry
	for _, line := range bytes.Split(bytes.TrimSpace(fileBytes), []byte("\n")) {
		if len(line) == 0 {
			continue
		}
		var e UnrealLogEntry
		if err := json.Unmarshal(line, &e); err != nil {
			return nil, err
		}
		if e.MessageID != "" {
			if _, dup := seen[e.MessageID]; dup {
				return nil, fmt.Errorf("%w: %s", ErrDuplicateMessageID, e.MessageID)
			}
			seen[e.MessageID] = struct{}{}
		}
		out = append(out, e)
	}
	return out, nil
}
