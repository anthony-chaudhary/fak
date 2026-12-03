package agentqueue

import (
	"errors"
	"fmt"
)

// ErrLineageMismatch marks inconsistent or conflicting execution lineage.
var ErrLineageMismatch = errors.New("agentqueue: execution lineage mismatch")

// Lineage binds the immutable primary GoalID to distinct task and session
// identities. It is never inferred; callers supply it explicitly. A nil
// *Lineage means "unset" (old snapshots predating lineage stay valid).
type Lineage struct {
	GoalID          string `json:"goal_id"`
	RootTaskID      string `json:"root_task_id"`
	ParentTaskID    string `json:"parent_task_id,omitempty"`
	TaskID          string `json:"task_id"`
	ParentSessionID string `json:"parent_session_id,omitempty"`
}

// Validate checks a lineage; a nil lineage is valid (legacy record).
func (l *Lineage) Validate() error {
	if l == nil {
		return nil
	}
	if l.GoalID == "" || l.RootTaskID == "" || l.TaskID == "" {
		return fmt.Errorf("%w: goal_id, root_task_id and task_id are required", ErrLineageMismatch)
	}
	if l.GoalID == l.TaskID || l.GoalID == l.RootTaskID || l.GoalID == l.ParentTaskID || (l.ParentSessionID != "" && l.GoalID == l.ParentSessionID) {
		return fmt.Errorf("%w: goal_id must be distinct from task and session ids", ErrLineageMismatch)
	}
	if l.ParentTaskID == "" {
		if l.RootTaskID != l.TaskID {
			return fmt.Errorf("%w: task without parent must be its own root", ErrLineageMismatch)
		}
		return nil
	}
	if l.ParentTaskID == l.TaskID || l.RootTaskID == l.TaskID {
		return fmt.Errorf("%w: child task cannot be its own parent or root", ErrLineageMismatch)
	}
	return nil
}

// Equal reports whether two lineages are identical (nil equals nil only).
func (l *Lineage) Equal(o *Lineage) bool {
	if l == nil || o == nil {
		return l == o
	}
	return *l == *o
}

func (l *Lineage) clone() *Lineage {
	if l == nil {
		return nil
	}
	c := *l
	return &c
}
