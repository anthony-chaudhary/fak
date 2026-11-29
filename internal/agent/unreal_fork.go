package agent

// UnrealSessionRecordKind identifies a record in a durable session log.
type UnrealSessionRecordKind string

const (
	UnrealRecordTurn      UnrealSessionRecordKind = "turn"
	UnrealRecordItem      UnrealSessionRecordKind = "item"
	UnrealRecordOperation UnrealSessionRecordKind = "operation"
	UnrealRecordFork      UnrealSessionRecordKind = "fork"
)

// UnrealSessionRecord is a turn-indexed session log entry.
type UnrealSessionRecord struct {
	Kind      UnrealSessionRecordKind
	TurnIndex int
	Data      string
}

// ForkUnrealSessionAtTurn copies all non-operation records up through turnIndex,
// strips inherited operation snapshots so forked sessions never inherit stale
// async ops, and appends a fork marker record.
func ForkUnrealSessionAtTurn(records []UnrealSessionRecord, turnIndex int, forkLabel string) []UnrealSessionRecord {
	var out []UnrealSessionRecord
	for _, rec := range records {
		if rec.TurnIndex > turnIndex {
			continue
		}
		if rec.Kind == UnrealRecordOperation {
			continue
		}
		out = append(out, rec)
	}
	out = append(out, UnrealSessionRecord{
		Kind:      UnrealRecordFork,
		TurnIndex: turnIndex,
		Data:      forkLabel,
	})
	return out
}
