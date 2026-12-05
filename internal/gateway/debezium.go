package gateway

import (
	"encoding/json"

	"github.com/anthony-chaudhary/fak/internal/journal"
)

const (
	debeziumConnector = "fak"

	dbzOpCreate = "c"
	dbzOpUpdate = "u"
	dbzOpDelete = "d"

	dbzSourceChanges = "fak.changes" // the live coherence bus
	dbzSourceEvents  = "fak.events"  // the durable audit journal
)

type DebeziumSource struct {
	Connector  string `json:"connector"`           // always "fak"
	Name       string `json:"name"`                // logical source: the feed the event came from
	TSMs       int64  `json:"ts_ms"`               // wall-clock at the change; 0 when the feed does not stamp
	LSN        uint64 `json:"lsn"`                 // the drain cursor (Seq) as the log position
	WorldVer   uint64 `json:"world_ver"`           // fak consistency clock at the event
	TrustEpoch uint64 `json:"trust_epoch"`         // fak integrity clock at the event
	Principal  string `json:"principal,omitempty"` // isolation principal that produced a mutation
}

type DebeziumEnvelope struct {
	Op     string          `json:"op"`
	TSMs   int64           `json:"ts_ms"`
	Before json.RawMessage `json:"before"`
	After  json.RawMessage `json:"after"`
	Source DebeziumSource  `json:"source"`
}

type dbzChangePayload struct {
	Kind    string   `json:"kind"`              // "mutation" | "revocation"
	Tool    string   `json:"tool,omitempty"`    // mutation: the write-shaped tool
	Tags    []string `json:"tags,omitempty"`    // mutation: the invalidation scope
	Witness string   `json:"witness,omitempty"` // revocation: the refuted witness (the delete key)
	Evicted int      `json:"evicted,omitempty"` // revocation: pooled entries stranded
}

func ToDebezium(ev CoherenceEvent) DebeziumEnvelope {
	payload := mustMarshal(dbzChangePayload{
		Kind:    ev.Kind,
		Tool:    ev.Tool,
		Tags:    ev.Tags,
		Witness: ev.Witness,
		Evicted: ev.Evicted,
	})

	env := DebeziumEnvelope{
		TSMs: 0, // the live coherence bus does not wall-clock stamp; sourced only from the journal
		Source: DebeziumSource{
			Connector:  debeziumConnector,
			Name:       dbzSourceChanges,
			TSMs:       0,
			LSN:        ev.Seq,
			WorldVer:   ev.WorldVer,
			TrustEpoch: ev.TrustEpoch,
			Principal:  ev.principal,
		},
	}

	if ev.Kind == "revocation" {
		env.Op = dbzOpDelete
		env.Before = payload
		env.After = jsonNull
		return env
	}

	env.Op = dbzOpUpdate
	env.Before = jsonNull
	env.After = payload
	return env
}

type dbzRowPayload struct {
	Kind     string `json:"kind"`               // DECIDE | DENY | QUARANTINE | ...
	Tool     string `json:"tool,omitempty"`     //
	TraceID  string `json:"trace_id,omitempty"` // session correlation
	Verdict  string `json:"verdict,omitempty"`  //
	Reason   string `json:"reason,omitempty"`   // closed-vocabulary refusal class
	Witness  string `json:"witness,omitempty"`  // bounded-disclosure claim the verdict surfaced
	Hash     string `json:"hash"`               // chainHash of this row
	PrevHash string `json:"prev_hash"`          // chain link to the previous row
}

func RowToDebezium(r journal.Row) DebeziumEnvelope {
	payload := mustMarshal(dbzRowPayload{
		Kind:     r.Kind,
		Tool:     r.Tool,
		TraceID:  r.TraceID,
		Verdict:  r.Verdict,
		Reason:   r.Reason,
		Witness:  r.Witness,
		Hash:     r.Hash,
		PrevHash: r.PrevHash,
	})
	return DebeziumEnvelope{
		Op:     dbzOpCreate,
		TSMs:   r.TSUnixNano / 1_000_000, // ns → ms, the Debezium ts_ms unit
		Before: jsonNull,
		After:  payload,
		Source: DebeziumSource{
			Connector:  debeziumConnector,
			Name:       dbzSourceEvents,
			TSMs:       r.TSUnixNano / 1_000_000,
			LSN:        r.Seq,
			WorldVer:   0, // the journal row carries no world clock; 0 is honest, not inferred
			TrustEpoch: 0,
		},
	}
}

// jsonNull is the shared literal `null` for the unused before/after side.
var jsonNull = json.RawMessage("null")

func mustMarshal(v any) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		return jsonNull
	}
	return b
}
