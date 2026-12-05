package gateway

import (
	"encoding/json"
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/trajquery"
)

type TrajQueryRequest struct {
	View         trajquery.View  `json:"view"`
	SQL          string          `json:"sql"`
	Corpus       []trajquery.Row `json:"corpus,omitempty"`
	ValidateOnly bool            `json:"validate_only,omitempty"`
}

type TrajQueryResponse struct {
	Schema     trajquery.ViewSchema `json:"schema"`
	Valid      bool                 `json:"valid"`
	Violations []string             `json:"violations,omitempty"`
	Rewritten  string               `json:"rewritten,omitempty"`
	Rows       []trajquery.Row      `json:"rows,omitempty"`
}

func (s *Server) trajQuery(req TrajQueryRequest) (TrajQueryResponse, error) {
	q, err := trajquery.Parse(req.SQL)
	if err != nil {
		return TrajQueryResponse{}, fmt.Errorf("fak_trajquery: parse error: %w", err)
	}
	resp := TrajQueryResponse{Schema: req.View.Schema()}
	// Validate with the corpus so the dynamic no-leak check runs too when rows are present.
	rep := req.View.Validate(q, req.Corpus)
	resp.Valid = rep.Valid
	resp.Violations = rep.Violations
	if !rep.Valid {
		return resp, nil // scope refusal is data, not a fault — never leak rows
	}
	rewritten, err := req.View.Rewrite(q)
	if err != nil {
		return TrajQueryResponse{}, fmt.Errorf("fak_trajquery: rewrite error: %w", err)
	}
	resp.Rewritten = rewritten.String()
	if req.ValidateOnly {
		return resp, nil
	}
	rows, err := rewritten.Execute(req.Corpus)
	if err != nil {
		return TrajQueryResponse{}, fmt.Errorf("fak_trajquery: execute error: %w", err)
	}
	resp.Rows = rows
	return resp, nil
}

var trajqueryInputSchema = json.RawMessage(`{
  "type": "object",
  "properties": {
    "view": {
      "type": "object",
      "description": "the operator-published scoped view: the ONLY sanctioned query target (the base relation is never queried directly)",
      "properties": {
        "name": {"type": "string", "description": "the relation name your SQL must target; querying 'base' instead is a scope escape"},
        "base": {"type": "string", "description": "the underlying corpus relation the rewrite reads (not a legal query target)"},
        "columns": {"type": "array", "items": {"type": "string"}, "description": "allowlist of columns you may project (SELECT) or filter (WHERE); any other column is refused"},
        "enums": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "string"}}, "description": "optional per-column closed set of allowed WHERE literals, {\"column\": [\"lit\", ...]}. A WHERE value on an enum column must be one of these literals on ANY operator — documenting the legal values and blocking one-literal-at-a-time probing"},
        "scope": {"type": "array", "description": "non-removable row predicates ANDed into every query", "items": {"type": "object", "properties": {"field": {"type": "string"}, "op": {"type": "string", "enum": ["=", "!=", "<", ">", "<=", ">=", "LIKE"]}, "value": {"type": "string"}}, "required": ["field", "op", "value"]}}
      },
      "required": ["name", "base", "columns"]
    },
    "sql": {"type": "string", "description": "a SELECT over the view: SELECT <cols|*> FROM <view.name> [WHERE <field op literal> AND ...] [LIMIT n]"},
    "corpus": {"type": "array", "items": {"type": "object"}, "description": "the trajectory rows to execute over; each row is an object of column -> value"},
    "validate_only": {"type": "boolean", "description": "check scope soundness WITHOUT executing (no rows returned)"}
  },
  "required": ["view", "sql"]
}`)

func trajqueryToolDescriptor() map[string]any {
	return map[string]any{
		"name":        "fak_trajquery",
		"description": "Run a read-only SQL SELECT over your trajectory corpus inside an operator-published scoped view. Only allowlisted columns and declared enums are valid; the server adds immutable scope predicates, and scope escapes return valid:false with no rows. Pass view, sql, optional corpus or validate_only. Returns schema, rewritten query, violations, and rows.",
		"inputSchema": trajqueryInputSchema,
		"annotations": map[string]any{"readOnlyHint": true, "read_only_hint": true, "idempotentHint": true, "idempotent_hint": true},
	}
}
