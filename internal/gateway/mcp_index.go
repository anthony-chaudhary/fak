package gateway

import (
	"encoding/json"
	"errors"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/selfquery"
)

const CompactDiscoveryToolName = "fak_capabilities"

type FeatureQueryRequest struct {
	Root   string `json:"root,omitempty"`
	Query  string `json:"query,omitempty"`
	Plane  string `json:"plane,omitempty"`
	Limit  int    `json:"limit,omitempty"`
	All    bool   `json:"all,omitempty"`
	Detail string `json:"detail,omitempty"`
}

var featureQueryInputSchema = json.RawMessage(`{
  "type": "object",
  "properties": {
    "root": {"type": "string", "description": "optional repo root; omitted means search upward for dos.toml from the server working directory"},
    "query": {"type": "string", "description": "non-empty intent to match against feature cards"},
    "plane": {"type": "string", "enum": ["dev", "live", "all"], "description": "which catalog plane to query; default all"},
    "limit": {"type": "integer", "description": "maximum result count; 0 or omitted uses the bounded feature-query default"},
    "all": {"type": "boolean", "description": "return every match; explicit opt-out from the default feature-query result cap"},
    "detail": {"type": "string", "description": "optional card name/detail_ref to fault schema, doc snippet, or memory explain plan for"}
  },
  "required": ["query"]
}`)

func (s *Server) featureQuery(req FeatureQueryRequest) (selfquery.Response, error) {
	if strings.TrimSpace(req.Query) == "" {
		return selfquery.Response{}, errors.New("fak_feature_query requires query")
	}
	cat, err := selfquery.Load(req.Root, selfquery.Options{
		Tools: selfquery.ToolDescriptorsFromMaps(s.exposedToolDescriptors()),
	})
	if err != nil {
		return selfquery.Response{}, err
	}
	return cat.Query(selfquery.Request{
		Query:  req.Query,
		Plane:  selfquery.Plane(req.Plane),
		Limit:  req.Limit,
		All:    req.All,
		Detail: req.Detail,
	})
}

type CapabilitiesRequest struct {
	Root  string `json:"root,omitempty"`
	Query string `json:"query,omitempty"`
	Limit int    `json:"limit,omitempty"`
}

const capabilitiesReuseHits = 4

type capabilitiesReuseCache struct {
	mu sync.Mutex

	valid      bool
	key        CapabilitiesRequest
	response   selfquery.CapabilitiesResponse
	remaining  int
	executions uint64
	hits       uint64
}

func (c *capabilitiesReuseCache) load(
	req CapabilitiesRequest,
	fn func() (selfquery.CapabilitiesResponse, error),
) (selfquery.CapabilitiesResponse, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.valid && c.key == req && c.remaining > 0 {
		c.remaining--
		c.hits++
		return c.response, nil
	}

	c.valid = false
	c.executions++
	resp, err := fn()
	if err != nil {
		return selfquery.CapabilitiesResponse{}, err
	}
	c.valid = true
	c.key = req
	c.response = resp
	c.remaining = capabilitiesReuseHits
	return resp, nil
}

func (c *capabilitiesReuseCache) snapshot() (executions, hits uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.executions, c.hits
}

var capabilitiesInputSchema = json.RawMessage(`{
  "type": "object",
  "properties": {
    "root": {"type": "string", "description": "optional repo root; omitted means search upward for dos.toml from the server working directory"},
    "query": {"type": "string", "description": "optional intent to rank the toolbelt by; omitted lists every card in stable order"},
    "limit": {"type": "integer", "description": "maximum result count; 0 or omitted means no cap"}
  }
}`)

func (s *Server) capabilities(req CapabilitiesRequest) (selfquery.CapabilitiesResponse, error) {
	return s.capabilitiesReuse.load(req, func() (selfquery.CapabilitiesResponse, error) {
		cat, err := selfquery.Load(req.Root, selfquery.Options{
			Tools: selfquery.ToolDescriptorsFromMaps(s.exposedToolDescriptors()),
		})
		if err != nil {
			return selfquery.CapabilitiesResponse{}, err
		}
		return cat.Capabilities(selfquery.CapabilitiesRequest{Query: req.Query, Limit: req.Limit})
	})
}
