# Two-Mode UI Visual Verification Doctrine

Visual and interactive UI verification should separate **live end-to-end verification** from **deterministic fixture replay**, with an explicit preference for the live server.

## Mode 1: Live Results-Server Mode (Preferred)

- Drive the UI against the real backend server and real API responses.
- **Why it is primary:** Replayed fixtures cannot catch a wrong request URL, mismatched query parameter, missing header, or stale response schema. Only the real server mode verifies the full client-server contract.

## Mode 2: Replayed Fixture Mode (Deterministic Regression)

- Serve recorded, sanitized API responses for fast, offline visual regression checks, layout/theme audits, and edge-case state reproduction (empty states, error banners, high-density tables).
- Keep fixture payloads schema-validated against the live server's current response types so fixture mode cannot silently drift from production behavior.
