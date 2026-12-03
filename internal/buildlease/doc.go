// Package buildlease implements the client side of the host-wide kernel-locked
// FIFO admission queue for Go build and verification commands. It shares the
// %LOCALAPPDATA%/Fleet/build.lock (or FAK_BUILD_LEASE_DIR) slot pool, queue
// ticket protocol, and waits.jsonl ledger with the companion buildlease
// coordinator so public fak verification children participate in the same
// host-wide admission and workload-reservation rules.
package buildlease
