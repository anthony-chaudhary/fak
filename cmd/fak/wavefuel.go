package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"time"

	"github.com/anthony-chaudhary/fak/internal/wavefuel"
)

func cmdWaveFuel(argv []string) {
	os.Exit(runWaveFuel(os.Stdout, os.Stderr, argv))
}

type waveFuelReceipt struct {
	Verdict           string `json:"verdict"`
	TokensBudget      int64  `json:"tokens_budget"`
	TokensSpent       int64  `json:"tokens_spent"`
	TokensRemaining   int64  `json:"tokens_remaining"`
	SessionsCap       int    `json:"sessions_cap"`
	SessionsAllocated int    `json:"sessions_allocated"`
	SessionsRemaining int    `json:"sessions_remaining"`
	Deadline          string `json:"deadline"`
}

func runWaveFuel(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("wavefuel", flag.ContinueOnError)
	fs.SetOutput(stderr)
	tokens := fs.Int64("tokens", 2000000, "wave context-token budget cap (must be > 0)")
	sessions := fs.Int("sessions", 30, "worker-session cap (>= 0)")
	deadline := fs.Duration("deadline", 4*time.Hour, "landing deadline from now (must be > 0)")
	spend := fs.Int64("spend", 0, "context tokens to debit now (>= 0)")
	allocate := fs.Int("allocate", 0, "worker sessions to reserve now (>= 0)")
	asJSON := fs.Bool("json", false, "emit the receipt as indented JSON")

	if rc, ok := parseFlagsOrHelp(fs, argv); !ok {
		return rc
	}

	if *tokens <= 0 {
		fmt.Fprintln(stderr, "fak wavefuel: --tokens must be > 0")
		return 2
	}
	if *sessions < 0 {
		fmt.Fprintln(stderr, "fak wavefuel: --sessions must be >= 0")
		return 2
	}
	if *deadline <= 0 {
		fmt.Fprintln(stderr, "fak wavefuel: --deadline must be > 0")
		return 2
	}
	if *spend < 0 {
		fmt.Fprintln(stderr, "fak wavefuel: --spend must be >= 0")
		return 2
	}
	if *allocate < 0 {
		fmt.Fprintln(stderr, "fak wavefuel: --allocate must be >= 0")
		return 2
	}

	now := time.Now()
	acct := wavefuel.NewAccount(*tokens, *sessions, now.Add(*deadline))

	receipt := waveFuelReceipt{
		Verdict:      "OK",
		TokensBudget: *tokens,
		SessionsCap:  *sessions,
		Deadline:     now.Add(*deadline).Format(time.RFC3339),
	}

	if *spend > 0 {
		switch err := acct.Debit(*spend, now); {
		case err == nil:
			receipt.TokensSpent = *spend
		case errors.Is(err, wavefuel.ErrExhausted):
			receipt.Verdict = "EXHAUSTED"
		default:
			fmt.Fprintf(stderr, "fak wavefuel: unexpected debit error: %v\n", err)
			return 1
		}
	}

	for i := 0; i < *allocate; i++ {
		_, err := acct.AllocateSession(now)
		if err != nil {
			if !errors.Is(err, wavefuel.ErrExhausted) {
				fmt.Fprintf(stderr, "fak wavefuel: unexpected allocation error: %v\n", err)
				return 1
			}
			receipt.Verdict = "EXHAUSTED"
			break
		}
		receipt.SessionsAllocated++
	}

	receipt.TokensRemaining = acct.RemainingTokens()
	receipt.SessionsRemaining = acct.RemainingSessions()

	if *asJSON {
		out, err := json.MarshalIndent(receipt, "", "  ")
		if err != nil {
			fmt.Fprintf(stderr, "fak wavefuel: encode json: %v\n", err)
			return 1
		}
		fmt.Fprintln(stdout, string(out))
		return 0
	}

	fmt.Fprintf(stdout, "verdict=%s tokens_remaining=%d/%d sessions_allocated=%d/%d spent=%d deadline=%s\n",
		receipt.Verdict, receipt.TokensRemaining, receipt.TokensBudget,
		receipt.SessionsAllocated, receipt.SessionsCap, receipt.TokensSpent, deadline.String())
	return 0
}
