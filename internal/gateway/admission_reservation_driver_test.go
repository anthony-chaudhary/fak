package gateway

import (
	"fmt"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/session"
)

var reservationDriverClock = time.Unix(100, 0)

func newReservationDriverController(t *testing.T, budget, maxNumSeqs int) (*AdmissionController, *session.Table, *session.Scheduler) {
	t.Helper()
	tbl := session.NewTable()
	sched := session.NewScheduler(session.StrictPriority)
	sched.Attach(tbl, session.AttachOptions{})

	ctl := NewAdmissionController(AdmissionPolicy{
		TokenBudget: budget,
		MaxNumSeqs:  maxNumSeqs,
		MaxWaiting:  64,
		AgingRounds: 1,
	})
	ctl.SetTable(tbl)
	ctl.SetSequencer(sched)
	ctl.SetClock(func() time.Time { return reservationDriverClock })
	return ctl, tbl, sched
}

func saturateRealQueue(t *testing.T, ctl *AdmissionController) string {
	t.Helper()
	capacity := ctl.Policy().MaxNumSeqs
	if capacity < 1 {
		t.Fatalf("saturateRealQueue: maxNumSeqs=%d leaves no running slot to fill", capacity)
	}
	first := ""
	for i := 0; i < capacity; i++ {
		id := "real-blocker"
		if i > 0 {
			id = fmt.Sprintf("real-blocker-%d", i)
		}
		if v := ctl.Offer(SeqRequest{TraceID: id, Tokens: 10}); v != VerdictAdmitted {
			t.Fatalf("%s: verdict = %s, want admitted", id, v)
		}
		if i == 0 {
			first = id
		}
	}
	if v := ctl.Offer(SeqRequest{TraceID: "real-waiter", Tokens: 5}); v != VerdictQueued {
		t.Fatalf("real-waiter: verdict = %s, want queued", v)
	}
	return first
}

func TestServedAdmissionDrivesReservations(t *testing.T) {
	t.Run("no_table_no_observation", func(t *testing.T) {
		bare := NewAdmissionController(AdmissionPolicy{TokenBudget: 100, MaxNumSeqs: 1, MaxWaiting: 8, AgingRounds: 1})
		bare.SetClock(func() time.Time { return reservationDriverClock })
		bare.Offer(SeqRequest{TraceID: "b-blocker", Tokens: 10})
		bare.Offer(SeqRequest{TraceID: "b-waiter", Tokens: 5})
		bare.Schedule()
		if got := bare.ReservationObservations(); len(got) != 0 {
			t.Fatalf("no table attached: ReservationObservations() = %+v, want empty", got)
		}
	})

	const knownPrefix = "sha256:known-prefix"
	ctl, tbl, sched := newReservationDriverController(t, 1000, 2)
	firstBlocker := saturateRealQueue(t, ctl)

	if _, ok := tbl.SetTurnIntent("tool-waiting", session.TurnIntent{
		ArrivingInMillis: 50,
		Prefix:           knownPrefix,
	}); !ok {
		t.Fatal("SetTurnIntent(tool-waiting) rejected")
	}

	offerBefore := ctl.Offer(SeqRequest{TraceID: "probe-before", Tokens: 5})
	if offerBefore != VerdictQueued && offerBefore != VerdictShed {
		t.Fatalf("probe with hint present = %s, want queued/shed (hint must not grant capacity)", offerBefore)
	}

	ctl.Complete(firstBlocker)
	if admitted := ctl.Schedule(); len(admitted) == 0 {
		t.Fatal("Schedule admitted nothing; test needs the served promotion path (not the empty-queue early return)")
	}

	obs := ctl.ReservationObservations()

	var created *ReservationObservation
	for i := range obs {
		if obs[i].Action == "created" {
			created = &obs[i]
			break
		}
	}
	if created == nil {
		t.Fatalf("no 'created' ReservationObservation after Schedule; got %+v", obs)
	}
	if created.TraceID != "tool-waiting" {
		t.Fatalf("created.TraceID = %q, want %q", created.TraceID, "tool-waiting")
	}
	if created.Prefix != knownPrefix {
		t.Fatalf("created.Prefix = %q, want %q", created.Prefix, knownPrefix)
	}
	if !created.At.Equal(reservationDriverClock) {
		t.Fatalf("created.At = %v, want the injected capture time %v", created.At, reservationDriverClock)
	}

	for _, o := range obs {
		switch o.Action {
		case "created", "expired", "canceled":
		default:
			t.Fatalf("observation Action %q outside {created,expired,canceled}: %+v", o.Action, o)
		}
		if o.Reason == "" {
			t.Fatalf("observation %+v has empty Reason, want a non-empty reason token", o)
		}
	}
	if got := sched.Reservations(reservationDriverClock); len(got) == 0 {
		t.Fatal("scheduler holds no reservation after a 'created' scan; a promotion may have deleted it")
	}

	statsAfter := ctl.Stats()
	if statsAfter.Running != 2 || statsAfter.TokensInUse != 15 {
		t.Fatalf("hint perturbed real accounting: running=%d tokens=%d, want 2/15 (real work only)",
			statsAfter.Running, statsAfter.TokensInUse)
	}

	for i := 0; i < 200; i++ {
		ctl.Schedule()
	}
	after := ctl.ReservationObservations()
	if len(after) > 64 {
		t.Fatalf("ReservationObservations() len = %d after 200 scans, want bounded (<= 64)", len(after))
	}
	createdForHint := 0
	for _, o := range after {
		if o.Action == "created" && o.TraceID == "tool-waiting" && o.Prefix == knownPrefix && o.At.Equal(reservationDriverClock) {
			createdForHint++
		}
	}
	if createdForHint != 1 {
		t.Fatalf("unchanged hint minted %d 'created' observations, want exactly 1 (generation must be stable)", createdForHint)
	}

	ctl2, tbl2, _ := newReservationDriverController(t, 1000, 2)
	saturateRealQueue(t, ctl2)
	tbl2.SetTurnIntent("hint-a", session.TurnIntent{ArrivingInMillis: 40, Prefix: "sha256:prefix-a"})
	tbl2.SetTurnIntent("hint-b", session.TurnIntent{ArrivingInMillis: 60, Prefix: "sha256:prefix-b"})
	ctl2.Schedule()
	var atA, atB time.Time
	for _, o := range ctl2.ReservationObservations() {
		if o.Action != "created" {
			continue
		}
		switch o.TraceID {
		case "hint-a":
			atA = o.At
		case "hint-b":
			atB = o.At
		}
	}
	if atA.IsZero() || atB.IsZero() {
		t.Fatalf("two hints in one round did not both mint 'created' observations: %+v", ctl2.ReservationObservations())
	}
	if !atA.Equal(atB) {
		t.Fatalf("two observations in ONE round have different At: %v != %v (capture must happen once)", atA, atB)
	}

	control, _, _ := newReservationDriverController(t, 1000, 2)
	hinted, hintedTbl, _ := newReservationDriverController(t, 1000, 2)
	hintedTbl.SetTurnIntent("tool-waiting", session.TurnIntent{ArrivingInMillis: 50, Prefix: knownPrefix})
	cv1 := control.Offer(SeqRequest{TraceID: "r1", Tokens: 10})
	hv1 := hinted.Offer(SeqRequest{TraceID: "r1", Tokens: 10})
	cv2 := control.Offer(SeqRequest{TraceID: "r2", Tokens: 5})
	hv2 := hinted.Offer(SeqRequest{TraceID: "r2", Tokens: 5})
	control.Schedule()
	hinted.Schedule()
	cs, hs := control.Stats(), hinted.Stats()
	if cv1 != hv1 || cv2 != hv2 {
		t.Fatalf("hint changed real verdicts: hint-free (%s,%s) vs hinted (%s,%s)", cv1, cv2, hv1, hv2)
	}
	if cs.Running != hs.Running || cs.TokensInUse != hs.TokensInUse {
		t.Fatalf("hint changed real capacity: hint-free running=%d tokens=%d, hinted running=%d tokens=%d",
			cs.Running, cs.TokensInUse, hs.Running, hs.TokensInUse)
	}
	if len(hinted.ReservationObservations()) == 0 {
		t.Fatal("hinted control minted no reservation; the equality above would be vacuous")
	}

	ctl3, tbl3, sched3 := newReservationDriverController(t, 1000, 2)
	saturateRealQueue(t, ctl3)
	tbl3.SetTurnIntent("gen-hint", session.TurnIntent{ArrivingInMillis: 30, Prefix: "sha256:gen-prefix"})
	ctl3.Schedule()
	firstCreated := latestCreated(ctl3.ReservationObservations(), "gen-hint", "sha256:gen-prefix")
	if firstCreated == nil {
		t.Fatalf("no first 'created' for gen-hint: %+v", ctl3.ReservationObservations())
	}

	expiredAt := reservationDriverClock.Add(time.Duration(session.DefaultReservationGrace) + time.Hour)
	ctl3.SetClock(func() time.Time { return expiredAt })
	ctl3.Schedule()

	var expiredSeen bool
	for _, o := range ctl3.ReservationObservations() {
		if o.Action == "expired" && o.TraceID == "gen-hint" && o.Prefix == "sha256:gen-prefix" {
			expiredSeen = true
		}
	}
	if !expiredSeen {
		t.Fatalf("no 'expired' observation for gen-hint after crossing the expiry boundary: %+v", ctl3.ReservationObservations())
	}
	if got := sched3.Reservations(expiredAt); len(got) != 0 {
		t.Fatalf("unchanged expired intent re-minted reservations: %+v", got)
	}
	if got := latestCreated(ctl3.ReservationObservations(), "gen-hint", "sha256:gen-prefix"); got == nil || got.Generation != firstCreated.Generation {
		t.Fatalf("unchanged expired intent minted a new generation: first=%+v latest=%+v", firstCreated, got)
	}

	clearedAt := expiredAt.Add(time.Hour)
	ctl3.SetClock(func() time.Time { return clearedAt })
	tbl3.SetTurnIntent("gen-hint", session.TurnIntent{})
	ctl3.Schedule()
	republishedAt := clearedAt.Add(time.Hour)
	ctl3.SetClock(func() time.Time { return republishedAt })
	tbl3.SetTurnIntent("gen-hint", session.TurnIntent{ArrivingInMillis: 30, Prefix: "sha256:gen-prefix"})
	ctl3.Schedule()
	secondCreated := latestCreated(ctl3.ReservationObservations(), "gen-hint", "sha256:gen-prefix")
	if secondCreated == nil {
		t.Fatalf("no created observation after clear and re-publish: %+v", ctl3.ReservationObservations())
	}
	if secondCreated.Generation == firstCreated.Generation {
		t.Fatalf("re-created reservation kept Generation %d; want a distinct generation for the same trace+prefix",
			secondCreated.Generation)
	}
	if secondCreated.Generation <= firstCreated.Generation {
		t.Fatalf("re-created Generation %d not strictly after first %d; generation must be monotonic",
			secondCreated.Generation, firstCreated.Generation)
	}
	if !secondCreated.At.Equal(republishedAt) {
		t.Fatalf("re-created At = %v, want the re-publish clock %v", secondCreated.At, republishedAt)
	}

	vanishAt := republishedAt.Add(time.Hour)
	ctl3.SetClock(func() time.Time { return vanishAt })
	tbl3.SetTurnIntent("gen-hint", session.TurnIntent{
		ArrivingInMillis: 30,
		Prefix:           "sha256:gen-prefix",
		WillDiscard:      true,
	})
	ctl3.Schedule()
	if got := sched3.Reservations(vanishAt); len(got) != 0 {
		t.Fatalf("after the hint vanished the scheduler still holds %+v, want none", got)
	}
	var canceledSeen bool
	for _, o := range ctl3.ReservationObservations() {
		if o.Action == "canceled" && o.TraceID == "gen-hint" && o.Prefix == "sha256:gen-prefix" &&
			o.Generation == secondCreated.Generation && o.At.Equal(vanishAt) {
			if o.Reason == "" {
				t.Fatalf("canceled observation for generation %d has empty Reason: %+v", secondCreated.Generation, o)
			}
			canceledSeen = true
		}
	}
	if !canceledSeen {
		t.Fatalf("vanished hint minted no 'canceled' retirement observation for generation %d: %+v",
			secondCreated.Generation, ctl3.ReservationObservations())
	}

	ctl4, tbl4, sched4 := newReservationDriverController(t, 1000, 2)
	saturateRealQueue(t, ctl4)
	tbl4.SetTurnIntent("discard-hint", session.TurnIntent{ArrivingInMillis: 50, Prefix: "sha256:x", WillDiscard: true})
	tbl4.SetTurnIntent("noprefix-hint", session.TurnIntent{ArrivingInMillis: 50})
	tbl4.SetTurnIntent("noarrive-hint", session.TurnIntent{Prefix: "sha256:y"})
	ctl4.Schedule()
	for _, o := range ctl4.ReservationObservations() {
		switch o.TraceID {
		case "discard-hint", "noprefix-hint", "noarrive-hint":
			t.Fatalf("invalid hint %q produced an observation: %+v", o.TraceID, o)
		}
	}
	if got := sched4.Reservations(reservationDriverClock); len(got) != 0 {
		t.Fatalf("invalid hints minted reservations: %+v", got)
	}

	ctl5, tbl5, _ := newReservationDriverController(t, 20, 2)
	if v := ctl5.Offer(SeqRequest{TraceID: "sat-blocker", Tokens: 20}); v != VerdictAdmitted {
		t.Fatalf("sat-blocker: verdict = %s, want admitted (budget 20)", v)
	}
	tbl5.SetTurnIntent("sat-hint", session.TurnIntent{ArrivingInMillis: 50, Prefix: "sha256:sat"})
	ctl5.Schedule()
	satVerdict := ctl5.Offer(SeqRequest{TraceID: "sat-real", Tokens: 20})
	if satVerdict != VerdictQueued && satVerdict != VerdictShed {
		t.Fatalf("real request with a hint present and a saturated budget = %s, want queued/shed", satVerdict)
	}
	if st := ctl5.Stats(); st.TokensInUse != 20 {
		t.Fatalf("hint consumed admission budget: TokensInUse = %d, want 20 (reservations must not decrement capacity)", st.TokensInUse)
	}

	bumpCtl, bumpTbl, bumpSched := newReservationDriverController(t, 1000, 2)
	saturateRealQueue(t, bumpCtl)
	const bumpPrefix = "sha256:bump-prefix"
	bumpTbl.SetTurnIntent("bump-hint", session.TurnIntent{ArrivingInMillis: 50, Prefix: bumpPrefix})
	bumpCtl.Schedule()

	firstObs := bumpCtl.ReservationObservations()
	firstGen := latestCreated(firstObs, "bump-hint", bumpPrefix)
	if firstGen == nil {
		t.Fatalf("no initial 'created' for bump-hint: %+v", firstObs)
	}
	if got := bumpSched.Reservations(reservationDriverClock); len(got) != 1 {
		t.Fatalf("bump-hint: scheduler holds %d reservations after first scan, want exactly 1", len(got))
	}

	if _, ok := bumpTbl.SetPriority("bump-hint", 1); !ok {
		t.Fatal("SetPriority(bump-hint) rejected")
	}
	bumpCtl.Schedule()

	afterObs := bumpCtl.ReservationObservations()
	if len(afterObs) != len(firstObs) {
		t.Fatalf("rev bump on a live hint changed observation count: %d -> %d (want unchanged): %+v",
			len(firstObs), len(afterObs), afterObs)
	}
	for _, o := range afterObs {
		if o.TraceID == "bump-hint" && o.Prefix == bumpPrefix && o.Action != "created" {
			t.Fatalf("rev bump on a live hint minted a %q observation for the same trace+prefix: %+v", o.Action, o)
		}
	}
	if afterGen := latestCreated(afterObs, "bump-hint", bumpPrefix); afterGen == nil {
		t.Fatalf("rev bump lost the bump-hint 'created' observation: %+v", afterObs)
	} else if afterGen.Generation != firstGen.Generation {
		t.Fatalf("rev bump changed the tracked generation: %d -> %d (want in-place refresh, generation unchanged)",
			firstGen.Generation, afterGen.Generation)
	}
	if got := bumpSched.Reservations(reservationDriverClock); len(got) != 1 {
		t.Fatalf("rev bump: scheduler holds %d reservations, want exactly 1 (unchanged hold)", len(got))
	}

	noSched := NewAdmissionController(AdmissionPolicy{TokenBudget: 1000, MaxNumSeqs: 2, MaxWaiting: 64, AgingRounds: 1})
	noSchedTbl := session.NewTable()
	noSched.SetTable(noSchedTbl) // deliberately NO SetSequencer
	noSched.SetClock(func() time.Time { return reservationDriverClock })
	firstNoSched := saturateRealQueue(t, noSched)
	noSchedTbl.SetTurnIntent("no-sched-hint", session.TurnIntent{ArrivingInMillis: 50, Prefix: "sha256:no-sched"})
	noSched.Complete(firstNoSched)
	if admitted := noSched.Schedule(); len(admitted) == 0 {
		t.Fatal("no-scheduler controller admitted nothing; real queue was not saturated/promoted")
	}
	if got := noSched.ReservationObservations(); len(got) != 0 {
		t.Fatalf("no-scheduler controller minted observations: %+v (scan must stay inert)", got)
	}
	if st := noSched.Stats(); st.Running != 2 || st.TokensInUse != 15 {
		t.Fatalf("no-scheduler controller real accounting perturbed: running=%d tokens=%d, want 2/15", st.Running, st.TokensInUse)
	}

	var nilCtl *AdmissionController
	if got := nilCtl.ReservationObservations(); got != nil {
		t.Fatalf("nil controller ReservationObservations() = %+v, want nil", got)
	}
}

func latestCreated(obs []ReservationObservation, trace, prefix string) *ReservationObservation {
	var out *ReservationObservation
	for i := range obs {
		o := obs[i]
		if o.Action == "created" && o.TraceID == trace && o.Prefix == prefix {
			out = &obs[i]
		}
	}
	return out
}
