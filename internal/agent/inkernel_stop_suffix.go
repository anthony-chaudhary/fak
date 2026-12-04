package agent

import "strings"

func firstStopIndex(text string, stops []string) int {
	first := len(text)
	for _, stop := range stops {
		if stop != "" {
			if i := strings.Index(text, stop); i >= 0 && i < first {
				first = i
			}
		}
	}
	return first
}

type stopSuffixGuard struct {
	emit    StreamSink
	stops   []string
	held    string
	stopped bool
}

func newStopSuffixGuard(emit StreamSink, stops []string) *stopSuffixGuard {
	filtered := make([]string, 0, len(stops))
	for _, stop := range stops {
		if stop != "" {
			filtered = append(filtered, stop)
		}
	}
	return &stopSuffixGuard{emit: emit, stops: filtered}
}

func (g *stopSuffixGuard) feed(piece string) error {
	if piece == "" || g.stopped {
		return nil
	}
	buf := g.held + piece
	g.held = ""
	if cut := firstStopIndex(buf, g.stops); cut < len(buf) {
		g.stopped = true
		return g.emitText(buf[:cut])
	}
	keep := 0
	for _, stop := range g.stops {
		max := len(stop) - 1
		if max > len(buf) {
			max = len(buf)
		}
		for n := max; n > keep; n-- {
			if strings.HasSuffix(buf, stop[:n]) {
				keep = n
				break
			}
		}
	}
	if keep > 0 {
		g.held = buf[len(buf)-keep:]
		buf = buf[:len(buf)-keep]
	}
	return g.emitText(buf)
}

func (g *stopSuffixGuard) flush() error {
	if g.stopped {
		return nil
	}
	held := g.held
	g.held = ""
	return g.emitText(held)
}

func (g *stopSuffixGuard) emitText(text string) error {
	if text == "" {
		return nil
	}
	return g.emit(text)
}
