package model

func (c Config) MaxWindow() int {
	max := 0
	for l := 0; l < c.NumLayers; l++ {
		w := c.windowForLayer(l) // -1 (or <=0) means full causal / unset for this layer
		if w <= 0 {
			return 0
		}
		if w > max {
			max = w
		}
	}
	return max
}

func (s *Session) TrimToWindow(slack int) int {
	w := s.M.Cfg.MaxWindow()
	if w <= 0 {
		return 0 // no window configured -> nothing is safely droppable
	}
	if slack < 0 {
		slack = 0
	}
	if s.Cache.Len() <= w+slack {
		return 0
	}
	over := s.Cache.Len() - w
	return s.Cache.Evict(0, over)
}
