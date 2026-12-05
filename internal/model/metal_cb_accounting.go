package model

func (s *Session) ResetMetalCommandBuffers() {
	if s == nil {
		return
	}
	s.metalCommandBuffers = 0
	s.metalGraphCommandBuffers = 0
}

func (s *Session) MetalCommandBuffers() int {
	if s == nil {
		return 0
	}
	return s.metalCommandBuffers + s.metalGraphCommandBuffers
}

func (s *Session) MetalGraphCommandBuffers() int {
	if s == nil {
		return 0
	}
	return s.metalGraphCommandBuffers
}

func (s *Session) MetalDispatchCommandBuffers() int {
	if s == nil {
		return 0
	}
	return s.metalCommandBuffers
}

func (s *Session) countMetalCommandBuffer(n int) {
	if s == nil || n <= 0 {
		return
	}
	s.metalCommandBuffers += n
}

func (s *Session) countMetalGraphCommandBuffer(n int) {
	if s == nil || n <= 0 {
		return
	}
	s.metalGraphCommandBuffers += n
}
