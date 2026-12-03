package model

// JointTwoConversationSpeculationPolicy decides whether speculative decoding
// should be enabled based on the number of active conversations.
type JointTwoConversationSpeculationPolicy struct {
	MaxActiveForSpeculation int
}

// DefaultJointTwoConversationSpeculationPolicy returns the default policy
// enabling speculation for 1 to 2 active conversations and disabling above 2.
func DefaultJointTwoConversationSpeculationPolicy() JointTwoConversationSpeculationPolicy {
	return JointTwoConversationSpeculationPolicy{MaxActiveForSpeculation: 2}
}

// ShouldSpeculate reports whether speculation is enabled for activeConversations.
// Speculation is enabled for 1..maxActive (default 2) and disabled for 0 or >maxActive.
func (p JointTwoConversationSpeculationPolicy) ShouldSpeculate(activeConversations int) bool {
	maxActive := p.MaxActiveForSpeculation
	if maxActive <= 0 {
		maxActive = 2
	}
	return activeConversations >= 1 && activeConversations <= maxActive
}
