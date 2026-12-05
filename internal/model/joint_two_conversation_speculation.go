package model

type JointTwoConversationSpeculationPolicy struct {
	MaxActiveForSpeculation int
}

func DefaultJointTwoConversationSpeculationPolicy() JointTwoConversationSpeculationPolicy {
	return JointTwoConversationSpeculationPolicy{MaxActiveForSpeculation: 2}
}

func (p JointTwoConversationSpeculationPolicy) ShouldSpeculate(activeConversations int) bool {
	maxActive := p.MaxActiveForSpeculation
	if maxActive <= 0 {
		maxActive = 2
	}
	return activeConversations >= 1 && activeConversations <= maxActive
}
