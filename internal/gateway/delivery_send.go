package gateway

import (
	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/egressfloor"
)

func init() {
	for _, pr := range egressfloor.DeliveryReasonPairs {
		abi.RegisterReason(pr.Code, pr.Name)
	}
}

type DeliveryTransport func(platform egressfloor.Platform, destination, redactedBody string) error

type DeliveryWitness func(line string)

type DeliverySender struct {
	Policy    egressfloor.DeliveryPolicy
	Transport DeliveryTransport
	Witness   DeliveryWitness
}

func (s DeliverySender) Send(d egressfloor.Delivery) (egressfloor.DeliveryRecord, error) {
	rec := s.Policy.Adjudicate(d)
	if s.Witness != nil {
		s.Witness(rec.Witness())
	}
	if !rec.Allowed || s.Transport == nil {
		return rec, nil
	}
	return rec, s.Transport(rec.Platform, rec.Destination, rec.RedactedMessage)
}
