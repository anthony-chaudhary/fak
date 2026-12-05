package gateway

import (
	"context"
	"sync"
)

func runNativeStreamDelivery(
	ctx context.Context,
	deadlineQualified bool,
	cancel context.CancelFunc,
	generate func(text, progress func(string) error) error,
	deliverText, deliverProgress func(string) error,
) (generationErr, deliveryErr error) {
	if !deadlineQualified {
		return generate(deliverText, deliverProgress), nil
	}
	stop := sync.OnceFunc(cancel)
	sender := newCoalescingSender(ctx, false, func(chunk DeltaChunk) error {
		if chunk.barrier {
			return deliverProgress(chunk.Text)
		}
		return deliverText(chunk.Text)
	}, stop)
	joined := false
	defer func() {
		if !joined {
			stop()
			_ = sender.Close()
		}
	}()
	generationErr = generate(func(text string) error { return sender.Send(text, 0) }, sender.barrier)
	deliveryErr = sender.Close()
	joined = true
	return generationErr, deliveryErr
}
