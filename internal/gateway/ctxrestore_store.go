package gateway

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/ctxplan"
	"github.com/anthony-chaudhary/fak/internal/recall"
)

func restoreFromStore(ctx context.Context, store ctxplan.Store, digest string) (ctxplan.Span, []byte, error) {
	digest = strings.TrimSpace(digest)
	if store == nil || digest == "" {
		return ctxplan.Span{}, nil, ErrRestoreMiss
	}
	spans, err := store.Spans(ctx)
	if err != nil {
		return ctxplan.Span{}, nil, err
	}
	for _, sp := range spans {
		if sp.Digest != digest {
			continue
		}
		body, err := store.Materialize(ctx, sp.ID)
		if err != nil {
			switch {
			case errors.Is(err, ctxplan.ErrSealed):
				return sp, nil, errWrap(ErrRestoreRefused, ctxplan.ErrSealed)
			case errors.Is(err, ctxplan.ErrTombstoned):
				return sp, nil, errWrap(ErrRestoreRefused, ctxplan.ErrTombstoned)
			default:
				return sp, nil, err
			}
		}
		return sp, body, nil
	}
	return ctxplan.Span{}, nil, ErrRestoreMiss
}

func (s *Server) restoreFromImage(ctx context.Context, imageDir, digest string) (ctxplan.Span, []byte, error) {
	sess, err := recall.Load(imageDir)
	if err != nil {
		return ctxplan.Span{}, nil, fmt.Errorf("load core image: %w", err)
	}
	return restoreFromStore(ctx, recall.NewCtxStore(sess), digest)
}
