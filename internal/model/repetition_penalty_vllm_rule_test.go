package model

import (
	"errors"
	"math"
	"testing"
)

func TestValidateRepetitionPenalty(t *testing.T) {
	tests := []struct {
		name              string
		repetitionPenalty float64
		temperature       float64
		wantErr           bool
		wantStatus        int
	}{
		{
			name:              "neutral repetition penalty with zero temperature allowed",
			repetitionPenalty: 1.0,
			temperature:       0.0,
			wantErr:           false,
		},
		{
			name:              "neutral repetition penalty with positive temperature allowed",
			repetitionPenalty: 1.0,
			temperature:       0.7,
			wantErr:           false,
		},
		{
			name:              "non-neutral repetition penalty with positive temperature allowed",
			repetitionPenalty: 1.15,
			temperature:       0.2,
			wantErr:           false,
		},
		{
			name:              "sub-unity repetition penalty with positive temperature allowed",
			repetitionPenalty: 0.9,
			temperature:       0.5,
			wantErr:           false,
		},
		{
			name:              "non-neutral repetition penalty with zero temperature rejected 400",
			repetitionPenalty: 1.1,
			temperature:       0.0,
			wantErr:           true,
			wantStatus:        400,
		},
		{
			name:              "sub-unity repetition penalty with zero temperature rejected 400",
			repetitionPenalty: 0.95,
			temperature:       0.0,
			wantErr:           true,
			wantStatus:        400,
		},
		{
			name:              "negative temperature rejected 400",
			repetitionPenalty: 1.0,
			temperature:       -0.1,
			wantErr:           true,
			wantStatus:        400,
		},
		{
			name:              "non-positive repetition penalty rejected 400",
			repetitionPenalty: 0.0,
			temperature:       0.5,
			wantErr:           true,
			wantStatus:        400,
		},
		{
			name:              "NaN repetition penalty rejected 400",
			repetitionPenalty: math.NaN(),
			temperature:       0.5,
			wantErr:           true,
			wantStatus:        400,
		},
		{
			name:              "Inf temperature rejected 400",
			repetitionPenalty: 1.1,
			temperature:       math.Inf(1),
			wantErr:           true,
			wantStatus:        400,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidateSamplingRepetitionPenalty(RepetitionPenaltyRequest{
				RepetitionPenalty: tc.repetitionPenalty,
				Temperature:       tc.temperature,
			})
			if !tc.wantErr {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("expected error, got nil")
			}
			var valErr *RepetitionPenaltyValidationError
			if !errors.As(err, &valErr) {
				t.Fatalf("expected *RepetitionPenaltyValidationError, got %T", err)
			}
			if valErr.HTTPStatus() != tc.wantStatus {
				t.Fatalf("got status %d, want %d", valErr.HTTPStatus(), tc.wantStatus)
			}
		})
	}
}
