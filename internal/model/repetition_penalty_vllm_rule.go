package model

import (
	"fmt"
	"math"
)

// RepetitionPenaltyValidationError represents an HTTP 400 validation failure
// for repetition_penalty and temperature combinations.
type RepetitionPenaltyValidationError struct {
	StatusCode int
	Field      string
	Message    string
}

func (e *RepetitionPenaltyValidationError) Error() string {
	return fmt.Sprintf("HTTP %d (%s): %s", e.StatusCode, e.Field, e.Message)
}

// HTTPStatus returns the HTTP status code associated with the validation error.
func (e *RepetitionPenaltyValidationError) HTTPStatus() int {
	return e.StatusCode
}

// RepetitionPenaltyRequest holds the sampling parameters checked by the vLLM
// repetition penalty validation rule.
type RepetitionPenaltyRequest struct {
	RepetitionPenalty float64
	Temperature       float64
}

// ValidateRepetitionPenalty enforces the vLLM sampling rule:
// when repetition_penalty != 1.0, temperature must be strictly greater than 0;
// otherwise a 400 validation error is returned.
func ValidateRepetitionPenalty(repetitionPenalty, temperature float64) error {
	if math.IsNaN(repetitionPenalty) || math.IsInf(repetitionPenalty, 0) {
		return &RepetitionPenaltyValidationError{
			StatusCode: 400,
			Field:      "repetition_penalty",
			Message:    "repetition_penalty must be a finite number",
		}
	}
	if repetitionPenalty <= 0 {
		return &RepetitionPenaltyValidationError{
			StatusCode: 400,
			Field:      "repetition_penalty",
			Message:    "repetition_penalty must be > 0",
		}
	}
	if math.IsNaN(temperature) || math.IsInf(temperature, 0) {
		return &RepetitionPenaltyValidationError{
			StatusCode: 400,
			Field:      "temperature",
			Message:    "temperature must be a finite number",
		}
	}
	if temperature < 0 {
		return &RepetitionPenaltyValidationError{
			StatusCode: 400,
			Field:      "temperature",
			Message:    "temperature must be >= 0",
		}
	}
	if repetitionPenalty != 1.0 && temperature <= 0 {
		return &RepetitionPenaltyValidationError{
			StatusCode: 400,
			Field:      "temperature",
			Message:    "repetition_penalty != 1.0 requires temperature > 0",
		}
	}
	return nil
}

// ValidateSamplingRepetitionPenalty validates a RepetitionPenaltyRequest.
func ValidateSamplingRepetitionPenalty(req RepetitionPenaltyRequest) error {
	return ValidateRepetitionPenalty(req.RepetitionPenalty, req.Temperature)
}
