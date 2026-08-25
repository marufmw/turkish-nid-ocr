package mrz

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestResult_FailedStatusMarshalsMRZAsNull(t *testing.T) {
	r := Result{
		Status:       StatusFailed,
		Confidence:   0,
		ProcessingMS: 42,
		MRZ:          nil,
		Errors:       []string{ErrMRZLinesNotDetected},
	}
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(string(b), `"mrz":null`) {
		t.Errorf("marshaled result = %s, want to contain \"mrz\":null", b)
	}
}

func TestResult_EmptyErrorsMarshalsAsEmptyArrayNotNull(t *testing.T) {
	r := Result{
		Status:       StatusVerified,
		Confidence:   0.9,
		ProcessingMS: 100,
		MRZ:          &MRZ{},
		Errors:       []string{},
	}
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(string(b), `"errors":[]`) {
		t.Errorf("marshaled result = %s, want to contain \"errors\":[]", b)
	}
	if strings.Contains(string(b), `"errors":null`) {
		t.Errorf("marshaled result = %s, errors must never be null", b)
	}
}
