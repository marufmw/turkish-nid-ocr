package mrz

import (
	"testing"
	"time"
)

func TestResolveDOBDate_RecentPastStaysInCurrentCentury(t *testing.T) {
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)
	got, err := ResolveDOBDate("050615", ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "2005-06-15" {
		t.Errorf("ResolveDOBDate(050615) = %q, want 2005-06-15", got)
	}
}

func TestResolveDOBDate_WouldBeFutureRollsBackACentury(t *testing.T) {
	// Reference "today" is 2026-08-25. YY=40 in the current century (2040)
	// would be a future birth date, which is impossible, so it must resolve
	// to 1940 instead.
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)
	got, err := ResolveDOBDate("400101", ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "1940-01-01" {
		t.Errorf("ResolveDOBDate(400101) = %q, want 1940-01-01", got)
	}
}

func TestResolveExpiryDate_NearFutureStaysInCurrentCentury(t *testing.T) {
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)
	got, err := ResolveExpiryDate("300101", ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "2030-01-01" {
		t.Errorf("ResolveExpiryDate(300101) = %q, want 2030-01-01", got)
	}
}

func TestResolveExpiryDate_WouldBePastRollsForwardACentury(t *testing.T) {
	// YY=05 in the current century (2005) would be an expiry date already
	// far in the past, which can't be right for a document being read
	// today, so it must resolve to 2105.
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)
	got, err := ResolveExpiryDate("050101", ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != "2105-01-01" {
		t.Errorf("ResolveExpiryDate(050101) = %q, want 2105-01-01", got)
	}
}

func TestResolveDOBDate_InvalidMonthErrors(t *testing.T) {
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)
	_, err := ResolveDOBDate("051301", ref)
	if err == nil {
		t.Fatal("expected error for month 13, got nil")
	}
}

func TestResolveDOBDate_MalformedInputErrors(t *testing.T) {
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)
	_, err := ResolveDOBDate("ABCDEF", ref)
	if err == nil {
		t.Fatal("expected error for non-numeric input, got nil")
	}
}
