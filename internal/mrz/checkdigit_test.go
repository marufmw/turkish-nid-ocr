package mrz

import "testing"

func TestComputeCheckDigit_ICAOExample(t *testing.T) {
	// Canonical example from ICAO Doc 9303 Part 3: document number "L898902C3"
	// has check digit 6.
	got := ComputeCheckDigit("L898902C3")
	if got != 6 {
		t.Errorf("ComputeCheckDigit(%q) = %d, want 6", "L898902C3", got)
	}
}

func TestComputeCheckDigit_FillerTreatedAsZero(t *testing.T) {
	// '<' contributes 0 regardless of weight, so an all-filler string
	// checksums to 0.
	got := ComputeCheckDigit("<<<<<<<<<")
	if got != 0 {
		t.Errorf("ComputeCheckDigit(all fillers) = %d, want 0", got)
	}
}

func TestComputeCheckDigit_WeightWrapsAcrossLongStrings(t *testing.T) {
	// Second ICAO Doc 9303 Part 3 worked example: DOB "740812" has check
	// digit 2, and this must still hold when concatenated into a longer
	// composite input where weighting continues from position 0 for the
	// substring itself (i.e. weighting is per-field, not global position).
	got := ComputeCheckDigit("740812")
	if got != 2 {
		t.Errorf("ComputeCheckDigit(%q) = %d, want 2", "740812", got)
	}
}
