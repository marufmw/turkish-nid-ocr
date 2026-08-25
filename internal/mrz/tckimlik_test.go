package mrz

import "testing"

func TestValidateTCKimlik_KnownValidNumber(t *testing.T) {
	// Widely-used publicly known valid test T.C. Kimlik No.
	if !ValidateTCKimlik("10000000146") {
		t.Error("ValidateTCKimlik(10000000146) = false, want true")
	}
}

func TestValidateTCKimlik_CorruptedDigitFails(t *testing.T) {
	if ValidateTCKimlik("10000000147") {
		t.Error("ValidateTCKimlik(10000000147) = true, want false")
	}
}

func TestValidateTCKimlik_WrongLengthFails(t *testing.T) {
	if ValidateTCKimlik("1000000014") {
		t.Error("ValidateTCKimlik(10 digits) = true, want false")
	}
}

func TestValidateTCKimlik_LeadingZeroFails(t *testing.T) {
	if ValidateTCKimlik("01234567890") {
		t.Error("ValidateTCKimlik(leading zero) = true, want false")
	}
}

func TestValidateTCKimlik_NonDigitFails(t *testing.T) {
	if ValidateTCKimlik("1000000014A") {
		t.Error("ValidateTCKimlik(non-digit) = true, want false")
	}
}
