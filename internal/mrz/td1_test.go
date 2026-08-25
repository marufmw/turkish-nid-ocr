package mrz

import (
	"strings"
	"testing"
	"time"
)

// buildSyntheticTD1 assembles a structurally valid TD1 triplet from made-up
// field values, computing every check digit (including the composite) so
// tests exercise real checksum logic without ever touching a real document.
func buildSyntheticTD1(t *testing.T) (line1, line2, line3 string) {
	t.Helper()

	docCode := "ID"
	issuingState := "TUR"
	docNumber := "A2345678<" // 9 chars
	docCheck := ComputeCheckDigit(docNumber)
	optionalData1 := padRight("10000000146", 15) // valid synthetic T.C. Kimlik No

	line1 = docCode + issuingState + docNumber + itoa(docCheck) + optionalData1
	if len(line1) != 30 {
		t.Fatalf("test setup: line1 length = %d, want 30", len(line1))
	}

	dob := "900101"
	dobCheck := ComputeCheckDigit(dob)
	sex := "M"
	expiry := "300101"
	expiryCheck := ComputeCheckDigit(expiry)
	nationality := "TUR"
	optionalData2 := padRight("", 11)

	line2 = dob + itoa(dobCheck) + sex + expiry + itoa(expiryCheck) + nationality + optionalData2 + "X" // placeholder composite
	composite := ComputeCheckDigit(line1[5:30] + line2[0:7] + line2[8:15] + line2[18:29])
	line2 = dob + itoa(dobCheck) + sex + expiry + itoa(expiryCheck) + nationality + optionalData2 + itoa(composite)
	if len(line2) != 30 {
		t.Fatalf("test setup: line2 length = %d, want 30", len(line2))
	}

	line3 = padRight("YILMAZ<<AHMET", 30)
	if len(line3) != 30 {
		t.Fatalf("test setup: line3 length = %d, want 30", len(line3))
	}
	return line1, line2, line3
}

func padRight(s string, n int) string {
	if len(s) >= n {
		return s[:n]
	}
	return s + strings.Repeat("<", n-len(s))
}

func itoa(d int) string {
	return string(rune('0' + d))
}

func TestParseTD1_AllChecksumsPassOnSyntheticData(t *testing.T) {
	line1, line2, line3 := buildSyntheticTD1(t)
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	got, err := ParseTD1(line1, line2, line3, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if !got.Checksums.DocumentNumberValid {
		t.Error("DocumentNumberValid = false, want true")
	}
	if !got.Checksums.DOBValid {
		t.Error("DOBValid = false, want true")
	}
	if !got.Checksums.ExpiryValid {
		t.Error("ExpiryValid = false, want true")
	}
	if !got.Checksums.CompositeValid {
		t.Error("CompositeValid = false, want true")
	}
	if !got.Checksums.TCKimlikValid {
		t.Error("TCKimlikValid = false, want true")
	}

	if got.MRZ.DocumentNumber != "A2345678<" {
		t.Errorf("DocumentNumber = %q, want %q", got.MRZ.DocumentNumber, "A2345678<")
	}
	if got.MRZ.Nationality != "TUR" {
		t.Errorf("Nationality = %q, want TUR", got.MRZ.Nationality)
	}
	if got.MRZ.Sex != "M" {
		t.Errorf("Sex = %q, want M", got.MRZ.Sex)
	}
	if got.MRZ.DateOfBirth != "1990-01-01" {
		t.Errorf("DateOfBirth = %q, want 1990-01-01", got.MRZ.DateOfBirth)
	}
	if got.MRZ.ExpiryDate != "2030-01-01" {
		t.Errorf("ExpiryDate = %q, want 2030-01-01", got.MRZ.ExpiryDate)
	}
	if got.MRZ.PersonalNumber != "10000000146" {
		t.Errorf("PersonalNumber = %q, want 10000000146", got.MRZ.PersonalNumber)
	}
	if got.MRZ.Surname != "YILMAZ" {
		t.Errorf("Surname = %q, want YILMAZ", got.MRZ.Surname)
	}
	if got.MRZ.GivenNames != "AHMET" {
		t.Errorf("GivenNames = %q, want AHMET", got.MRZ.GivenNames)
	}
	if len(got.Errors) != 0 {
		t.Errorf("Errors = %v, want empty", got.Errors)
	}
}

func TestParseTD1_CorruptedDocumentNumberFailsOnlyThatChecksum(t *testing.T) {
	line1, line2, line3 := buildSyntheticTD1(t)
	// Flip one character inside the document number field (index 5..13).
	corrupted := line1[:5] + "B" + line1[6:]
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	got, err := ParseTD1(corrupted, line2, line3, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.Checksums.DocumentNumberValid {
		t.Error("DocumentNumberValid = true, want false after corruption")
	}
	if !got.Checksums.DOBValid {
		t.Error("DOBValid should be unaffected by document number corruption")
	}
	found := false
	for _, e := range got.Errors {
		if e == "mrz_checksum_mismatch" {
			found = true
		}
	}
	if !found {
		t.Errorf("Errors = %v, want to contain mrz_checksum_mismatch", got.Errors)
	}
}

func TestParseTD1_WrongLineLengthProducesStructuralError(t *testing.T) {
	line1, line2, line3 := buildSyntheticTD1(t)
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	_, err := ParseTD1(line1[:29], line2, line3, ref)
	if err == nil {
		t.Fatal("expected error for short line1, got nil")
	}
}

func TestParseTD1_CompositeChecksumCoversOptionalData(t *testing.T) {
	line1, line2, line3 := buildSyntheticTD1(t)
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	// Corrupt a character inside line1's optional data 1 field (index 15..29),
	// which is covered by the composite check but not by any per-field check.
	corrupted := line1[:20] + "Z" + line1[21:]

	got, err := ParseTD1(corrupted, line2, line3, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.Checksums.DocumentNumberValid == false {
		t.Error("DocumentNumberValid should be unaffected by optional-data corruption")
	}
	if got.Checksums.CompositeValid {
		t.Error("CompositeValid = true, want false after optional-data corruption")
	}
}
