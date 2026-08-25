package mrz

import (
	"fmt"
	"strings"
	"time"
)

// ChecksumResult reports the pass/fail outcome of each independent
// validation signal available on a TD1 MRZ.
type ChecksumResult struct {
	DocumentNumberValid bool
	DOBValid            bool
	ExpiryValid         bool
	CompositeValid      bool
	// TCKimlikValid is only meaningful when PersonalNumber looks like a
	// T.C. Kimlik No (11 digits); it is false otherwise.
	TCKimlikValid bool
}

// AllICAOValid reports whether every ICAO 9303 checksum (excluding the
// non-ICAO T.C. Kimlik No signal) passed.
func (c ChecksumResult) AllICAOValid() bool {
	return c.DocumentNumberValid && c.DOBValid && c.ExpiryValid && c.CompositeValid
}

// ParsedTD1 is the result of parsing and validating a TD1 MRZ triplet.
type ParsedTD1 struct {
	MRZ       MRZ
	Checksums ChecksumResult
	Errors    []string
}

// ParseTD1 parses three 30-character TD1 MRZ lines, validates every ICAO
// 9303 check digit and the T.C. Kimlik No check digits, and resolves the
// two-digit dates against ref. It returns a non-nil Go error only for
// structural problems that make field extraction impossible (wrong line
// length); checksum and date failures are reported via Errors instead.
func ParseTD1(line1, line2, line3 string, ref time.Time) (*ParsedTD1, error) {
	if len(line1) != 30 || len(line2) != 30 || len(line3) != 30 {
		return nil, fmt.Errorf("mrz: %w: line lengths are %d/%d/%d, want 30/30/30",
			errLineLength, len(line1), len(line2), len(line3))
	}

	errs := []string{}

	// Line 1 fields.
	documentNumber := line1[5:14]
	documentNumberCheck := line1[14:15]
	optionalData1 := line1[15:30]

	// Line 2 fields.
	dobRaw := line2[0:6]
	dobCheck := line2[6:7]
	sex := line2[7:8]
	expiryRaw := line2[8:14]
	expiryCheck := line2[14:15]
	nationality := line2[15:18]
	compositeCheck := line2[29:30]

	// Line 3.
	surname, givenNames := splitNameField(line3)

	checksums := ChecksumResult{
		DocumentNumberValid: checkDigitMatches(documentNumber, documentNumberCheck),
		DOBValid:            checkDigitMatches(dobRaw, dobCheck),
		ExpiryValid:         checkDigitMatches(expiryRaw, expiryCheck),
		CompositeValid: checkDigitMatches(
			line1[5:30]+line2[0:7]+line2[8:15]+line2[18:29],
			compositeCheck,
		),
	}
	if !checksums.DocumentNumberValid || !checksums.DOBValid ||
		!checksums.ExpiryValid || !checksums.CompositeValid {
		errs = append(errs, ErrMRZChecksumMismatch)
	}

	personalNumber := strings.TrimRight(optionalData1, "<")
	if len(personalNumber) == 11 {
		checksums.TCKimlikValid = ValidateTCKimlik(personalNumber)
	}

	dob, dobErr := ResolveDOBDate(dobRaw, ref)
	if dobErr != nil {
		errs = append(errs, ErrMRZLineLengthInvalid)
		dob = ""
	}
	expiry, expiryErr := ResolveExpiryDate(expiryRaw, ref)
	if expiryErr != nil {
		errs = append(errs, ErrMRZLineLengthInvalid)
		expiry = ""
	}

	mrz := MRZ{
		DocumentNumber: documentNumber,
		Surname:        surname,
		GivenNames:     givenNames,
		Nationality:    nationality,
		DateOfBirth:    dob,
		Sex:            sex,
		ExpiryDate:     expiry,
		PersonalNumber: personalNumber,
		ChecksumValid:  checksums.AllICAOValid(),
	}

	return &ParsedTD1{MRZ: mrz, Checksums: checksums, Errors: errs}, nil
}

var errLineLength = fmt.Errorf("%s", ErrMRZLineLengthInvalid)

func checkDigitMatches(field, checkChar string) bool {
	if len(checkChar) != 1 {
		return false
	}
	want := ComputeCheckDigit(field)
	if checkChar[0] < '0' || checkChar[0] > '9' {
		return false
	}
	return int(checkChar[0]-'0') == want
}

// splitNameField splits a TD1 line 3 name field ("SURNAME<<GIVEN<NAMES...")
// into surname and given-names, stripping filler and collapsing the given
// names' internal separators into spaces.
func splitNameField(line3 string) (surname, givenNames string) {
	parts := strings.SplitN(line3, "<<", 2)
	surname = strings.TrimRight(parts[0], "<")
	if len(parts) == 2 {
		rest := strings.TrimRight(parts[1], "<")
		givenNames = strings.ReplaceAll(rest, "<", " ")
	}
	return surname, givenNames
}
