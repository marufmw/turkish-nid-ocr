// Package mrz implements pure, dependency-free parsing and validation of
// ICAO 9303 TD1 (ID-1 card) machine readable zones.
package mrz

var checkDigitWeights = [3]int{7, 3, 1}

// charValue maps an MRZ character to its numeric value per ICAO 9303 Part 3
// Appendix A: '0'-'9' -> 0-9, 'A'-'Z' -> 10-35, '<' -> 0.
func charValue(c byte) int {
	switch {
	case c >= '0' && c <= '9':
		return int(c - '0')
	case c >= 'A' && c <= 'Z':
		return int(c-'A') + 10
	case c == '<':
		return 0
	default:
		return 0
	}
}

// ComputeCheckDigit computes the ICAO 9303 check digit for s using the
// repeating 7-3-1 weighting.
func ComputeCheckDigit(s string) int {
	sum := 0
	for i := 0; i < len(s); i++ {
		sum += charValue(s[i]) * checkDigitWeights[i%3]
	}
	return sum % 10
}
