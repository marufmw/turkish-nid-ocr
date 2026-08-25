package mrz

// ValidateTCKimlik reports whether s is a valid 11-digit T.C. Kimlik No,
// checked against the official digit algorithm:
//
//	d10 = ((d1+d3+d5+d7+d9)*7 - (d2+d4+d6+d8)) mod 10
//	d11 = (d1+...+d10) mod 10
//
// This is independent of the ICAO 7-3-1 check digits and serves as a
// separate confirmation that OCR of the personal number field was clean.
func ValidateTCKimlik(s string) bool {
	if len(s) != 11 {
		return false
	}
	var d [11]int
	for i := 0; i < 11; i++ {
		c := s[i]
		if c < '0' || c > '9' {
			return false
		}
		d[i] = int(c - '0')
	}
	if d[0] == 0 {
		return false
	}

	oddSum := d[0] + d[2] + d[4] + d[6] + d[8]
	evenSum := d[1] + d[3] + d[5] + d[7]
	d10 := (oddSum*7 - evenSum) % 10
	if d10 < 0 {
		d10 += 10
	}
	if d10 != d[9] {
		return false
	}

	sum := 0
	for i := 0; i < 10; i++ {
		sum += d[i]
	}
	d11 := sum % 10
	return d11 == d[10]
}
