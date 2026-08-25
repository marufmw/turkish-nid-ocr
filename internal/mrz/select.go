package mrz

import "strings"

// mrzLineLen is the fixed line length of a TD1 MRZ line.
const mrzLineLen = 30

// minMRZLineLen and maxMRZLineLen bound how close a cleaned candidate line
// must be to mrzLineLen to be considered MRZ-shaped, before it is padded or
// truncated to the exact length. The lower bound is wide because real OCR
// on genuine card photos has been observed dropping several characters
// from one line (trailing "<" filler characters in particular are thin/
// faint and prone to being lost entirely) while the other two lines in the
// same read come back exactly 30 — an overly tight tolerance rejects that
// line as "not MRZ-shaped" and degrades a real 2-of-3 partial read into a
// false "no MRZ found" instead of a padded, flagged-as-adjusted candidate.
const (
	minMRZLineLen = mrzLineLen - 8
	maxMRZLineLen = mrzLineLen + 3
)

// SelectMRZLines picks the three most likely TD1 MRZ lines out of a raw OCR
// text block, cleaning each candidate (uppercasing, stripping whitespace and
// any character outside the MRZ alphabet) and padding/truncating it to
// exactly 30 characters. It is a heuristic for candidate selection, not
// correction: callers still validate checksums on the result.
//
// adjusted[i] reports whether lines[i]'s cleaned text was not already
// exactly 30 characters and had to be padded or truncated. This matters
// beyond the checksum result: a dropped or merged character mid-line (a
// common real OCR failure) shifts every fixed-offset field after it, so a
// padded line's individual field values can be silently wrong even when
// only one field's checksum happens to catch it. Callers should treat any
// adjusted line's fields as unreliable, not just checksum-invalid.
//
// It returns ok=false if fewer than three lines are MRZ-shaped.
func SelectMRZLines(rawLines []string) (lines [3]string, adjusted [3]bool, ok bool) {
	type candidate struct {
		text     string
		adjusted bool
	}
	var candidates []candidate
	for _, raw := range rawLines {
		cleaned := cleanMRZLine(raw)
		if len(cleaned) >= minMRZLineLen && len(cleaned) <= maxMRZLineLen {
			candidates = append(candidates, candidate{
				text:     padOrTruncate(cleaned, mrzLineLen),
				adjusted: len(cleaned) != mrzLineLen,
			})
		}
	}

	if len(candidates) < 3 {
		return lines, adjusted, false
	}
	for i, c := range candidates[len(candidates)-3:] {
		lines[i] = c.text
		adjusted[i] = c.adjusted
	}
	return lines, adjusted, true
}

func cleanMRZLine(s string) string {
	var b strings.Builder
	for _, r := range strings.ToUpper(s) {
		switch {
		case r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '<':
			b.WriteRune(r)
		}
	}
	return b.String()
}

func padOrTruncate(s string, n int) string {
	if len(s) >= n {
		return s[:n]
	}
	return s + strings.Repeat("<", n-len(s))
}
