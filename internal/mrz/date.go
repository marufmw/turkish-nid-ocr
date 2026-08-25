package mrz

import (
	"fmt"
	"strconv"
	"time"
)

// parseYYMMDD parses a raw MRZ date digit-string and resolves its two-digit
// year against ref using the supplied century-window rule, returning
// YYYY-MM-DD. rollYear decides, given the current-century year and ref,
// which century to actually use.
func parseYYMMDD(yymmdd string, ref time.Time, rollYear func(currentCenturyYear, refYear int) int) (string, error) {
	if len(yymmdd) != 6 {
		return "", fmt.Errorf("mrz: date %q must be 6 digits", yymmdd)
	}
	yy, err := strconv.Atoi(yymmdd[0:2])
	if err != nil {
		return "", fmt.Errorf("mrz: invalid year in date %q: %w", yymmdd, err)
	}
	mm, err := strconv.Atoi(yymmdd[2:4])
	if err != nil {
		return "", fmt.Errorf("mrz: invalid month in date %q: %w", yymmdd, err)
	}
	dd, err := strconv.Atoi(yymmdd[4:6])
	if err != nil {
		return "", fmt.Errorf("mrz: invalid day in date %q: %w", yymmdd, err)
	}
	if mm < 1 || mm > 12 {
		return "", fmt.Errorf("mrz: invalid month %d in date %q", mm, yymmdd)
	}
	if dd < 1 || dd > 31 {
		return "", fmt.Errorf("mrz: invalid day %d in date %q", dd, yymmdd)
	}

	century := (ref.Year() / 100) * 100
	year := rollYear(century+yy, ref.Year())

	t := time.Date(year, time.Month(mm), dd, 0, 0, 0, 0, time.UTC)
	if t.Day() != dd || int(t.Month()) != mm {
		return "", fmt.Errorf("mrz: date %q does not exist (resolved year %d)", yymmdd, year)
	}
	return t.Format("2006-01-02"), nil
}

// ResolveDOBDate resolves a raw YYMMDD date-of-birth field against ref,
// windowing the two-digit year so the result is never in the future: if the
// current-century interpretation would be later than ref, the previous
// century is used instead.
func ResolveDOBDate(yymmdd string, ref time.Time) (string, error) {
	return parseYYMMDD(yymmdd, ref, func(currentCenturyYear, refYear int) int {
		if currentCenturyYear > refYear {
			return currentCenturyYear - 100
		}
		return currentCenturyYear
	})
}

// ResolveExpiryDate resolves a raw YYMMDD expiry field against ref,
// windowing the two-digit year so the result is never in the past: if the
// current-century interpretation would be earlier than ref, the next
// century is used instead.
func ResolveExpiryDate(yymmdd string, ref time.Time) (string, error) {
	return parseYYMMDD(yymmdd, ref, func(currentCenturyYear, refYear int) int {
		if currentCenturyYear < refYear {
			return currentCenturyYear + 100
		}
		return currentCenturyYear
	})
}
