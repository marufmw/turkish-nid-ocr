// Package viz extracts the front-of-card visual inspection zone (VIZ)
// fields of a Turkish ID card by position: it finds known field labels in
// OCR word output and reads the value printed next to them (to the right on
// the same line, or on the line below), using tesseract's word bounding
// boxes rather than fixed absolute coordinates.
//
// Unlike internal/mrz, there is no checksum to validate this data against:
// correctness depends entirely on label matching and proximity heuristics.
package viz

import (
	"regexp"
	"sort"
	"strings"

	"github.com/marufmw/turkish-nid-ocr/internal/ocr"
)

// Fields holds the front-of-card values found near their labels. Field
// names mirror mrz.MRZ so the eval harness can cross-check front VIZ
// against back MRZ later.
type Fields struct {
	Surname        string
	GivenNames     string
	DocumentNumber string
	Nationality    string
	DateOfBirth    string
	Sex            string
	ExpiryDate     string
	PersonalNumber string
}

type fieldKey int

const (
	fieldSurname fieldKey = iota
	fieldGivenNames
	fieldDocumentNumber
	fieldNationality
	fieldDateOfBirth
	fieldSex
	fieldExpiryDate
	fieldPersonalNumber
)

// isLabel reports whether normalized word text w identifies field f's label.
func isLabel(f fieldKey, w string) bool {
	switch f {
	case fieldSurname:
		return w == "soyadi" || strings.Contains(w, "surname")
	case fieldGivenNames:
		return w == "adi" || strings.Contains(w, "givenname") || strings.Contains(w, "isim")
	case fieldDocumentNumber:
		return strings.Contains(w, "belgeno") || strings.Contains(w, "documentno") || strings.Contains(w, "serino")
	case fieldNationality:
		return strings.Contains(w, "uyrugu") || strings.Contains(w, "nationality")
	case fieldDateOfBirth:
		return strings.Contains(w, "dogum") || strings.Contains(w, "dateofbirth") || strings.Contains(w, "birth")
	case fieldSex:
		return strings.Contains(w, "cinsiyet") || strings.Contains(w, "gender")
	case fieldExpiryDate:
		return strings.Contains(w, "gecerlilik") || strings.Contains(w, "validuntil") || strings.Contains(w, "songe")
	case fieldPersonalNumber:
		return strings.Contains(w, "kimlikno") || strings.Contains(w, "identityno") || strings.Contains(w, "tckimlik")
	}
	return false
}

var allFields = []fieldKey{
	fieldSurname, fieldGivenNames, fieldDocumentNumber, fieldNationality,
	fieldDateOfBirth, fieldSex, fieldExpiryDate, fieldPersonalNumber,
}

func matchesAnyLabel(w string) bool {
	for _, f := range allFields {
		if isLabel(f, w) {
			return true
		}
	}
	return false
}

var nonAlnum = regexp.MustCompile(`[^a-z0-9]+`)

func normalize(s string) string {
	return nonAlnum.ReplaceAllString(strings.ToLower(s), "")
}

// row is a horizontal cluster of words sharing (approximately) the same Top.
type row struct {
	top   int
	words []ocr.Word // sorted by Left
}

const (
	rowTolerance    = 8  // pixels: words within this Top delta are the same row
	anchorTolerance = 80 // pixels: how far a below-row value's Left may drift from the label's Left
	sameRowGap      = 20 // pixels: max gap between label's right edge and its same-row value
	continuationGap = 60 // pixels: max gap between consecutive words to keep joining a value
)

func groupIntoRows(words []ocr.Word) []row {
	sorted := make([]ocr.Word, len(words))
	copy(sorted, words)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Top < sorted[j].Top })

	var rows []row
	for _, w := range sorted {
		placed := false
		for i := range rows {
			if abs(rows[i].top-w.Top) <= rowTolerance {
				rows[i].words = append(rows[i].words, w)
				placed = true
				break
			}
		}
		if !placed {
			rows = append(rows, row{top: w.Top, words: []ocr.Word{w}})
		}
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].top < rows[j].top })
	for i := range rows {
		sort.Slice(rows[i].words, func(a, b int) bool { return rows[i].words[a].Left < rows[i].words[b].Left })
	}
	return rows
}

func abs(n int) int {
	if n < 0 {
		return -n
	}
	return n
}

// labelSpan is one field's label location within a row.
type labelSpan struct {
	rowIndex int
	left     int
	right    int
}

// maxBelowSearchGap bounds how far below a label (in pixels) the value
// search will keep trying subsequent rows before giving up. Real full-page
// OCR of a busy card background produces many spurious single-word "rows"
// between a label and its actual value line, so the search cannot stop at
// the literal next row index.
const maxBelowSearchGap = 200

// maxLabelWindow bounds how many consecutive words are concatenated when
// looking for a label, since real OCR frequently splits a label like
// "Document No" into separate words rather than one merged token.
const maxLabelWindow = 4

// ExtractFields finds each known VIZ label among words and reads the value
// printed to its right (same row) or below it (nearest row with a word near
// the label's Left), returning whatever fields were found. Fields with no
// matched label are left as the empty string.
func ExtractFields(words []ocr.Word) Fields {
	rows := groupIntoRows(words)

	spans := map[fieldKey]labelSpan{}
	for ri, r := range rows {
		for _, m := range scanRowForLabels(r) {
			if _, found := spans[m.field]; found {
				continue // first occurrence wins
			}
			spans[m.field] = labelSpan{rowIndex: ri, left: m.left, right: m.right}
		}
	}

	var out Fields
	for f, span := range spans {
		value := findValueRightOfSpan(rows[span.rowIndex], span.right)
		if value == "" {
			labelTop := rows[span.rowIndex].top
			for ri := span.rowIndex + 1; ri < len(rows) && rows[ri].top-labelTop <= maxBelowSearchGap; ri++ {
				if value = findValueBelowSpan(rows[ri], span.left); value != "" {
					break
				}
			}
		}
		setField(&out, f, value)
	}
	return out
}

// scanRowForLabels makes a single left-to-right pass over r, greedily
// claiming the smallest word window that matches any field's label before
// advancing past it. Because each word index is claimed by at most one
// match, a later field's search can never grow a window across words
// already consumed by an earlier field's label (which is what let
// substring-based Contains matching pad through an entirely different
// field's label text on a shared row, e.g. "Nationality" matching through
// "...Document No Uyrugu/Nationality"). Punctuation-only words (a stray "/"
// between a Turkish and English label) are skipped as window starts, so
// they can't skew a span's left edge, but are harmlessly absorbed into a
// window's interior. A field matched more than once in the same row (a
// bilingual repeat) has its span extended rather than overwritten.
type rowMatch struct {
	field       fieldKey
	left, right int
}

func scanRowForLabels(r row) []rowMatch {
	spans := map[fieldKey]labelSpan{}
	var order []fieldKey

	i := 0
	for i < len(r.words) {
		if normalize(r.words[i].Text) == "" {
			i++
			continue
		}
		f, end, matched := smallestMatchAt(r, i)
		if !matched {
			i++
			continue
		}
		left := r.words[i].Left
		right := r.words[end].Left + r.words[end].Width
		if existing, ok := spans[f]; ok {
			if left < existing.left {
				existing.left = left
			}
			if right > existing.right {
				existing.right = right
			}
			spans[f] = existing
		} else {
			spans[f] = labelSpan{left: left, right: right}
			order = append(order, f)
		}
		i = end + 1
	}

	matches := make([]rowMatch, len(order))
	for i, f := range order {
		s := spans[f]
		matches[i] = rowMatch{field: f, left: s.left, right: s.right}
	}
	return matches
}

// smallestMatchAt tries growing a window starting at word index start (up
// to maxLabelWindow words) and returns the first field whose label matches,
// preferring the smallest window so a match is claimed as soon as it's
// complete rather than risking padding into adjacent, unrelated words.
func smallestMatchAt(r row, start int) (f fieldKey, end int, ok bool) {
	var text string
	for size := 1; size <= maxLabelWindow && start+size <= len(r.words); size++ {
		text += normalize(r.words[start+size-1].Text)
		for _, cand := range allFields {
			if isLabel(cand, text) {
				return cand, start + size - 1, true
			}
		}
	}
	return 0, 0, false
}

// findValueRightOfSpan joins the contiguous run of non-label words in r
// starting just right of rightEdge, stopping at a large gap or a word that
// itself looks like another field's label. Pure-punctuation words (a stray
// "/" separator) are skipped without counting as content or resetting the
// gap baseline, so they can't be mistaken for a value nor break the
// contiguity check between real words either side of them.
func findValueRightOfSpan(r row, rightEdge int) string {
	var parts []string
	prevRight := rightEdge
	started := false
	for _, w := range r.words {
		if w.Left+w.Width <= rightEdge {
			continue // part of the label itself or earlier content
		}
		norm := normalize(w.Text)
		if norm == "" {
			continue // stray punctuation; not a value, doesn't reset gap tracking
		}
		gap := w.Left - prevRight
		if !started {
			if gap > sameRowGap {
				break
			}
		} else if gap > continuationGap {
			break
		}
		if matchesAnyLabel(norm) {
			break
		}
		parts = append(parts, w.Text)
		prevRight = w.Left + w.Width
		started = true
	}
	return strings.Join(parts, " ")
}

// findValueBelowSpan finds the word in r closest to anchorLeft (within
// anchorTolerance) and joins the contiguous run of words starting there.
func findValueBelowSpan(r row, anchorLeft int) string {
	bestIdx := -1
	bestDist := anchorTolerance + 1
	for i, w := range r.words {
		norm := normalize(w.Text)
		if norm == "" || matchesAnyLabel(norm) {
			continue
		}
		d := abs(w.Left - anchorLeft)
		if d < bestDist {
			bestDist = d
			bestIdx = i
		}
	}
	if bestIdx == -1 {
		return ""
	}

	var parts []string
	prevRight := r.words[bestIdx].Left
	for i := bestIdx; i < len(r.words); i++ {
		w := r.words[i]
		norm := normalize(w.Text)
		if norm == "" {
			continue // stray punctuation; not a value, doesn't reset gap tracking
		}
		if matchesAnyLabel(norm) {
			break
		}
		if i > bestIdx && w.Left-prevRight > continuationGap {
			break
		}
		parts = append(parts, w.Text)
		prevRight = w.Left + w.Width
	}
	return strings.Join(parts, " ")
}

func setField(f *Fields, key fieldKey, value string) {
	switch key {
	case fieldSurname:
		f.Surname = value
	case fieldGivenNames:
		f.GivenNames = value
	case fieldDocumentNumber:
		f.DocumentNumber = value
	case fieldNationality:
		f.Nationality = value
	case fieldDateOfBirth:
		f.DateOfBirth = value
	case fieldSex:
		f.Sex = value
	case fieldExpiryDate:
		f.ExpiryDate = value
	case fieldPersonalNumber:
		f.PersonalNumber = value
	}
}
