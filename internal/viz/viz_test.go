package viz

import (
	"strings"
	"testing"

	"github.com/marufmw/turkish-nid-ocr/internal/ocr"
)

func TestExtractFields_FindsValueBelowLabel(t *testing.T) {
	words := []ocr.Word{
		{Text: "Soyadi", Left: 10, Top: 100, Width: 50, Height: 15},
		{Text: "/", Left: 62, Top: 100, Width: 5, Height: 15},
		{Text: "Surname", Left: 70, Top: 100, Width: 60, Height: 15},
		{Text: "KARACAMOGLU", Left: 10, Top: 120, Width: 150, Height: 20},
	}
	got := ExtractFields(words)
	if got.Surname != "KARACAMOGLU" {
		t.Errorf("Surname = %q, want KARACAMOGLU", got.Surname)
	}
}

func TestExtractFields_FindsValueRightOfLabel(t *testing.T) {
	words := []ocr.Word{
		{Text: "Uyrugu/Nationality", Left: 10, Top: 200, Width: 140, Height: 15},
		{Text: "TUR", Left: 160, Top: 200, Width: 40, Height: 15},
	}
	got := ExtractFields(words)
	if got.Nationality != "TUR" {
		t.Errorf("Nationality = %q, want TUR", got.Nationality)
	}
}

func TestExtractFields_IgnoresUnrelatedFarAwayWords(t *testing.T) {
	words := []ocr.Word{
		{Text: "Soyadi", Left: 10, Top: 100, Width: 50, Height: 15},
		{Text: "KARACAMOGLU", Left: 10, Top: 120, Width: 150, Height: 20},
		// Far below, should not be picked up as the surname value.
		{Text: "UNRELATED", Left: 10, Top: 500, Width: 100, Height: 20},
	}
	got := ExtractFields(words)
	if got.Surname != "KARACAMOGLU" {
		t.Errorf("Surname = %q, want KARACAMOGLU", got.Surname)
	}
}

func TestExtractFields_MatchesLabelSplitAcrossMultipleWords(t *testing.T) {
	// Real tesseract output splits "Document No" into two separate words
	// rather than one merged token; the label match must span both.
	words := []ocr.Word{
		{Text: "Document", Left: 10, Top: 100, Width: 70, Height: 15},
		{Text: "No", Left: 85, Top: 100, Width: 20, Height: 15},
		{Text: "MO00A59153", Left: 10, Top: 120, Width: 100, Height: 20},
	}
	got := ExtractFields(words)
	if got.DocumentNumber != "MO00A59153" {
		t.Errorf("DocumentNumber = %q, want MO00A59153", got.DocumentNumber)
	}
}

func TestExtractFields_SkipsNoiseRowsBetweenLabelAndValue(t *testing.T) {
	// Real full-page OCR of a busy card background produces tiny spurious
	// word detections at Top values between the real label and value
	// lines; the value search must look past those, not just the literal
	// next row.
	words := []ocr.Word{
		{Text: "Soyadi", Left: 10, Top: 100, Width: 50, Height: 15},
		{Text: "~", Left: 300, Top: 108, Width: 4, Height: 4}, // noise row, far Left
		{Text: ".", Left: 5, Top: 112, Width: 2, Height: 2},   // noise row, near Left
		{Text: "KARACAMOGLU", Left: 10, Top: 120, Width: 150, Height: 20},
	}
	got := ExtractFields(words)
	if got.Surname != "KARACAMOGLU" {
		t.Errorf("Surname = %q, want KARACAMOGLU", got.Surname)
	}
}

func TestExtractFields_SkipsMultipleNoiseRowsFarFromLabelColumn(t *testing.T) {
	// A noise row directly below the label, but at an unrelated Left
	// position, must not make the search give up before reaching the real
	// value row further down.
	words := []ocr.Word{
		{Text: "Soyadi", Left: 10, Top: 100, Width: 50, Height: 15},
		{Text: "XYZ", Left: 500, Top: 115, Width: 20, Height: 10}, // noise, wrong column
		{Text: "KARACAMOGLU", Left: 10, Top: 130, Width: 150, Height: 20},
	}
	got := ExtractFields(words)
	if got.Surname != "KARACAMOGLU" {
		t.Errorf("Surname = %q, want KARACAMOGLU", got.Surname)
	}
}

func TestExtractFields_DoesNotBleedAcrossAdjacentLabelsOnSameRow(t *testing.T) {
	// Reproduces the exact real-world layout (coordinates from an actual TR
	// ID front photo) where "Seri No / Document No" and "Uyrugu/Nationality"
	// land in the same OCR row: a substring-matching window must not pad
	// across "Document No" while searching for the Nationality label.
	words := []ocr.Word{
		{Text: "Seri", Left: 453, Top: 554, Width: 39, Height: 20},
		{Text: "No", Left: 501, Top: 555, Width: 27, Height: 27},
		{Text: "/", Left: 536, Top: 557, Width: 7, Height: 18},
		{Text: "Document", Left: 552, Top: 556, Width: 104, Height: 20},
		{Text: "No", Left: 664, Top: 557, Width: 28, Height: 19},
		{Text: "Uyrugu/Nationality", Left: 807, Top: 561, Width: 189, Height: 24},
		{Text: "MO0A59151", Left: 455, Top: 564, Width: 204, Height: 68},
		{Text: "T.C./TUR", Left: 805, Top: 591, Width: 163, Height: 38},
	}
	got := ExtractFields(words)
	if got.DocumentNumber != "MO0A59151" {
		t.Errorf("DocumentNumber = %q, want MO0A59151", got.DocumentNumber)
	}
	if got.Nationality != "T.C./TUR" {
		t.Errorf("Nationality = %q, want T.C./TUR", got.Nationality)
	}
}

func TestExtractFields_LeadingPunctuationDoesNotSkewLabelAnchor(t *testing.T) {
	// A stray "/" word immediately before a label (real OCR noise) must not
	// become the left edge of the label's span, or the below-row anchor
	// search drifts toward the wrong column.
	words := []ocr.Word{
		{Text: "/", Left: 601, Top: 471, Width: 8, Height: 18},
		{Text: "Cinsiyet", Left: 809, Top: 473, Width: 175, Height: 23},
		{Text: "Gender", Left: 908, Top: 473, Width: 76, Height: 23},
		{Text: "E/M", Left: 810, Top: 503, Width: 65, Height: 37},
	}
	got := ExtractFields(words)
	if got.Sex != "E/M" {
		t.Errorf("Sex = %q, want E/M", got.Sex)
	}
}

func TestExtractFields_StrayPunctuationNotTreatedAsValue(t *testing.T) {
	// A "/" separator sitting between a label and an unmatched label
	// fragment (e.g. a typo-corrupted "Surname" the matcher can't
	// recognize) must not itself be picked up as if it were the value.
	words := []ocr.Word{
		{Text: "Soyadi", Left: 458, Top: 277, Width: 66, Height: 23},
		{Text: "/", Left: 532, Top: 280, Width: 8, Height: 19},
		{Text: "Sumame", Left: 549, Top: 278, Width: 91, Height: 21},
	}
	got := ExtractFields(words)
	if strings.Contains(got.Surname, "/") {
		t.Errorf("Surname = %q, should not contain a stray punctuation character", got.Surname)
	}
}

func TestExtractFields_MissingLabelLeavesFieldEmpty(t *testing.T) {
	words := []ocr.Word{
		{Text: "SomethingElse", Left: 10, Top: 100, Width: 80, Height: 15},
	}
	got := ExtractFields(words)
	if got.Surname != "" {
		t.Errorf("Surname = %q, want empty", got.Surname)
	}
}

func TestExtractFields_AllFrontFieldsFromRealisticLayout(t *testing.T) {
	// Loosely modeled on the actual TR ID front layout.
	words := []ocr.Word{
		{Text: "Soyadi/Surname", Left: 10, Top: 100, Width: 120, Height: 15},
		{Text: "KARACAMOGLU", Left: 10, Top: 120, Width: 150, Height: 20},

		{Text: "Adi/GivenName(s)", Left: 10, Top: 150, Width: 130, Height: 15},
		{Text: "OMER", Left: 10, Top: 170, Width: 60, Height: 20},
		{Text: "SELIM", Left: 75, Top: 170, Width: 60, Height: 20},

		{Text: "DogumTarihi/DateOfBirth", Left: 10, Top: 200, Width: 180, Height: 15},
		{Text: "Cinsiyet/Gender", Left: 250, Top: 200, Width: 120, Height: 15},
		{Text: "19.09.1964", Left: 10, Top: 220, Width: 90, Height: 20},
		{Text: "E/M", Left: 250, Top: 220, Width: 30, Height: 20},

		{Text: "BelgeNo/DocumentNo", Left: 10, Top: 250, Width: 150, Height: 15},
		{Text: "Uyrugu/Nationality", Left: 250, Top: 250, Width: 140, Height: 15},
		{Text: "MO00A59153", Left: 10, Top: 270, Width: 100, Height: 20},
		{Text: "T.C./TUR", Left: 250, Top: 270, Width: 70, Height: 20},

		{Text: "SonGecerlilik/ValidUntil", Left: 10, Top: 300, Width: 180, Height: 15},
		{Text: "13.10.2024", Left: 10, Top: 320, Width: 90, Height: 20},

		{Text: "TCKimlikNo/IdentityNo", Left: 10, Top: 350, Width: 170, Height: 15},
		{Text: "10000000146", Left: 10, Top: 370, Width: 110, Height: 20},
	}

	got := ExtractFields(words)
	if got.Surname != "KARACAMOGLU" {
		t.Errorf("Surname = %q, want KARACAMOGLU", got.Surname)
	}
	if got.GivenNames != "OMER SELIM" {
		t.Errorf("GivenNames = %q, want OMER SELIM", got.GivenNames)
	}
	if got.DateOfBirth != "19.09.1964" {
		t.Errorf("DateOfBirth = %q, want 19.09.1964", got.DateOfBirth)
	}
	if got.Sex != "E/M" {
		t.Errorf("Sex = %q, want E/M", got.Sex)
	}
	if got.DocumentNumber != "MO00A59153" {
		t.Errorf("DocumentNumber = %q, want MO00A59153", got.DocumentNumber)
	}
	if got.Nationality != "T.C./TUR" {
		t.Errorf("Nationality = %q, want T.C./TUR", got.Nationality)
	}
	if got.ExpiryDate != "13.10.2024" {
		t.Errorf("ExpiryDate = %q, want 13.10.2024", got.ExpiryDate)
	}
	if got.PersonalNumber != "10000000146" {
		t.Errorf("PersonalNumber = %q, want 10000000146", got.PersonalNumber)
	}
}
