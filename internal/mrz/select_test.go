package mrz

import "testing"

func TestSelectMRZLines_PicksLastThreeMRZShapedLines(t *testing.T) {
	raw := []string{
		"REPUBLIC OF TURKIYE",
		"IDENTITY CARD",
		"ID TURA23456789<10000000146<<<<",
		"9001017M3001019TUR<<<<<<<<<<<9",
		"YILMAZ<<AHMET<<<<<<<<<<<<<<<<<",
	}
	got, adjusted, ok := SelectMRZLines(raw)
	if !ok {
		t.Fatal("SelectMRZLines returned ok=false, want true")
	}
	want := [3]string{
		"IDTURA23456789<10000000146<<<<",
		"9001017M3001019TUR<<<<<<<<<<<9",
		"YILMAZ<<AHMET<<<<<<<<<<<<<<<<<",
	}
	if got != want {
		t.Errorf("SelectMRZLines = %#v, want %#v", got, want)
	}
	// All three lines here clean to exactly 30 already; none should be
	// flagged as needing length adjustment.
	if adjusted != [3]bool{false, false, false} {
		t.Errorf("adjusted = %v, want all false", adjusted)
	}
}

func TestSelectMRZLines_FewerThanThreeCandidatesFails(t *testing.T) {
	raw := []string{
		"REPUBLIC OF TURKIYE",
		"YILMAZ<<AHMET<<<<<<<<<<<<<<<<<",
	}
	_, _, ok := SelectMRZLines(raw)
	if ok {
		t.Error("SelectMRZLines returned ok=true with only one MRZ-shaped line, want false")
	}
}

func TestSelectMRZLines_FlagsShortLineFromDroppedCharacters(t *testing.T) {
	// Reproduces a real observed OCR failure: line 2 came back 28 characters
	// instead of 30 (a character was dropped/merged around the expiry check
	// digit), so every fixed-offset field after that point reads from the
	// wrong position once padded. Silently padding it must not look the same
	// as a clean 30-character read.
	raw := []string{
		"IDTURA23456789<10000000146<<<<",
		"6409191M241013TUR12345678901", // 29 chars, one short
		"YILMAZ<<AHMET<<<<<<<<<<<<<<<<<",
	}
	got, adjusted, ok := SelectMRZLines(raw)
	if !ok {
		t.Fatal("SelectMRZLines returned ok=false, want true")
	}
	if len(got[1]) != 30 {
		t.Errorf("line 2 length = %d, want padded to 30", len(got[1]))
	}
	if !adjusted[1] {
		t.Error("adjusted[1] = false, want true for a line that needed padding")
	}
	if adjusted[0] || adjusted[2] {
		t.Errorf("adjusted = %v, want only index 1 flagged", adjusted)
	}
}

func TestSelectMRZLines_AcceptsRealWorldSeverelyShortLine(t *testing.T) {
	// Reproduces an actual observed OCR read: line 1 came back only 26
	// characters (11 chars short of 30) because tesseract dropped several
	// trailing "<" filler characters, which are thin/faint and prone to
	// being lost. This is more severe than the earlier one-character-short
	// case and must still be accepted as a candidate (and flagged
	// adjusted), not rejected outright — otherwise a real 2-of-3-lines-only
	// result silently degrades to "MRZ not found".
	raw := []string{
		"IDTURMOOA5S9153<<<<<<<<<<<", // 26 chars
		"6409191M241013TUR12345678901",
		"KARACAMOGLU<K<OMER<<SELIM<<<<",
	}
	got, adjusted, ok := SelectMRZLines(raw)
	if !ok {
		t.Fatal("SelectMRZLines returned ok=false, want true (all 3 lines should still qualify as candidates)")
	}
	if len(got[0]) != 30 {
		t.Errorf("line 1 length = %d, want padded to 30", len(got[0]))
	}
	if !adjusted[0] {
		t.Error("adjusted[0] = false, want true for a severely short line")
	}
}

func TestSelectMRZLines_NormalizesLowercaseAndInternalSpaces(t *testing.T) {
	raw := []string{
		"id tur a23456789 <10000000146<<<<",
		"900101 7m3001019tur<<<<<<<<<<<9",
		"yilmaz<<ahmet<<<<<<<<<<<<<<<<<",
	}
	got, _, ok := SelectMRZLines(raw)
	if !ok {
		t.Fatal("SelectMRZLines returned ok=false, want true")
	}
	for _, line := range got {
		if len(line) != 30 {
			t.Errorf("line %q has length %d, want 30", line, len(line))
		}
		for _, c := range line {
			if !(c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '<') {
				t.Errorf("line %q contains non-MRZ character %q", line, c)
			}
		}
	}
}
