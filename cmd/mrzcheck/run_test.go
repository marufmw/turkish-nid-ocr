package main

import (
	"context"
	"errors"
	"image"
	"image/color"
	"strings"
	"testing"
	"time"

	"github.com/marufmw/turkish-nid-ocr/internal/mrz"
	"github.com/marufmw/turkish-nid-ocr/internal/ocr"
	"github.com/marufmw/turkish-nid-ocr/internal/preprocess"
)

var errEngineBoom = errors.New("engine boom")

// fakeEngine is a stand-in ocr.Engine returning canned lines, so runCheck
// can be tested without shelling out to tesseract. If sawImage is non-nil,
// the image passed to Recognize is stored there for the test to inspect.
type fakeEngine struct {
	lines    []ocr.Line
	err      error
	sawImage *image.Image
}

func (f fakeEngine) Recognize(ctx context.Context, img image.Image) (ocr.RawResult, error) {
	if f.sawImage != nil {
		*f.sawImage = img
	}
	if f.err != nil {
		return ocr.RawResult{}, f.err
	}
	return ocr.RawResult{
		Lines:      f.lines,
		EngineMeta: map[string]string{"engine": "fake"},
	}, nil
}

func (f fakeEngine) Name() string { return "fake" }

// taggingStage is a preprocess.Stage test double that returns a distinct
// sentinel image (or a canned error) instead of doing real image work.
type taggingStage struct {
	out image.Image
	err error
}

func (s taggingStage) Name() string { return "tagging" }
func (s taggingStage) Apply(image.Image) (image.Image, error) {
	if s.err != nil {
		return nil, s.err
	}
	return s.out, nil
}

func syntheticMRZLines(t *testing.T) []string {
	t.Helper()
	docNumber := "A2345678<"
	docCheck := mrz.ComputeCheckDigit(docNumber)
	optionalData1 := "10000000146<<<<"
	line1 := "IDTUR" + docNumber + itoa(docCheck) + optionalData1

	dob := "900101"
	dobCheck := mrz.ComputeCheckDigit(dob)
	expiry := "300101"
	expiryCheck := mrz.ComputeCheckDigit(expiry)
	nationality := "TUR"
	optionalData2 := strings.Repeat("<", 11)
	composite := mrz.ComputeCheckDigit(line1[5:30] + dob + itoa(dobCheck) + expiry + itoa(expiryCheck) + optionalData2)
	line2 := dob + itoa(dobCheck) + "M" + expiry + itoa(expiryCheck) + nationality + optionalData2 + itoa(composite)

	line3 := "YILMAZ<<AHMET" + strings.Repeat("<", 30-len("YILMAZ<<AHMET"))

	return []string{line1, line2, line3}
}

func itoa(d int) string { return string(rune('0' + d)) }

// bandWithThreeLinesForTest builds a synthetic already-cropped MRZ band
// image with three text-like lines separated by blank gaps, real enough
// for preprocess.SplitLines to genuinely split into three pieces (this
// calls the real SplitLines implementation, not a mock, so the shape of
// the input matters).
func bandWithThreeLinesForTest(t *testing.T) *image.Gray {
	t.Helper()
	img := image.NewGray(image.Rect(0, 0, 200, 120))
	for y := 0; y < 120; y++ {
		for x := 0; x < 200; x++ {
			img.SetGray(x, y, color.Gray{Y: 255})
		}
	}
	for _, band := range [][2]int{{10, 30}, {45, 65}, {80, 100}} {
		for y := band[0]; y < band[1]; y++ {
			for x := 10; x < 190; x++ {
				if x%3 != 0 {
					img.SetGray(x, y, color.Gray{Y: 0})
				}
			}
		}
	}
	return img
}

func TestRunCheck_ValidMRZProducesParsedResult(t *testing.T) {
	lines := syntheticMRZLines(t)
	engine := fakeEngine{lines: []ocr.Line{
		{Text: "REPUBLIC OF TURKIYE", Confidence: 0.9},
		{Text: lines[0], Confidence: 0.9},
		{Text: lines[1], Confidence: 0.9},
		{Text: lines[2], Confidence: 0.9},
	}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	got, err := runCheck(context.Background(), engine, engine, nil, nil, nil, nil, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.NoLines {
		t.Fatal("NoLines = true, want false")
	}
	if got.Parsed == nil {
		t.Fatal("Parsed is nil, want non-nil")
	}
	if !got.Parsed.Checksums.AllICAOValid() {
		t.Error("AllICAOValid() = false, want true")
	}
}

func TestRunCheck_TooFewCandidateLinesSetsNoLines(t *testing.T) {
	engine := fakeEngine{lines: []ocr.Line{
		{Text: "REPUBLIC OF TURKIYE", Confidence: 0.9},
	}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	got, err := runCheck(context.Background(), engine, engine, nil, nil, nil, nil, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !got.NoLines {
		t.Error("NoLines = false, want true")
	}
	if got.Parsed != nil {
		t.Error("Parsed is non-nil, want nil")
	}
}

func TestRunCheck_EngineErrorPropagates(t *testing.T) {
	engine := fakeEngine{err: errEngineBoom}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	_, err := runCheck(context.Background(), engine, engine, nil, nil, nil, nil, ref)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
}

func TestFormatReport_HidesFieldValuesByDefault(t *testing.T) {
	lines := syntheticMRZLines(t)
	engine := fakeEngine{lines: []ocr.Line{
		{Text: lines[0]}, {Text: lines[1]}, {Text: lines[2]},
	}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)
	res, err := runCheck(context.Background(), engine, engine, nil, nil, nil, nil, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	report := formatReport(res, false)
	if strings.Contains(report, "YILMAZ") {
		t.Errorf("report contains surname value with printPII=false:\n%s", report)
	}
	if !strings.Contains(report, "all_icao_valid: true") {
		t.Errorf("report missing all_icao_valid: true:\n%s", report)
	}
}

func TestFormatReport_ShowsFieldValuesWhenRequested(t *testing.T) {
	lines := syntheticMRZLines(t)
	engine := fakeEngine{lines: []ocr.Line{
		{Text: lines[0]}, {Text: lines[1]}, {Text: lines[2]},
	}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)
	res, err := runCheck(context.Background(), engine, engine, nil, nil, nil, nil, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	report := formatReport(res, true)
	if !strings.Contains(report, "YILMAZ") {
		t.Errorf("report missing surname value with printPII=true:\n%s", report)
	}
}

// countingLineEngine is an ocr.Engine test double that returns a canned
// single-line result per call and records how many times it was invoked
// and with what image bounds, so per-line OCR mode can be verified without
// needing real image content each call produces distinguishable text for.
type countingLineEngine struct {
	texts []string // one text per call, in call order
	calls *int
	seen  *[]image.Rectangle
}

func (e countingLineEngine) Recognize(ctx context.Context, img image.Image) (ocr.RawResult, error) {
	i := *e.calls
	*e.calls++
	*e.seen = append(*e.seen, img.Bounds())
	if i >= len(e.texts) {
		return ocr.RawResult{}, errEngineBoom
	}
	return ocr.RawResult{Lines: []ocr.Line{{Text: e.texts[i]}}}, nil
}

func (e countingLineEngine) Name() string { return "counting-line" }

func TestRunCheck_UsesPerLineEngineWhenBandSplitsIntoThreeLines(t *testing.T) {
	band := bandWithThreeLinesForTest(t)
	pipeline := preprocess.Pipeline{taggingStage{out: band}}

	lines := syntheticMRZLines(t)
	calls := 0
	var seen []image.Rectangle
	lineEngine := countingLineEngine{texts: lines, calls: &calls, seen: &seen}
	vizEngine := fakeEngine{}
	// mrzEngine (whole-block fallback) must NOT be used when per-line mode
	// succeeds; give it something that would fail parsing if it were used,
	// so the test fails loudly if the fallback path runs instead.
	mrzEngine := fakeEngine{lines: []ocr.Line{{Text: "FALLBACK SHOULD NOT RUN"}}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	got, err := runCheck(context.Background(), mrzEngine, vizEngine, lineEngine, pipeline, nil, nil, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if calls != 3 {
		t.Fatalf("lineEngine called %d times, want 3", calls)
	}
	if got.Parsed == nil {
		t.Fatal("Parsed is nil, want non-nil (per-line OCR should have produced 3 valid MRZ lines)")
	}
	if !got.Parsed.Checksums.AllICAOValid() {
		t.Error("AllICAOValid() = false, want true using the clean synthetic per-line texts")
	}
}

func TestRunCheck_AppliesMRZPipelineBeforeMRZEngine(t *testing.T) {
	var seen image.Image
	mrzEngine := fakeEngine{sawImage: &seen, lines: []ocr.Line{{Text: "REPUBLIC"}}}
	vizEngine := fakeEngine{}
	cropped := image.NewGray(image.Rect(0, 0, 1, 1))
	pipeline := preprocess.Pipeline{taggingStage{out: cropped}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	_, err := runCheck(context.Background(), mrzEngine, vizEngine, nil, pipeline, nil, nil, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if seen != image.Image(cropped) {
		t.Errorf("mrzEngine saw %v, want the pipeline's cropped output", seen)
	}
}

func TestRunCheck_FallsBackToOriginalImageWhenPipelineFails(t *testing.T) {
	var seen image.Image
	original := image.NewGray(image.Rect(0, 0, 2, 2))
	mrzEngine := fakeEngine{sawImage: &seen, lines: []ocr.Line{{Text: "REPUBLIC"}}}
	vizEngine := fakeEngine{}
	pipeline := preprocess.Pipeline{taggingStage{err: preprocess.ErrBandNotFound}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	_, err := runCheck(context.Background(), mrzEngine, vizEngine, nil, pipeline, nil, original, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if seen != image.Image(original) {
		t.Errorf("mrzEngine saw %v, want fallback to the original image when preprocessing fails", seen)
	}
}

func TestRunCheck_FlagsFieldsAsUnreliableWhenALineNeededPadding(t *testing.T) {
	// Reproduces the real dropped-character failure: line 2 comes back one
	// character short, so it gets padded to 30 and every field after the
	// drop point reads from the wrong position (nationality "UR1" instead
	// of "TUR"). The tool must surface that the line was adjusted rather
	// than presenting those fields as if they were a clean read.
	lines := syntheticMRZLines(t)
	shortLine2 := lines[1][:len(lines[1])-1] // drop the last character
	engine := fakeEngine{lines: []ocr.Line{
		{Text: lines[0]}, {Text: shortLine2}, {Text: lines[2]},
	}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	got, err := runCheck(context.Background(), engine, engine, nil, nil, nil, nil, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.Parsed == nil {
		t.Fatal("Parsed is nil, want non-nil")
	}
	found := false
	for _, e := range got.Parsed.Errors {
		if e == mrz.ErrMRZLineLengthInvalid {
			found = true
		}
	}
	if !found {
		t.Errorf("Errors = %v, want to contain %q for a padded/adjusted line", got.Parsed.Errors, mrz.ErrMRZLineLengthInvalid)
	}
}

func TestRunCheck_UsesSeparateEnginesForMRZAndVIZ(t *testing.T) {
	// A whitelisted MRZ engine strips label text like "Soyadi/Surname" down
	// to only A-Z0-9<, so VIZ extraction must run against a *different*,
	// unrestricted engine rather than reusing the MRZ engine's output.
	mrzEngine := fakeEngine{lines: []ocr.Line{
		{Text: "SOYADISURNAME"}, // whitelist-mangled, no usable label
	}}
	vizEngine := fakeEngine{lines: []ocr.Line{
		{Text: "Soyadi/Surname", Words: []ocr.Word{
			{Text: "Soyadi/Surname", Left: 10, Top: 100, Width: 120, Height: 15},
		}},
		{Text: "KARACAMOGLU", Words: []ocr.Word{
			{Text: "KARACAMOGLU", Left: 10, Top: 120, Width: 150, Height: 20},
		}},
	}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	got, err := runCheck(context.Background(), mrzEngine, vizEngine, nil, nil, nil, nil, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.VIZ.Surname != "KARACAMOGLU" {
		t.Errorf("VIZ.Surname = %q, want KARACAMOGLU (from vizEngine, not mrzEngine)", got.VIZ.Surname)
	}
}

func TestRunCheck_ExtractsVIZFieldsFromWords(t *testing.T) {
	engine := fakeEngine{lines: []ocr.Line{
		{Text: "Soyadi/Surname", Words: []ocr.Word{
			{Text: "Soyadi/Surname", Left: 10, Top: 100, Width: 120, Height: 15},
		}},
		{Text: "KARACAMOGLU", Words: []ocr.Word{
			{Text: "KARACAMOGLU", Left: 10, Top: 120, Width: 150, Height: 20},
		}},
	}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)

	got, err := runCheck(context.Background(), engine, engine, nil, nil, nil, nil, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.VIZ.Surname != "KARACAMOGLU" {
		t.Errorf("VIZ.Surname = %q, want KARACAMOGLU", got.VIZ.Surname)
	}
}

func TestFormatReport_ShowsVIZFieldsWhenRequested(t *testing.T) {
	engine := fakeEngine{lines: []ocr.Line{
		{Text: "Soyadi/Surname", Words: []ocr.Word{
			{Text: "Soyadi/Surname", Left: 10, Top: 100, Width: 120, Height: 15},
		}},
		{Text: "KARACAMOGLU", Words: []ocr.Word{
			{Text: "KARACAMOGLU", Left: 10, Top: 120, Width: 150, Height: 20},
		}},
	}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)
	res, err := runCheck(context.Background(), engine, engine, nil, nil, nil, nil, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	report := formatReport(res, true)
	if !strings.Contains(report, "viz_surname: KARACAMOGLU") {
		t.Errorf("report missing viz_surname:\n%s", report)
	}

	hidden := formatReport(res, false)
	if strings.Contains(hidden, "KARACAMOGLU") {
		t.Errorf("report leaked VIZ surname with printPII=false:\n%s", hidden)
	}
}

func TestFormatLabeledReport_PrependsLabelHeader(t *testing.T) {
	engine := fakeEngine{lines: []ocr.Line{{Text: "REPUBLIC OF TURKIYE"}}}
	ref := time.Date(2026, 8, 25, 0, 0, 0, 0, time.UTC)
	res, err := runCheck(context.Background(), engine, engine, nil, nil, nil, nil, ref)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	report := formatLabeledReport("front", res, false)
	if !strings.Contains(report, "front") {
		t.Errorf("report missing label header:\n%s", report)
	}
	if !strings.Contains(report, "mrz band: NOT FOUND") {
		t.Errorf("report missing underlying formatReport content:\n%s", report)
	}
}
