// Command mrzcheck runs PaddleOCR (via the paddlex CLI) against Turkish ID
// card images, parses the back's TD1 MRZ (with full ICAO 9303 checksum
// validation) and the front's VIZ fields, and prints a report.
//
// This is a single-file feasibility tool by design: PaddleOCR proved far
// more accurate on real card photos than Tesseract (see the tesseract
// branch for that comparison), so this branch commits to PaddleOCR only
// and drops the multi-engine/preprocessing-pipeline architecture that
// existed to accommodate Tesseract's weaker real-world accuracy.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

// ---------------------------------------------------------------------
// PaddleOCR invocation
// ---------------------------------------------------------------------

// ocrLine is one text line PaddleOCR detected, with its confidence and
// pixel bounding box (paddlex's default OCR pipeline returns line-level
// boxes, not per-word boxes).
type ocrLine struct {
	Text                     string
	Confidence               float64
	Left, Top, Right, Bottom int
}

// paddleResJSON mirrors the fields actually present in paddlex's
// "<name>_res.json" OCR pipeline output.
type paddleResJSON struct {
	RecTexts  []string  `json:"rec_texts"`
	RecScores []float64 `json:"rec_scores"`
	// RecBoxes entries are [left, top, right, bottom] in pixels.
	RecBoxes [][]int `json:"rec_boxes"`
}

// runPaddleOCR shells out to the paddlex CLI's OCR pipeline against
// imagePath and returns the detected lines. It uses the onnxruntime
// inference backend because the native Paddle static/oneDNN CPU backend
// hits a real compatibility bug (ConvertPirAttribute2RuntimeAttribute) on
// this pipeline's models; onnxruntime sidesteps it entirely and produces
// identical results.
func runPaddleOCR(ctx context.Context, binaryPath, device, inferenceEngine string, timeout time.Duration, imagePath string) ([]ocrLine, error) {
	if timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}

	outDir, err := os.MkdirTemp("", "mrz-paddleocr-*")
	if err != nil {
		return nil, fmt.Errorf("paddleocr: failed to create temp dir: %w", err)
	}
	defer os.RemoveAll(outDir)

	args := []string{
		"--pipeline", "OCR",
		"--input", imagePath,
		"--save_path", outDir,
		"--device", device,
	}
	if inferenceEngine != "" {
		args = append(args, "--engine", inferenceEngine)
	}

	cmd := exec.CommandContext(ctx, binaryPath, args...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("paddleocr: invocation failed: %w (stderr: %s)", err, strings.TrimSpace(stderr.String()))
	}

	base := strings.TrimSuffix(filepath.Base(imagePath), filepath.Ext(imagePath))
	jsonPath := filepath.Join(outDir, base+"_res.json")
	data, err := os.ReadFile(jsonPath)
	if err != nil {
		return nil, fmt.Errorf("paddleocr: failed to read json output: %w", err)
	}

	var parsed paddleResJSON
	if err := json.Unmarshal(data, &parsed); err != nil {
		return nil, fmt.Errorf("paddleocr: failed to parse json output: %w", err)
	}

	lines := make([]ocrLine, 0, len(parsed.RecTexts))
	for i, text := range parsed.RecTexts {
		conf := 0.0
		if i < len(parsed.RecScores) {
			conf = parsed.RecScores[i]
		}
		l := ocrLine{Text: text, Confidence: conf}
		if i < len(parsed.RecBoxes) && len(parsed.RecBoxes[i]) == 4 {
			b := parsed.RecBoxes[i]
			l.Left, l.Top, l.Right, l.Bottom = b[0], b[1], b[2], b[3]
		}
		lines = append(lines, l)
	}
	return lines, nil
}

// minOCRDimension and upscaleFactor: images whose shorter side is below
// minOCRDimension get upscaled by upscaleFactor before OCR. Verified on a
// real 700x933px handheld phone photo: PaddleX's own rotation/unwarping
// preprocessing produced a clean, human-legible straightened image, yet
// text recognition still garbled one row ("Adı/Given Name(s)" and "Doğum
// Tarihi/Date of Birth" both misread as noise) — a genuine low-resolution
// problem, not glare or skew. A plain 3x bilinear upscale alone took that
// row from unreadable to 96-100% confidence correct. Already-high-
// resolution images are left alone rather than always upscaled, since
// that would only add processing time for images that don't need it.
const (
	minOCRDimension = 1500
	upscaleFactor   = 3.0
)

// maybeUpscale decodes the image at path; if its shorter dimension is below
// minOCRDimension, it upscales the image and writes it to a new temp PNG,
// returning that path and a cleanup function. Otherwise it returns path
// unchanged with a no-op cleanup.
func maybeUpscale(path string) (usePath string, cleanup func(), err error) {
	noop := func() {}

	f, err := os.Open(path)
	if err != nil {
		return path, noop, fmt.Errorf("upscale: failed to open image: %w", err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		return path, noop, fmt.Errorf("upscale: failed to decode image: %w", err)
	}

	b := img.Bounds()
	shortSide := b.Dx()
	if b.Dy() < shortSide {
		shortSide = b.Dy()
	}
	if shortSide >= minOCRDimension {
		return path, noop, nil
	}

	upscaled := bilinearResize(img, upscaleFactor)
	tmp, err := os.CreateTemp("", "mrz-upscaled-*.png")
	if err != nil {
		return path, noop, fmt.Errorf("upscale: failed to create temp file: %w", err)
	}
	if err := png.Encode(tmp, upscaled); err != nil {
		tmp.Close()
		os.Remove(tmp.Name())
		return path, noop, fmt.Errorf("upscale: failed to encode upscaled image: %w", err)
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmp.Name())
		return path, noop, fmt.Errorf("upscale: failed to close temp file: %w", err)
	}
	return tmp.Name(), func() { os.Remove(tmp.Name()) }, nil
}

// bilinearResize scales img by factor using bilinear interpolation.
func bilinearResize(img image.Image, factor float64) *image.RGBA {
	src := img.Bounds()
	dstW := int(float64(src.Dx()) * factor)
	dstH := int(float64(src.Dy()) * factor)

	out := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
	for dy := 0; dy < dstH; dy++ {
		sy := (float64(dy) + 0.5) / factor
		for dx := 0; dx < dstW; dx++ {
			sx := (float64(dx) + 0.5) / factor
			out.Set(dx, dy, bilinearSample(img, src, sx, sy))
		}
	}
	return out
}

func bilinearSample(img image.Image, bounds image.Rectangle, sx, sy float64) color.RGBA {
	sx -= 0.5
	sy -= 0.5
	x0 := int(sx)
	y0 := int(sy)
	fx := sx - float64(x0)
	fy := sy - float64(y0)
	x0 += bounds.Min.X
	y0 += bounds.Min.Y

	c00 := sampleRGBA(img, bounds, x0, y0)
	c10 := sampleRGBA(img, bounds, x0+1, y0)
	c01 := sampleRGBA(img, bounds, x0, y0+1)
	c11 := sampleRGBA(img, bounds, x0+1, y0+1)

	return color.RGBA{
		R: lerpChannel(c00.R, c10.R, c01.R, c11.R, fx, fy),
		G: lerpChannel(c00.G, c10.G, c01.G, c11.G, fx, fy),
		B: lerpChannel(c00.B, c10.B, c01.B, c11.B, fx, fy),
		A: lerpChannel(c00.A, c10.A, c01.A, c11.A, fx, fy),
	}
}

func lerpChannel(c00, c10, c01, c11 uint8, fx, fy float64) uint8 {
	top := float64(c00)*(1-fx) + float64(c10)*fx
	bottom := float64(c01)*(1-fx) + float64(c11)*fx
	v := top*(1-fy) + bottom*fy
	if v < 0 {
		v = 0
	}
	if v > 255 {
		v = 255
	}
	return uint8(v + 0.5)
}

func sampleRGBA(img image.Image, bounds image.Rectangle, x, y int) color.RGBA {
	if x < bounds.Min.X {
		x = bounds.Min.X
	}
	if x >= bounds.Max.X {
		x = bounds.Max.X - 1
	}
	if y < bounds.Min.Y {
		y = bounds.Min.Y
	}
	if y >= bounds.Max.Y {
		y = bounds.Max.Y - 1
	}
	r, g, b, a := img.At(x, y).RGBA()
	return color.RGBA{R: uint8(r >> 8), G: uint8(g >> 8), B: uint8(b >> 8), A: uint8(a >> 8)}
}

// ---------------------------------------------------------------------
// TD1 MRZ: check digits, date windowing, T.C. Kimlik No, parsing
// ---------------------------------------------------------------------

var checkDigitWeights = [3]int{7, 3, 1}

// charValue maps an MRZ character to its numeric value per ICAO 9303 Part 3
// Appendix A: '0'-'9' -> 0-9, 'A'-'Z' -> 10-35, '<' -> 0.
func charValue(c byte) int {
	switch {
	case c >= '0' && c <= '9':
		return int(c - '0')
	case c >= 'A' && c <= 'Z':
		return int(c-'A') + 10
	default:
		return 0
	}
}

// computeCheckDigit computes the ICAO 9303 check digit for s using the
// repeating 7-3-1 weighting.
func computeCheckDigit(s string) int {
	sum := 0
	for i := 0; i < len(s); i++ {
		sum += charValue(s[i]) * checkDigitWeights[i%3]
	}
	return sum % 10
}

func checkDigitMatches(field, checkChar string) bool {
	if len(checkChar) != 1 || checkChar[0] < '0' || checkChar[0] > '9' {
		return false
	}
	return int(checkChar[0]-'0') == computeCheckDigit(field)
}

// validateTCKimlik reports whether s is a valid 11-digit T.C. Kimlik No,
// checked against the official digit algorithm:
//
//	d10 = ((d1+d3+d5+d7+d9)*7 - (d2+d4+d6+d8)) mod 10
//	d11 = (d1+...+d10) mod 10
//
// This is independent of the ICAO 7-3-1 check digits and serves as a
// separate confirmation that OCR of the personal number field was clean.
func validateTCKimlik(s string) bool {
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
	return sum%10 == d[10]
}

// resolveDate parses a raw MRZ YYMMDD date-digit string and resolves its
// two-digit year against ref using rollYear, returning YYYY-MM-DD.
func resolveDate(yymmdd string, ref time.Time, rollYear func(currentCenturyYear, refYear int) int) (string, error) {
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

// resolveDOBDate windows the two-digit year so the result is never in the
// future relative to ref.
func resolveDOBDate(yymmdd string, ref time.Time) (string, error) {
	return resolveDate(yymmdd, ref, func(currentCenturyYear, refYear int) int {
		if currentCenturyYear > refYear {
			return currentCenturyYear - 100
		}
		return currentCenturyYear
	})
}

// resolveExpiryDate windows the two-digit year so the result is never in
// the past relative to ref.
func resolveExpiryDate(yymmdd string, ref time.Time) (string, error) {
	return resolveDate(yymmdd, ref, func(currentCenturyYear, refYear int) int {
		if currentCenturyYear < refYear {
			return currentCenturyYear + 100
		}
		return currentCenturyYear
	})
}

// mrzLineLen is the fixed line length of a TD1 MRZ line. Unlike Tesseract
// (see the tesseract branch), PaddleOCR has not been observed dropping
// characters mid-line on real card photos, so the length tolerance here is
// tight rather than widened to absorb that failure mode.
const (
	mrzLineLen    = 30
	minMRZLineLen = mrzLineLen - 3
	maxMRZLineLen = mrzLineLen + 3
	// minDigitOrFillerFraction filters out ordinary label/prose text: a
	// genuine MRZ line is mostly digits and "<" filler, while a VIZ label
	// like "Son Gecerlilik/ Valid Until" strips down to a run of letters
	// that can otherwise coincidentally land inside the length window
	// above (e.g. "SONGECERLILIKVALIDUNTIL" is 24 characters) without this
	// check.
	minDigitOrFillerFraction = 0.3
)

var nonMRZChar = regexp.MustCompile(`[^A-Z0-9<]`)

func cleanMRZLine(s string) string {
	return nonMRZChar.ReplaceAllString(strings.ToUpper(s), "")
}

// looksLikeMRZLine reports whether cleaned (already stripped to A-Z0-9<)
// plausibly is MRZ text rather than ordinary label prose that happens to
// fall in the right length range. TD1's three lines have very different
// character makeups (line 1 is letters+digits+trailing filler, line 2 is
// almost all digits, line 3 — the name line — is mostly letters with "<<"
// field separators), so no single digit-density threshold covers all
// three: a name line can legitimately be nearly all letters. What ordinary
// prose essentially never has is the literal "<<" field-separator or a
// long run of "<" padding, so either that or high digit density is
// accepted.
func looksLikeMRZLine(cleaned string) bool {
	if len(cleaned) == 0 {
		return false
	}
	if strings.Contains(cleaned, "<<") {
		return true
	}
	count := 0
	for _, c := range cleaned {
		if (c >= '0' && c <= '9') || c == '<' {
			count++
		}
	}
	return float64(count)/float64(len(cleaned)) >= minDigitOrFillerFraction
}

func padOrTruncate(s string, n int) string {
	if len(s) >= n {
		return s[:n]
	}
	return s + strings.Repeat("<", n-len(s))
}

// selectMRZLines picks the three most likely TD1 MRZ lines out of raw OCR
// text lines, cleaning and padding/truncating each candidate to exactly 30
// characters. adjusted[i] reports whether lines[i] needed padding or
// truncation — a signal that a character was likely dropped/merged during
// OCR, shifting every fixed-offset field after that point, so the caller
// should treat that line's fields as unreliable even if a particular
// checksum happens not to catch it.
func selectMRZLines(rawLines []string) (lines [3]string, adjusted [3]bool, ok bool) {
	type candidate struct {
		text     string
		adjusted bool
	}
	var candidates []candidate
	for _, raw := range rawLines {
		cleaned := cleanMRZLine(raw)
		if len(cleaned) >= minMRZLineLen && len(cleaned) <= maxMRZLineLen && looksLikeMRZLine(cleaned) {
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

// mrzChecksums reports the pass/fail outcome of each independent
// validation signal available on a TD1 MRZ.
type mrzChecksums struct {
	DocumentNumberValid bool
	DOBValid            bool
	ExpiryValid         bool
	CompositeValid      bool
	TCKimlikValid       bool // only meaningful when PersonalNumber is 11 digits
}

func (c mrzChecksums) allICAOValid() bool {
	return c.DocumentNumberValid && c.DOBValid && c.ExpiryValid && c.CompositeValid
}

// mrzFields is the parsed TD1 MRZ, field names matching the production
// webhook contract this feasibility tool exists to inform.
type mrzFields struct {
	DocumentNumber string
	Surname        string
	GivenNames     string
	Nationality    string
	DateOfBirth    string
	Sex            string
	ExpiryDate     string
	PersonalNumber string
}

// parseTD1 parses three 30-character TD1 MRZ lines: field extraction, all
// ICAO 9303 check digits (document number, DOB, expiry, and the composite
// check covering Line1[6-30]+Line2[1-7]+Line2[9-15]+Line2[19-29] per ICAO
// Doc 9303-5 section 4.2.4), and T.C. Kimlik No validation. It returns a
// non-nil error only for structural problems (wrong line length); checksum
// and date failures are reported via the returned mrzErrors instead.
func parseTD1(line1, line2, line3 string, ref time.Time) (*mrzFields, mrzChecksums, []string, error) {
	if len(line1) != 30 || len(line2) != 30 || len(line3) != 30 {
		return nil, mrzChecksums{}, nil, fmt.Errorf("mrz: line lengths are %d/%d/%d, want 30/30/30", len(line1), len(line2), len(line3))
	}

	documentNumber := line1[5:14]
	documentNumberCheck := line1[14:15]
	optionalData1 := line1[15:30]

	dobRaw := line2[0:6]
	dobCheck := line2[6:7]
	sex := line2[7:8]
	expiryRaw := line2[8:14]
	expiryCheck := line2[14:15]
	nationality := line2[15:18]
	compositeCheck := line2[29:30]

	surname, givenNames := splitNameField(line3)

	checksums := mrzChecksums{
		DocumentNumberValid: checkDigitMatches(documentNumber, documentNumberCheck),
		DOBValid:            checkDigitMatches(dobRaw, dobCheck),
		ExpiryValid:         checkDigitMatches(expiryRaw, expiryCheck),
		CompositeValid: checkDigitMatches(
			line1[5:30]+line2[0:7]+line2[8:15]+line2[18:29],
			compositeCheck,
		),
	}

	var errs []string
	if !checksums.allICAOValid() {
		errs = append(errs, "mrz_checksum_mismatch")
	}

	// Trim on both sides: this field is not always left-justified — a real
	// observed card encoded its 11-digit T.C. Kimlik No with a leading "<"
	// filler as well as trailing ones ("<40096016028<<<"), and a
	// TrimRight-only trim left a stray leading "<" that made the value 12
	// characters instead of 11, silently failing the length check below
	// even though the digits themselves were read correctly (confirmed by
	// the composite checksum, which covers this exact field, passing).
	personalNumber := strings.Trim(optionalData1, "<")
	if len(personalNumber) == 11 {
		checksums.TCKimlikValid = validateTCKimlik(personalNumber)
	}

	dob, dobErr := resolveDOBDate(dobRaw, ref)
	if dobErr != nil {
		errs = append(errs, "mrz_line_length_invalid")
		dob = ""
	}
	expiry, expiryErr := resolveExpiryDate(expiryRaw, ref)
	if expiryErr != nil {
		errs = append(errs, "mrz_line_length_invalid")
		expiry = ""
	}

	fields := &mrzFields{
		DocumentNumber: documentNumber,
		Surname:        surname,
		GivenNames:     givenNames,
		Nationality:    nationality,
		DateOfBirth:    dob,
		Sex:            sex,
		ExpiryDate:     expiry,
		PersonalNumber: personalNumber,
	}
	return fields, checksums, errs, nil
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

// ---------------------------------------------------------------------
// Front-of-card VIZ field extraction by label position
// ---------------------------------------------------------------------

// vizFields holds card values found near their labels, covering both the
// front (name/DOB/document number/etc) and back (parents' names, issuing
// authority) of a TR ID. There is no checksum to validate this against:
// correctness depends entirely on label matching and line-proximity
// heuristics.
type vizFields struct {
	Surname        string
	GivenNames     string
	DocumentNumber string
	Nationality    string
	DateOfBirth    string
	Sex            string
	ExpiryDate     string
	PersonalNumber string
	MotherName     string
	FatherName     string
	IssuedBy       string
}

type vizFieldKey int

const (
	vizSurname vizFieldKey = iota
	vizGivenNames
	vizDocumentNumber
	vizNationality
	vizDateOfBirth
	vizSex
	vizExpiryDate
	vizPersonalNumber
	vizMotherName
	vizFatherName
	vizIssuedBy
)

var vizAllFields = []vizFieldKey{
	vizSurname, vizGivenNames, vizDocumentNumber, vizNationality,
	vizDateOfBirth, vizSex, vizExpiryDate, vizPersonalNumber,
	vizMotherName, vizFatherName, vizIssuedBy,
}

var vizNonAlnum = regexp.MustCompile(`[^a-z0-9]+`)

func vizNormalize(s string) string {
	return vizNonAlnum.ReplaceAllString(strings.ToLower(s), "")
}

// vizLabelKeys returns field f's canonical label keys (Turkish and English
// variants) to match against normalized line text.
func vizLabelKeys(f vizFieldKey) []string {
	switch f {
	case vizSurname:
		return []string{"soyadi", "surname"}
	case vizGivenNames:
		return []string{"adigivenname"}
	case vizDocumentNumber:
		return []string{"belgeno", "documentno", "serino"}
	case vizNationality:
		return []string{"uyrugu", "nationality"}
	case vizDateOfBirth:
		return []string{"dogum", "dateofbirth"}
	case vizSex:
		return []string{"cinsiyet", "gender"}
	case vizExpiryDate:
		return []string{"gecerlilik", "validuntil"}
	case vizPersonalNumber:
		return []string{"kimlikno", "identityno", "tckimlik"}
	case vizMotherName:
		return []string{"anneadi", "mothername"}
	case vizFatherName:
		return []string{"babaadi", "fathername"}
	case vizIssuedBy:
		return []string{"verenmakam", "issuedby"}
	}
	return nil
}

// isVIZLabelExact reports whether w contains one of field f's label keys
// verbatim.
func isVIZLabelExact(f vizFieldKey, w string) bool {
	if f == vizGivenNames && strings.HasPrefix(w, "ad") && strings.Contains(w, "given") {
		return true
	}
	for _, k := range vizLabelKeys(f) {
		if strings.Contains(w, k) {
			return true
		}
	}
	return false
}

// vizFuzzyUnsafeKeys lists label keys excluded from fuzzy matching because
// they collide with another field's key at a dangerously small edit
// distance. Observed: "dogum" (Turkish "birth", 5 chars) is edit-distance 1
// from "docum" (a substring of "documentno"), so on a card where the real
// DOB label was OCR-garbled beyond recognition, DOB's fuzzy fallback
// matched Document Number's label instead — and then, since DOB's search
// starts from that wrong label's position, went on to steal the expiry
// date's value out from under the (correctly found) ExpiryDate field.
// These keys remain valid for exact matching, which has no such
// collision risk.
var vizFuzzyUnsafeKeys = map[string]bool{
	"dogum": true,
}

// isVIZLabelFuzzy reports whether w contains a substring within maxDist
// edit-distance of one of field f's label keys, tolerating minor OCR typos
// in the label text itself — e.g. a real observed read corrupted "Seri No
// / Document No" to "Ser No / Docurment No", which exact substring
// matching never finds since neither "serino" nor "documentno" appears
// verbatim, silently dropping the field.
func isVIZLabelFuzzy(f vizFieldKey, w string, maxDist int) bool {
	if f == vizGivenNames && strings.HasPrefix(w, "ad") && fuzzyContains(w, "given", maxDist) {
		return true
	}
	for _, k := range vizLabelKeys(f) {
		if vizFuzzyUnsafeKeys[k] {
			continue
		}
		if fuzzyContains(w, k, maxDist) {
			return true
		}
	}
	return false
}

// isMergedVIZLabelLine reports whether normalized line text w contains more
// than one distinct field's label, e.g. "Dogum Tarihi/ Date of Birth
// Cinsiyeti / Gender" detected as a single OCR line on some cards. Only
// for such lines does estimating a field's position via its key's offset
// within the line make sense; for an ordinary single-field label, the
// line's own left edge is already the right anchor, and applying an
// offset there only risks nudging it toward some other field's value by
// coincidence.
func isMergedVIZLabelLine(w string) bool {
	matches := 0
	for _, f := range vizAllFields {
		if isVIZLabelExact(f, w) {
			matches++
			if matches > 1 {
				return true
			}
		}
	}
	return false
}

// vizLabelKeyOffset returns the character offset of field f's matched key
// within normalized text w (exact substring match only — fuzzy-matched
// labels fall back to offset 0, i.e. the line's own left edge, since a
// fuzzy match has no single well-defined position). Used to estimate
// where a field's label text starts within a line that may contain more
// than one field's label merged together.
// vizColumnCalibrationSiblings maps a field that can appear in a merged
// label line to the field(s) whose independently, cleanly resolved label
// sits in the same card column — checked in order, first found wins. Based
// on the consistent TR ID layout observed across every real test card:
// Sex ("Cinsiyeti/Gender") shares Nationality's right column; DOB ("Doğum
// Tarihi/Date of Birth") shares Surname/GivenNames/DocumentNumber's left
// column.
var vizColumnCalibrationSiblings = map[vizFieldKey][]vizFieldKey{
	vizSex:         {vizNationality},
	vizDateOfBirth: {vizSurname, vizGivenNames, vizDocumentNumber},
}

// calibratedLabelLeft looks up a sibling field's already-resolved label
// Left position to use as f's column anchor, if one of f's known siblings
// has been found.
func calibratedLabelLeft(f vizFieldKey, labelLeftByField map[vizFieldKey]int) (int, bool) {
	for _, sibling := range vizColumnCalibrationSiblings[f] {
		if left, ok := labelLeftByField[sibling]; ok {
			return left, true
		}
	}
	return 0, false
}

func vizLabelKeyOffset(f vizFieldKey, w string) (offset int, ok bool) {
	if f == vizGivenNames && strings.HasPrefix(w, "ad") {
		if idx := strings.Index(w, "given"); idx >= 0 {
			return idx, true
		}
	}
	for _, k := range vizLabelKeys(f) {
		if idx := strings.Index(w, k); idx >= 0 {
			return idx, true
		}
	}
	return 0, false
}

// isVIZLabel is isVIZLabelFuzzy at a fixed tolerance, used only to decide
// whether a candidate VALUE line should be excluded from consideration
// because it looks like some OTHER field's label (see extractVIZFields).
func isVIZLabel(f vizFieldKey, w string) bool {
	return isVIZLabelFuzzy(f, w, 2)
}

// levenshtein computes the edit distance between a and b.
func levenshtein(a, b string) int {
	la, lb := len(a), len(b)
	dp := make([]int, lb+1)
	for j := range dp {
		dp[j] = j
	}
	for i := 1; i <= la; i++ {
		prev := dp[0]
		dp[0] = i
		for j := 1; j <= lb; j++ {
			tmp := dp[j]
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			dp[j] = minInt(minInt(dp[j]+1, dp[j-1]+1), prev+cost)
			prev = tmp
		}
	}
	return dp[lb]
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// fuzzyContains reports whether haystack contains a substring within
// maxDist edit-distance of needle, tolerating small OCR typos (a dropped,
// inserted, or substituted character) in label text that exact substring
// matching would otherwise silently reject.
func fuzzyContains(haystack, needle string, maxDist int) bool {
	if strings.Contains(haystack, needle) {
		return true
	}
	n := len(needle)
	for start := 0; start < len(haystack); start++ {
		for size := n - maxDist; size <= n+maxDist; size++ {
			if size <= 0 || start+size > len(haystack) {
				continue
			}
			if levenshtein(haystack[start:start+size], needle) <= maxDist {
				return true
			}
		}
	}
	return false
}

// extractVIZFields finds each known VIZ label among PaddleOCR's detected
// lines and reads the value from the nearest unassigned line below it
// (within labelValueYMaxGap) whose LEFT edge most closely aligns with the
// label's left edge (within labelValueXTolerance). Left-edge alignment,
// not range overlap, is the right geometry here: labels and their values
// are both left-aligned text columns on this card layout, and a
// range-overlap check can be fooled by an unrelated stray element (e.g. a
// small security-watermark text near a ghost photo) that only barely
// overlaps a label's expanded bounding box — nearest-left-edge with a
// tight tolerance picks the column-aligned value instead.
func extractVIZFields(lines []ocrLine) vizFields {
	sorted := make([]ocrLine, len(lines))
	copy(sorted, lines)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Top < sorted[j].Top })

	var out vizFields
	assigned := make([]bool, len(sorted))
	// labelLeftByField records each field's label Left once found, so a
	// later field sharing a merged line with an earlier one can calibrate
	// its column position from a sibling field's cleanly (non-merged)
	// resolved label, rather than estimating via character offset within
	// the merged line's (possibly OCR-corrupted) text.
	labelLeftByField := map[vizFieldKey]int{}

	for _, f := range vizAllFields {
		// Exact matches are tried across every unassigned line before any
		// fuzzy match is considered, anywhere: otherwise an accidental
		// fuzzy match on an earlier, unrelated line (e.g. the card's own
		// title "...KIMLIK KARTI" fuzzy-matching the "kimlikno" label key)
		// would shadow a genuine exact match sitting further down.
		labelIdx := -1
		for i, l := range sorted {
			if assigned[i] {
				continue
			}
			if isVIZLabelExact(f, vizNormalize(l.Text)) {
				labelIdx = i
				break
			}
		}
		if labelIdx == -1 {
			for i, l := range sorted {
				if assigned[i] {
					continue
				}
				if isVIZLabelFuzzy(f, vizNormalize(l.Text), 1) {
					labelIdx = i
					break
				}
			}
		}
		if labelIdx == -1 {
			continue
		}
		// Deliberately NOT marking labelIdx as assigned: two labels can
		// legitimately land in the same detected OCR line (e.g. "Dogum
		// Tarihi/ Date of Birth Cinsiyeti / Gender" merged into one line
		// on a real card), and each field must still be able to find that
		// line as its own anchor. Only value lines are exclusive.
		label := sorted[labelIdx]
		labelLeftByField[f] = label.Left
		// labelLeft estimates where THIS field's label text actually
		// starts within the line, rather than always using the line's
		// overall left edge — needed because a merged multi-label line's
		// bounding box left edge belongs to whichever field's text comes
		// first ("Dogum Tarihi..."), not to a later field sharing that
		// same line ("...Cinsiyeti / Gender"). The key's character offset
		// in the normalized text is mapped proportionally onto the line's
		// pixel span as an approximation (normalization strips some
		// characters, so this is not exact, but is far better than
		// ignoring the offset entirely).
		labelLeft := label.Left
		xTolerance := labelValueXTolerance
		normText := vizNormalize(label.Text)
		if isMergedVIZLabelLine(normText) {
			if calibLeft, ok := calibratedLabelLeft(f, labelLeftByField); ok {
				// A sibling field (Nationality for Sex; Surname/
				// DocumentNumber for DOB) already resolved cleanly — its
				// label sits in the same card column, and is exact where a
				// character-offset guess within this merged, possibly
				// OCR-corrupted line is not (observed: "Doğum Tarihi"
				// misread as "Dokum irthi" threw the proportional estimate
				// tens of pixels off). Tolerance stays tight since this
				// anchor is trustworthy.
				labelLeft = calibLeft
			} else if offset, ok := vizLabelKeyOffset(f, normText); ok && len(normText) > 0 {
				frac := float64(offset) / float64(len(normText))
				labelLeft = label.Left + int(frac*float64(label.Right-label.Left))
				// No calibration available (e.g. this is the very first
				// merged-line field processed): fall back to the
				// proportional character-offset estimate, with a wider
				// tolerance since it's known to be less precise.
				xTolerance = mergedLineXTolerance
			}
		}
		// Take the first candidate within X tolerance in Top order (nearest
		// row wins), not the globally closest X-distance across the whole
		// Y-window: a wrong-row candidate can coincidentally have a
		// slightly smaller X-distance than the correct, nearer-row one
		// (observed: a DOB value 3px further in X than the real given-
		// names value, but on a much closer row, lost to a naive global-
		// minimum comparison).
		valueIdx := -1
		for i := labelIdx + 1; i < len(sorted); i++ {
			if assigned[i] {
				continue
			}
			v := sorted[i]
			if v.Top-label.Top > labelValueYMaxGap {
				break
			}
			if matchesAnyVIZLabel(vizNormalize(v.Text)) || isNonValueLine(vizNormalize(v.Text)) {
				continue
			}
			dist := v.Left - labelLeft
			if dist < 0 {
				dist = -dist
			}
			if dist <= xTolerance {
				valueIdx = i
				break
			}
		}
		if valueIdx == -1 {
			continue
		}
		assigned[valueIdx] = true
		setVIZField(&out, f, sorted[valueIdx].Text)
	}
	return out
}

// isNonValueLine reports whether w looks like the label for a field this
// tool doesn't track (e.g. the signature box), which matchesAnyVIZLabel
// alone won't catch since it only checks against fields that ARE tracked.
// Without this, such a line gets treated as an ordinary value and can be
// wrongly assigned to whatever tracked field's search reaches it first.
func isNonValueLine(w string) bool {
	return fuzzyContains(w, "imzasi", 1) || fuzzyContains(w, "signature", 1)
}

func matchesAnyVIZLabel(w string) bool {
	for _, f := range vizAllFields {
		if isVIZLabel(f, w) {
			return true
		}
	}
	return false
}

// labelValueYMaxGap bounds how far below a label (in pixels) its value may
// sit; labelValueXTolerance bounds how far a value's left edge may drift
// from its label's left edge for an ordinary single-field label (an exact
// anchor); mergedLineXTolerance is the wider bound used when that anchor
// is instead an approximate proportional offset within a merged multi-
// label line (see extractVIZFields).
const (
	labelValueYMaxGap    = 120
	labelValueXTolerance = 40
	mergedLineXTolerance = 100
)

func setVIZField(f *vizFields, key vizFieldKey, value string) {
	switch key {
	case vizSurname:
		f.Surname = value
	case vizGivenNames:
		f.GivenNames = value
	case vizDocumentNumber:
		f.DocumentNumber = value
	case vizNationality:
		f.Nationality = value
	case vizDateOfBirth:
		f.DateOfBirth = value
	case vizSex:
		f.Sex = value
	case vizExpiryDate:
		f.ExpiryDate = value
	case vizPersonalNumber:
		f.PersonalNumber = value
	case vizMotherName:
		f.MotherName = value
	case vizFatherName:
		f.FatherName = value
	case vizIssuedBy:
		f.IssuedBy = value
	}
}

// ---------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------

func main() {
	imagePath := flag.String("image", "", "path to a single image file to check")
	frontPath := flag.String("front", "", "path to the front-of-card image (TR ID fronts have no MRZ; expect NOT FOUND)")
	backPath := flag.String("back", "", "path to the back-of-card image (the MRZ lives here on a TR ID)")
	binaryPath := flag.String("paddlex-path", "paddlex", "path to the paddlex CLI executable")
	device := flag.String("device", "cpu", "paddlex --device value")
	inferenceEngine := flag.String("engine", "onnxruntime", "paddlex --engine value (onnxruntime avoids a Paddle static/oneDNN CPU backend bug)")
	timeout := flag.Duration("timeout", 120*time.Second, "per-image paddleocr timeout")
	unsafePrintPII := flag.Bool("unsafe-print-pii", false, "print recovered field values (off by default)")
	flag.Parse()

	type labeledPath struct{ label, path string }
	var targets []labeledPath
	switch {
	case *frontPath != "" || *backPath != "":
		if *frontPath != "" {
			targets = append(targets, labeledPath{"front", *frontPath})
		}
		if *backPath != "" {
			targets = append(targets, labeledPath{"back", *backPath})
		}
	case *imagePath != "":
		targets = append(targets, labeledPath{"image", *imagePath})
	default:
		fmt.Fprintln(os.Stderr, "mrzcheck: one of -image, -front, or -back is required")
		flag.Usage()
		os.Exit(2)
	}

	exitCode := 0
	for i, t := range targets {
		if i > 0 {
			fmt.Println()
		}
		if err := checkImage(t.label, t.path, *binaryPath, *device, *inferenceEngine, *timeout, *unsafePrintPII); err != nil {
			fmt.Fprintf(os.Stderr, "mrzcheck: %s: %v\n", t.label, err)
			exitCode = 1
		}
	}
	os.Exit(exitCode)
}

// tryParseMRZ selects and parses the three most likely MRZ lines out of
// lines' raw text, if any. found=false means no MRZ-shaped triplet was
// present (a normal, expected outcome for a card front).
func tryParseMRZ(lines []ocrLine) (found bool, fields *mrzFields, checksums mrzChecksums, errs []string) {
	rawTexts := make([]string, len(lines))
	for i, l := range lines {
		rawTexts[i] = l.Text
	}
	candidates, adjusted, ok := selectMRZLines(rawTexts)
	if !ok {
		return false, nil, mrzChecksums{}, nil
	}
	f, c, e, perr := parseTD1(candidates[0], candidates[1], candidates[2], time.Now())
	if perr != nil {
		return false, nil, mrzChecksums{}, nil
	}
	if adjusted[0] || adjusted[1] || adjusted[2] {
		e = append(e, "mrz_line_length_invalid")
	}
	return true, f, c, e
}

// needsUpscaleRetry reports whether v looks incomplete enough to be worth
// retrying at a higher resolution: at least one field on the relevant side
// of the card (front fields, or back fields) came back empty despite at
// least one other field on that same side being found — or nothing at all
// was found on either side.
func needsUpscaleRetry(v vizFields) bool {
	front := []string{v.Surname, v.GivenNames, v.DocumentNumber, v.Nationality, v.DateOfBirth, v.Sex, v.ExpiryDate, v.PersonalNumber}
	back := []string{v.MotherName, v.FatherName, v.IssuedBy}
	frontHits, frontEmpty := countHitsAndEmpty(front)
	backHits, backEmpty := countHitsAndEmpty(back)
	if frontHits > 0 && frontEmpty > 0 {
		return true
	}
	if backHits > 0 && backEmpty > 0 {
		return true
	}
	return frontHits == 0 && backHits == 0
}

func countHitsAndEmpty(fields []string) (hits, empty int) {
	for _, f := range fields {
		if f == "" {
			empty++
		} else {
			hits++
		}
	}
	return hits, empty
}

// mergeVIZFields fills any field empty in base with fallback's value,
// never overwriting a field base already found.
func mergeVIZFields(base, fallback vizFields) vizFields {
	pick := func(a, b string) string {
		if a != "" {
			return a
		}
		return b
	}
	return vizFields{
		Surname:        pick(base.Surname, fallback.Surname),
		GivenNames:     pick(base.GivenNames, fallback.GivenNames),
		DocumentNumber: pick(base.DocumentNumber, fallback.DocumentNumber),
		Nationality:    pick(base.Nationality, fallback.Nationality),
		DateOfBirth:    pick(base.DateOfBirth, fallback.DateOfBirth),
		Sex:            pick(base.Sex, fallback.Sex),
		ExpiryDate:     pick(base.ExpiryDate, fallback.ExpiryDate),
		PersonalNumber: pick(base.PersonalNumber, fallback.PersonalNumber),
		MotherName:     pick(base.MotherName, fallback.MotherName),
		FatherName:     pick(base.FatherName, fallback.FatherName),
		IssuedBy:       pick(base.IssuedBy, fallback.IssuedBy),
	}
}

func checkImage(label, path, binaryPath, device, inferenceEngine string, timeout time.Duration, printPII bool) error {
	fmt.Printf("=== %s ===\n", label)

	lines, err := runPaddleOCR(context.Background(), binaryPath, device, inferenceEngine, timeout, path)
	if err != nil {
		return err
	}
	fmt.Printf("engine: paddleocr\n")
	fmt.Printf("raw lines recognized: %d\n", len(lines))

	mrzFound, fields, checksums, errs := tryParseMRZ(lines)
	viz := extractVIZFields(lines)

	// Upscaling helps some genuinely low-resolution photos a lot (verified:
	// a 700x933px real phone photo went from several unreadable VIZ fields
	// to all 8 correct) but can also occasionally cost an already-correct
	// field elsewhere on the same pass, rather than being a uniform win —
	// so it's only used as a fallback to fill in gaps, never to overwrite a
	// field the first, normal-resolution pass already got right.
	if needsUpscaleRetry(viz) {
		if upPath, cleanup, uerr := maybeUpscale(path); uerr == nil && upPath != path {
			defer cleanup()
			if lines2, err2 := runPaddleOCR(context.Background(), binaryPath, device, inferenceEngine, timeout, upPath); err2 == nil {
				viz = mergeVIZFields(viz, extractVIZFields(lines2))
				if !mrzFound {
					if found2, fields2, checksums2, errs2 := tryParseMRZ(lines2); found2 {
						mrzFound, fields, checksums, errs = found2, fields2, checksums2, errs2
					}
				}
			}
		}
	}

	if !mrzFound {
		fmt.Printf("mrz band: NOT FOUND\n")
	} else {
		fmt.Printf("mrz band: found\n")
		fmt.Printf("checksums: document_number=%v dob=%v expiry=%v composite=%v tc_kimlik=%v\n",
			checksums.DocumentNumberValid, checksums.DOBValid, checksums.ExpiryValid,
			checksums.CompositeValid, checksums.TCKimlikValid)
		fmt.Printf("all_icao_valid: %v\n", checksums.allICAOValid())
		if len(errs) > 0 {
			fmt.Printf("errors: %s\n", strings.Join(errs, ", "))
		}
		if printPII {
			fmt.Printf("document_number: %s\n", fields.DocumentNumber)
			fmt.Printf("surname: %s\n", fields.Surname)
			fmt.Printf("given_names: %s\n", fields.GivenNames)
			fmt.Printf("nationality: %s\n", fields.Nationality)
			fmt.Printf("date_of_birth: %s\n", fields.DateOfBirth)
			fmt.Printf("sex: %s\n", fields.Sex)
			fmt.Printf("expiry_date: %s\n", fields.ExpiryDate)
			fmt.Printf("personal_number: %s\n", fields.PersonalNumber)
		}
	}

	if printPII {
		fmt.Printf("viz_surname: %s\n", viz.Surname)
		fmt.Printf("viz_given_names: %s\n", viz.GivenNames)
		fmt.Printf("viz_document_number: %s\n", viz.DocumentNumber)
		fmt.Printf("viz_nationality: %s\n", viz.Nationality)
		fmt.Printf("viz_date_of_birth: %s\n", viz.DateOfBirth)
		fmt.Printf("viz_sex: %s\n", viz.Sex)
		fmt.Printf("viz_expiry_date: %s\n", viz.ExpiryDate)
		fmt.Printf("viz_personal_number: %s\n", viz.PersonalNumber)
		fmt.Printf("viz_mother_name: %s\n", viz.MotherName)
		fmt.Printf("viz_father_name: %s\n", viz.FatherName)
		fmt.Printf("viz_issued_by: %s\n", viz.IssuedBy)
	} else {
		fmt.Printf("(field values hidden; pass --unsafe-print-pii to show them)\n")
	}
	return nil
}
