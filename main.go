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

	personalNumber := strings.TrimRight(optionalData1, "<")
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

// isVIZLabel reports whether normalized line text w identifies field f's
// label (Turkish and English variants, tolerant of "/" and spacing since
// those are stripped by vizNormalize before this is checked).
func isVIZLabel(f vizFieldKey, w string) bool {
	switch f {
	case vizSurname:
		return strings.Contains(w, "soyadi") || strings.Contains(w, "surname")
	case vizGivenNames:
		return strings.Contains(w, "adigivenname") || strings.Contains(w, "ad/given") || (strings.HasPrefix(w, "ad") && strings.Contains(w, "given"))
	case vizDocumentNumber:
		return strings.Contains(w, "belgeno") || strings.Contains(w, "documentno") || strings.Contains(w, "serino")
	case vizNationality:
		return strings.Contains(w, "uyrugu") || strings.Contains(w, "nationality")
	case vizDateOfBirth:
		return strings.Contains(w, "dogum") || strings.Contains(w, "dateofbirth") || strings.Contains(w, "birth")
	case vizSex:
		return strings.Contains(w, "cinsiyet") || strings.Contains(w, "gender")
	case vizExpiryDate:
		return strings.Contains(w, "gecerlilik") || strings.Contains(w, "validuntil") || strings.Contains(w, "songe")
	case vizPersonalNumber:
		return strings.Contains(w, "kimlikno") || strings.Contains(w, "identityno") || strings.Contains(w, "tckimlik")
	case vizMotherName:
		return strings.Contains(w, "anneadi") || strings.Contains(w, "mothername")
	case vizFatherName:
		return strings.Contains(w, "babaadi") || strings.Contains(w, "fathername")
	case vizIssuedBy:
		return strings.Contains(w, "verenmakam") || strings.Contains(w, "issuedby")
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

	for _, f := range vizAllFields {
		labelIdx := -1
		for i, l := range sorted {
			if assigned[i] {
				continue
			}
			if isVIZLabel(f, vizNormalize(l.Text)) {
				labelIdx = i
				break
			}
		}
		if labelIdx == -1 {
			continue
		}
		assigned[labelIdx] = true
		label := sorted[labelIdx]

		valueIdx := -1
		bestDist := labelValueXTolerance + 1
		for i := labelIdx + 1; i < len(sorted); i++ {
			if assigned[i] {
				continue
			}
			v := sorted[i]
			if v.Top-label.Top > labelValueYMaxGap {
				break
			}
			if matchesAnyVIZLabel(vizNormalize(v.Text)) {
				continue
			}
			dist := v.Left - label.Left
			if dist < 0 {
				dist = -dist
			}
			if dist < bestDist {
				bestDist = dist
				valueIdx = i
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
// from its label's left edge (see extractVIZFields).
const (
	labelValueYMaxGap    = 120
	labelValueXTolerance = 40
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

func checkImage(label, path, binaryPath, device, inferenceEngine string, timeout time.Duration, printPII bool) error {
	fmt.Printf("=== %s ===\n", label)

	lines, err := runPaddleOCR(context.Background(), binaryPath, device, inferenceEngine, timeout, path)
	if err != nil {
		return err
	}
	fmt.Printf("engine: paddleocr\n")
	fmt.Printf("raw lines recognized: %d\n", len(lines))

	rawTexts := make([]string, len(lines))
	for i, l := range lines {
		rawTexts[i] = l.Text
	}

	candidates, adjusted, ok := selectMRZLines(rawTexts)
	if !ok {
		fmt.Printf("mrz band: NOT FOUND\n")
	} else {
		fields, checksums, errs, perr := parseTD1(candidates[0], candidates[1], candidates[2], time.Now())
		if perr != nil {
			fmt.Printf("mrz band: NOT FOUND (%v)\n", perr)
		} else {
			if adjusted[0] || adjusted[1] || adjusted[2] {
				errs = append(errs, "mrz_line_length_invalid")
			}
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
	}

	viz := extractVIZFields(lines)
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
