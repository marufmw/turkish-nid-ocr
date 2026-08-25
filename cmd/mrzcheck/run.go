package main

import (
	"context"
	"fmt"
	"image"
	"strings"
	"time"

	"github.com/marufmw/turkish-nid-ocr/internal/mrz"
	"github.com/marufmw/turkish-nid-ocr/internal/ocr"
	"github.com/marufmw/turkish-nid-ocr/internal/preprocess"
	"github.com/marufmw/turkish-nid-ocr/internal/viz"
)

// checkResult is the outcome of running mrzcheck against one image: the raw
// OCR output, the parsed/validated MRZ (if enough MRZ-shaped lines were
// found), and whatever front-of-card VIZ fields were found by label
// position. A TR ID front has VIZ but no MRZ; the back has both a full MRZ
// and (usually) no matching VIZ labels, so both are always attempted.
type checkResult struct {
	Raw     ocr.RawResult
	Parsed  *mrz.ParsedTD1
	NoLines bool // true if fewer than 3 MRZ-shaped lines were found in Raw
	VIZ     viz.Fields
}

// runCheck runs mrzEngine against img (after applying mrzPipeline, if any)
// to select and parse the three most likely MRZ lines, and separately runs
// vizEngine against the original, unpreprocessed img to extract
// front-of-card VIZ fields by label position. Two engines are required
// because the MRZ pass typically restricts recognition to the MRZ
// character whitelist (A-Z0-9<), which would strip out the
// lowercase/punctuation text that VIZ labels like "Soyadi/Surname" need;
// vizEngine must run unrestricted. mrzPipeline is applied only to the MRZ
// pass, since VIZ fields are scattered across the whole card, not the
// bottom MRZ band; if the pipeline fails (e.g. no band found), the MRZ
// pass falls back to the original image rather than failing the whole
// check.
//
// If mrzPipeline produces a *image.Gray band that preprocess.SplitLines
// can cleanly split into exactly three lines, and mrzLineEngine is
// non-nil, each line is upscaled (via lineUpscale, if set) and OCR'd
// individually through mrzLineEngine (intended to run at --psm 7, single-
// line mode, per the ICAO recommendation) rather than as one merged
// multi-line block; this avoids cross-line character bleed. It falls back
// to mrzEngine on the whole (upscaled) band whenever splitting doesn't
// yield exactly three lines, mrzLineEngine is nil, or any per-line
// recognition call fails.
//
// It is the single seam this command exercises end to end, kept
// import-free of any terminal/flag concerns so it can be tested directly.
func runCheck(ctx context.Context, mrzEngine, vizEngine, mrzLineEngine ocr.Engine, mrzPipeline preprocess.Pipeline, lineUpscale preprocess.Stage, img image.Image, ref time.Time) (*checkResult, error) {
	mrzImg := img
	bandFound := false
	if preprocessed, perr := mrzPipeline.Apply(img); perr == nil {
		mrzImg = preprocessed
		bandFound = true
	}

	raw, perLineOK := tryPerLineRecognize(ctx, mrzLineEngine, lineUpscale, bandFound, mrzImg)
	if !perLineOK {
		fallbackImg := mrzImg
		if bandFound {
			if upscaled, uerr := applyStage(lineUpscale, mrzImg); uerr == nil {
				fallbackImg = upscaled
			}
		}
		var err error
		raw, err = mrzEngine.Recognize(ctx, fallbackImg)
		if err != nil {
			return nil, fmt.Errorf("mrzcheck: mrz ocr failed: %w", err)
		}
	}

	vizRaw, err := vizEngine.Recognize(ctx, img)
	if err != nil {
		return nil, fmt.Errorf("mrzcheck: viz ocr failed: %w", err)
	}
	var words []ocr.Word
	for _, l := range vizRaw.Lines {
		words = append(words, l.Words...)
	}
	vizFields := viz.ExtractFields(words)

	lineTexts := make([]string, len(raw.Lines))
	for i, l := range raw.Lines {
		lineTexts[i] = l.Text
	}

	candidates, adjusted, ok := mrz.SelectMRZLines(lineTexts)
	if !ok {
		return &checkResult{Raw: raw, NoLines: true, VIZ: vizFields}, nil
	}

	parsed, err := mrz.ParseTD1(candidates[0], candidates[1], candidates[2], ref)
	if err != nil {
		return &checkResult{Raw: raw, NoLines: true, VIZ: vizFields}, nil
	}

	// A padded/truncated candidate line means a character was dropped or
	// merged during OCR, which shifts every fixed-offset field after that
	// point. This can silently produce a plausible-looking but wrong field
	// value even when the checksum it happens to land on doesn't catch it,
	// so it must be surfaced regardless of individual checksum results.
	if adjusted[0] || adjusted[1] || adjusted[2] {
		parsed.Errors = append(parsed.Errors, mrz.ErrMRZLineLengthInvalid)
	}

	return &checkResult{Raw: raw, Parsed: parsed, VIZ: vizFields}, nil
}

// applyStage runs stage if non-nil, otherwise returns img unchanged with a
// nil error (so a caller can treat "no stage configured" the same as "ran
// and made no change" for control-flow purposes).
func applyStage(stage preprocess.Stage, img image.Image) (image.Image, error) {
	if stage == nil {
		return img, nil
	}
	return stage.Apply(img)
}

// tryPerLineRecognize attempts the per-line OCR path: splitting mrzImg (if
// it's an already-cropped *image.Gray band) into exactly three lines,
// upscaling and recognizing each individually through lineEngine. It
// returns ok=false (falling through to whole-block OCR) whenever the
// preconditions for a clean per-line read aren't met, rather than erroring
// — this path is an optimization attempt, not a requirement.
func tryPerLineRecognize(ctx context.Context, lineEngine ocr.Engine, lineUpscale preprocess.Stage, bandFound bool, mrzImg image.Image) (ocr.RawResult, bool) {
	if !bandFound || lineEngine == nil {
		return ocr.RawResult{}, false
	}
	gray, ok := mrzImg.(*image.Gray)
	if !ok {
		return ocr.RawResult{}, false
	}
	lineImgs, err := preprocess.SplitLines(gray)
	if err != nil || len(lineImgs) != 3 {
		return ocr.RawResult{}, false
	}

	lines := make([]ocr.Line, 0, 3)
	for _, li := range lineImgs {
		upscaled, uerr := applyStage(lineUpscale, li)
		if uerr != nil {
			return ocr.RawResult{}, false
		}
		lr, lerr := lineEngine.Recognize(ctx, upscaled)
		if lerr != nil || len(lr.Lines) == 0 {
			return ocr.RawResult{}, false
		}
		text := lr.Lines[0].Text
		for _, extra := range lr.Lines[1:] {
			text += extra.Text
		}
		lines = append(lines, ocr.Line{Text: text})
	}

	return ocr.RawResult{
		Lines:      lines,
		EngineMeta: map[string]string{"engine": lineEngine.Name(), "mode": "per-line"},
	}, true
}

// formatReport renders a checkResult as human-readable text. printPII
// controls whether actual field values are printed (gated by
// --unsafe-print-pii at the call site); when false, only booleans and
// scores are shown.
func formatReport(r *checkResult, printPII bool) string {
	var b strings.Builder

	fmt.Fprintf(&b, "engine: %s\n", r.Raw.EngineMeta["engine"])
	fmt.Fprintf(&b, "raw lines recognized: %d\n", len(r.Raw.Lines))

	if r.NoLines || r.Parsed == nil {
		fmt.Fprintf(&b, "mrz band: NOT FOUND\n")
	} else {
		p := r.Parsed
		fmt.Fprintf(&b, "mrz band: found\n")
		fmt.Fprintf(&b, "checksums: document_number=%v dob=%v expiry=%v composite=%v tc_kimlik=%v\n",
			p.Checksums.DocumentNumberValid, p.Checksums.DOBValid, p.Checksums.ExpiryValid,
			p.Checksums.CompositeValid, p.Checksums.TCKimlikValid)
		fmt.Fprintf(&b, "all_icao_valid: %v\n", p.Checksums.AllICAOValid())
		if len(p.Errors) > 0 {
			fmt.Fprintf(&b, "errors: %s\n", strings.Join(p.Errors, ", "))
		}

		if printPII {
			fmt.Fprintf(&b, "document_number: %s\n", p.MRZ.DocumentNumber)
			fmt.Fprintf(&b, "surname: %s\n", p.MRZ.Surname)
			fmt.Fprintf(&b, "given_names: %s\n", p.MRZ.GivenNames)
			fmt.Fprintf(&b, "nationality: %s\n", p.MRZ.Nationality)
			fmt.Fprintf(&b, "date_of_birth: %s\n", p.MRZ.DateOfBirth)
			fmt.Fprintf(&b, "sex: %s\n", p.MRZ.Sex)
			fmt.Fprintf(&b, "expiry_date: %s\n", p.MRZ.ExpiryDate)
			fmt.Fprintf(&b, "personal_number: %s\n", p.MRZ.PersonalNumber)
		}
	}

	if printPII {
		fmt.Fprintf(&b, "viz_surname: %s\n", r.VIZ.Surname)
		fmt.Fprintf(&b, "viz_given_names: %s\n", r.VIZ.GivenNames)
		fmt.Fprintf(&b, "viz_document_number: %s\n", r.VIZ.DocumentNumber)
		fmt.Fprintf(&b, "viz_nationality: %s\n", r.VIZ.Nationality)
		fmt.Fprintf(&b, "viz_date_of_birth: %s\n", r.VIZ.DateOfBirth)
		fmt.Fprintf(&b, "viz_sex: %s\n", r.VIZ.Sex)
		fmt.Fprintf(&b, "viz_expiry_date: %s\n", r.VIZ.ExpiryDate)
		fmt.Fprintf(&b, "viz_personal_number: %s\n", r.VIZ.PersonalNumber)
	} else {
		fmt.Fprintf(&b, "(field values hidden; pass --unsafe-print-pii to show them)\n")
	}

	return b.String()
}

// formatLabeledReport wraps formatReport with a "=== label ===" header, for
// combining multiple images (e.g. front + back) into one printed report.
func formatLabeledReport(label string, r *checkResult, printPII bool) string {
	var b strings.Builder
	fmt.Fprintf(&b, "=== %s ===\n", label)
	b.WriteString(formatReport(r, printPII))
	return b.String()
}
