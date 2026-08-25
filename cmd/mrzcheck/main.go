// Command mrzcheck runs OCR + TD1 MRZ parsing against a single image and
// prints a human-readable report, for eyeballing individual results during
// development. See cmd/mrzbench for corpus-wide evaluation.
package main

import (
	"context"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"time"

	"github.com/marufmw/turkish-nid-ocr/internal/ocr"
	"github.com/marufmw/turkish-nid-ocr/internal/preprocess"
)

func main() {
	imagePath := flag.String("image", "", "path to a single image file to check")
	frontPath := flag.String("front", "", "path to the front-of-card image (TR ID fronts have no MRZ; expect NOT FOUND)")
	backPath := flag.String("back", "", "path to the back-of-card image (the MRZ lives here on a TR ID)")
	psm := flag.Int("psm", 3, "tesseract page segmentation mode (3=auto full-page, 7=single line for pre-cropped MRZ strips)")
	lang := flag.String("lang", "eng", "tesseract language/traineddata")
	whitelist := flag.String("whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<", "tessedit_char_whitelist")
	timeout := flag.Duration("timeout", 30*time.Second, "per-invocation tesseract timeout")
	unsafePrintPII := flag.Bool("unsafe-print-pii", false, "print recovered MRZ field values (off by default)")
	doPreprocess := flag.Bool("preprocess", true, "crop to the MRZ band and binarize before MRZ OCR (falls back to the full image if no band is found)")
	upscaleFactor := flag.Float64("upscale", 3.0, "upscale factor applied before OCR")
	perLine := flag.Bool("per-line", true, "split the cropped band into individual lines and OCR each at --psm 7, falling back to whole-block OCR if splitting doesn't yield exactly 3 lines")
	linePSM := flag.Int("line-psm", 7, "tesseract page segmentation mode used for per-line OCR")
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

	// mrzEngine restricts recognition to the MRZ character set, which is
	// exactly what breaks VIZ label text (lowercase, "/", ".", etc.), so
	// vizEngine runs the same page unrestricted.
	mrzEngine := ocr.NewTesseractEngine(
		ocr.WithPSM(*psm),
		ocr.WithLang(*lang),
		ocr.WithWhitelist(*whitelist),
		ocr.WithTimeout(*timeout),
	)
	vizEngine := ocr.NewTesseractEngine(
		ocr.WithPSM(*psm),
		ocr.WithLang(*lang),
		ocr.WithTimeout(*timeout),
	)
	// mrzLineEngine is used for per-line OCR (see runCheck): --psm 7 treats
	// its input as a single line, so it must not be reused for the
	// whole-block fallback path.
	var mrzLineEngine ocr.Engine
	if *perLine {
		mrzLineEngine = ocr.NewTesseractEngine(
			ocr.WithPSM(*linePSM),
			ocr.WithLang(*lang),
			ocr.WithWhitelist(*whitelist),
			ocr.WithTimeout(*timeout),
		)
	}

	// mrzPipeline crops to the MRZ band and binarizes, but deliberately
	// does not upscale: the per-line path needs to run SplitLines on the
	// band at native resolution first, then upscale each line separately.
	// lineUpscale is applied explicitly wherever it's actually needed
	// (once per split line, or once on the whole band for the fallback
	// path) so both paths share the same upscale factor without either
	// double-applying it.
	var mrzPipeline preprocess.Pipeline
	var lineUpscale preprocess.Stage
	if *doPreprocess {
		mrzPipeline = preprocess.Pipeline{
			preprocess.GrayscaleStage{},
			preprocess.MRZBandStage{},
			preprocess.OtsuThresholdStage{},
		}
		lineUpscale = preprocess.NewUpscaleStage(*upscaleFactor)
	}

	exitCode := 0
	for i, t := range targets {
		if i > 0 {
			fmt.Println()
		}
		img, err := loadImage(t.path)
		if err != nil {
			fmt.Fprintf(os.Stderr, "mrzcheck: %s: %v\n", t.label, err)
			exitCode = 1
			continue
		}

		ctx, cancel := context.WithTimeout(context.Background(), *timeout+5*time.Second)
		result, err := runCheck(ctx, mrzEngine, vizEngine, mrzLineEngine, mrzPipeline, lineUpscale, img, time.Now())
		cancel()
		if err != nil {
			fmt.Fprintf(os.Stderr, "mrzcheck: %s: %v\n", t.label, err)
			exitCode = 1
			continue
		}

		fmt.Print(formatLabeledReport(t.label, result, *unsafePrintPII))
	}
	os.Exit(exitCode)
}

func loadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("failed to open image: %w", err)
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("failed to decode image: %w", err)
	}
	return img, nil
}
