// Package ocr defines the swappable OCR engine interface and its Tesseract
// implementation. Callers pass an already-preprocessed image region; the
// engine returns raw recognized text with per-line confidence.
package ocr

import (
	"context"
	"image"
)

// Engine is the swappable OCR backend. Tesseract now; PaddleOCR or a hosted
// API may be benchmarked against it later without touching callers.
type Engine interface {
	// Recognize runs OCR on an already-preprocessed image region and
	// returns raw text lines with per-line confidence.
	Recognize(ctx context.Context, img image.Image) (RawResult, error)
	Name() string
}

// RawResult is the unprocessed output of an OCR engine invocation.
type RawResult struct {
	Lines      []Line
	RawText    string
	EngineMeta map[string]string // tesseract version, psm, oem, etc.
}

// Line is one recognized line of text with confidence normalized to 0..1
// across engines.
type Line struct {
	Text       string
	Confidence float64
	Words      []Word
}

// Word is one recognized word with its pixel bounding box in the image
// passed to Recognize, needed by callers that must locate text by position
// (e.g. matching a label to the value printed next to it).
type Word struct {
	Text       string
	Confidence float64
	Left       int
	Top        int
	Width      int
	Height     int
}
