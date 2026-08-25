package ocr

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"image"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// TesseractEngine shells out to the tesseract CLI as a subprocess, rather
// than using CGo bindings, to keep the memory profile predictable and match
// how the production service invokes it.
type TesseractEngine struct {
	binaryPath string
	lang       string
	psm        int
	whitelist  string
	timeout    time.Duration
}

// Option configures a TesseractEngine.
type Option func(*TesseractEngine)

// WithBinaryPath overrides the tesseract executable path (default "tesseract",
// resolved via PATH).
func WithBinaryPath(p string) Option { return func(e *TesseractEngine) { e.binaryPath = p } }

// WithLang sets the tesseract language/traineddata name (default "eng").
func WithLang(l string) Option { return func(e *TesseractEngine) { e.lang = l } }

// WithPSM sets the tesseract page segmentation mode (default 7, single line).
func WithPSM(p int) Option { return func(e *TesseractEngine) { e.psm = p } }

// WithWhitelist restricts recognition to the given character set via
// tessedit_char_whitelist.
func WithWhitelist(w string) Option { return func(e *TesseractEngine) { e.whitelist = w } }

// WithTimeout bounds how long a single tesseract invocation may run before
// being killed. Zero disables the engine's own timeout, relying solely on
// the caller's context.
func WithTimeout(d time.Duration) Option { return func(e *TesseractEngine) { e.timeout = d } }

// NewTesseractEngine builds a TesseractEngine with the given options applied
// over sane defaults (psm 7, lang eng, 30s timeout).
func NewTesseractEngine(opts ...Option) *TesseractEngine {
	e := &TesseractEngine{
		binaryPath: "tesseract",
		lang:       "eng",
		psm:        7,
		timeout:    30 * time.Second,
	}
	for _, opt := range opts {
		opt(e)
	}
	return e
}

// Name implements Engine.
func (e *TesseractEngine) Name() string { return "tesseract" }

// Recognize implements Engine by writing img to a temp PNG, invoking
// tesseract with TSV output (for per-word confidence), and parsing the
// result back into lines. The subprocess is killed if ctx is cancelled or
// the engine's own timeout elapses.
func (e *TesseractEngine) Recognize(ctx context.Context, img image.Image) (RawResult, error) {
	if e.timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, e.timeout)
		defer cancel()
	}

	dir, err := os.MkdirTemp("", "mrz-ocr-*")
	if err != nil {
		return RawResult{}, fmt.Errorf("ocr: failed to create temp dir: %w", err)
	}
	defer os.RemoveAll(dir)

	inPath := filepath.Join(dir, "input.png")
	inFile, err := os.Create(inPath)
	if err != nil {
		return RawResult{}, fmt.Errorf("ocr: failed to create input file: %w", err)
	}
	if err := png.Encode(inFile, img); err != nil {
		inFile.Close()
		return RawResult{}, fmt.Errorf("ocr: failed to encode input image: %w", err)
	}
	if err := inFile.Close(); err != nil {
		return RawResult{}, fmt.Errorf("ocr: failed to close input file: %w", err)
	}

	outBase := filepath.Join(dir, "output")
	args := []string{inPath, outBase}
	if e.psm > 0 {
		args = append(args, "--psm", strconv.Itoa(e.psm))
	}
	if e.lang != "" {
		args = append(args, "-l", e.lang)
	}
	if e.whitelist != "" {
		args = append(args, "-c", "tessedit_char_whitelist="+e.whitelist)
	}
	args = append(args, "tsv")

	cmd := exec.CommandContext(ctx, e.binaryPath, args...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return RawResult{}, fmt.Errorf("ocr: tesseract invocation failed: %w (stderr: %s)", err, strings.TrimSpace(stderr.String()))
	}

	tsvBytes, err := os.ReadFile(outBase + ".tsv")
	if err != nil {
		return RawResult{}, fmt.Errorf("ocr: failed to read tesseract tsv output: %w", err)
	}

	lines := parseTesseractTSV(tsvBytes)
	rawTextParts := make([]string, len(lines))
	for i, l := range lines {
		rawTextParts[i] = l.Text
	}

	return RawResult{
		Lines:   lines,
		RawText: strings.Join(rawTextParts, "\n"),
		EngineMeta: map[string]string{
			"engine": "tesseract",
			"psm":    strconv.Itoa(e.psm),
			"lang":   e.lang,
		},
	}, nil
}

// parseTesseractTSV parses tesseract's TSV output format, grouping level-5
// (word) rows by (block, paragraph, line) into Lines, averaging each word's
// confidence (0-100, or -1 for non-text rows) into a 0..1 line confidence.
func parseTesseractTSV(data []byte) []Line {
	type key struct{ block, par, line int }
	var order []key
	wordsByLine := map[key][]Word{}

	scanner := bufio.NewScanner(bytes.NewReader(data))
	first := true
	for scanner.Scan() {
		if first {
			first = false
			continue // header row
		}
		cols := strings.Split(scanner.Text(), "\t")
		if len(cols) < 12 {
			continue
		}
		level, err := strconv.Atoi(cols[0])
		if err != nil || level != 5 {
			continue
		}
		block, _ := strconv.Atoi(cols[2])
		par, _ := strconv.Atoi(cols[3])
		lineNum, _ := strconv.Atoi(cols[4])
		left, _ := strconv.Atoi(cols[6])
		top, _ := strconv.Atoi(cols[7])
		width, _ := strconv.Atoi(cols[8])
		height, _ := strconv.Atoi(cols[9])
		conf, _ := strconv.ParseFloat(cols[10], 64)
		text := cols[11]
		if strings.TrimSpace(text) == "" {
			continue
		}

		normConf := 0.0
		if conf >= 0 {
			normConf = conf / 100.0
		}

		k := key{block, par, lineNum}
		if _, seen := wordsByLine[k]; !seen {
			order = append(order, k)
		}
		wordsByLine[k] = append(wordsByLine[k], Word{
			Text:       text,
			Confidence: normConf,
			Left:       left,
			Top:        top,
			Width:      width,
			Height:     height,
		})
	}

	lines := make([]Line, 0, len(order))
	for _, k := range order {
		words := wordsByLine[k]
		texts := make([]string, len(words))
		sum := 0.0
		for i, w := range words {
			texts[i] = w.Text
			sum += w.Confidence
		}
		lines = append(lines, Line{
			Text:       strings.Join(texts, " "),
			Confidence: sum / float64(len(words)),
			Words:      words,
		})
	}
	return lines
}
