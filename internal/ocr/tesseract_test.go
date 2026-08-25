package ocr

import (
	"context"
	"image"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// renderTextPNG uses the system ImageMagick `convert` binary (present in
// this dev environment, not a Go dependency) to render known text into a
// PNG, then decodes it back into an image.Image for the engine to consume.
// This keeps OCR tests exercising the real Tesseract binary against
// deterministic, synthetic, offline-generated text rather than needing
// bundled font files or real document images.
func renderTextPNG(t *testing.T, text string) image.Image {
	t.Helper()
	if _, err := exec.LookPath("convert"); err != nil {
		t.Skip("ImageMagick 'convert' not available, skipping")
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "text.png")
	cmd := exec.Command("convert",
		"-background", "white",
		"-fill", "black",
		"-pointsize", "48",
		"-gravity", "center",
		"label:"+text,
		path,
	)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("convert failed: %v\n%s", err, out)
	}

	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("failed to open rendered image: %v", err)
	}
	defer f.Close()

	img, err := png.Decode(f)
	if err != nil {
		t.Fatalf("failed to decode rendered image: %v", err)
	}
	return img
}

func TestTesseractEngine_RecognizesRenderedText(t *testing.T) {
	if _, err := exec.LookPath("tesseract"); err != nil {
		t.Skip("tesseract not available, skipping")
	}
	img := renderTextPNG(t, "HELLO WORLD")

	e := NewTesseractEngine()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	got, err := e.Recognize(ctx, img)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(strings.ToUpper(got.RawText), "HELLO") {
		t.Errorf("RawText = %q, want it to contain HELLO", got.RawText)
	}
	if len(got.Lines) == 0 {
		t.Error("Lines is empty, want at least one recognized line")
	}
	for _, l := range got.Lines {
		if l.Confidence < 0 || l.Confidence > 1 {
			t.Errorf("Line %q Confidence = %v, want in [0,1]", l.Text, l.Confidence)
		}
	}
}

func TestTesseractEngine_RecognizesWordBoundingBoxes(t *testing.T) {
	if _, err := exec.LookPath("tesseract"); err != nil {
		t.Skip("tesseract not available, skipping")
	}
	img := renderTextPNG(t, "HELLO WORLD")

	e := NewTesseractEngine()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	got, err := e.Recognize(ctx, img)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(got.Lines) == 0 {
		t.Fatal("Lines is empty")
	}
	words := got.Lines[0].Words
	if len(words) < 2 {
		t.Fatalf("got %d words, want at least 2 (HELLO, WORLD)", len(words))
	}
	for _, w := range words {
		if w.Width <= 0 || w.Height <= 0 {
			t.Errorf("word %q has non-positive box: %+v", w.Text, w)
		}
	}
	// "HELLO" was rendered left of "WORLD".
	if words[0].Left >= words[1].Left {
		t.Errorf("word order/positions look wrong: %+v then %+v", words[0], words[1])
	}
}

func TestTesseractEngine_Name(t *testing.T) {
	e := NewTesseractEngine()
	if e.Name() != "tesseract" {
		t.Errorf("Name() = %q, want %q", e.Name(), "tesseract")
	}
}

func TestTesseractEngine_ContextCancellationReturnsError(t *testing.T) {
	if _, err := exec.LookPath("tesseract"); err != nil {
		t.Skip("tesseract not available, skipping")
	}
	img := renderTextPNG(t, "HELLO WORLD")

	e := NewTesseractEngine()
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // already cancelled

	_, err := e.Recognize(ctx, img)
	if err == nil {
		t.Fatal("expected error for cancelled context, got nil")
	}
}

func TestTesseractEngine_InvalidBinaryPathReturnsWrappedError(t *testing.T) {
	img := renderTextPNG(t, "HELLO")

	e := NewTesseractEngine(WithBinaryPath("/nonexistent/tesseract-binary"))
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	_, err := e.Recognize(ctx, img)
	if err == nil {
		t.Fatal("expected error for missing binary, got nil")
	}
}
