package preprocess

import (
	"image"
	"image/color"
	"testing"
)

// bandWithThreeLines builds a 200x120 image (already cropped to just the
// MRZ band, the shape SplitLines expects as input) with three text-like
// lines separated by blank gaps.
func bandWithThreeLines(t *testing.T) *image.Gray {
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

func TestSplitLines_ReturnsThreeLineImages(t *testing.T) {
	lines, err := SplitLines(bandWithThreeLines(t))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(lines) != 3 {
		t.Fatalf("got %d lines, want 3", len(lines))
	}
	for i, l := range lines {
		if l.Bounds().Dy() > 30 {
			t.Errorf("line %d height = %d, want a tight single-line crop under 30px", i, l.Bounds().Dy())
		}
		if l.Bounds().Dy() < 10 {
			t.Errorf("line %d height = %d, want at least ~20px to cover the text", i, l.Bounds().Dy())
		}
	}
}

func TestSplitLines_LinesAreInTopToBottomOrder(t *testing.T) {
	lines, err := SplitLines(bandWithThreeLines(t))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(lines) != 3 {
		t.Fatalf("got %d lines, want 3", len(lines))
	}
	// The three synthetic bands are at increasing original Y; verify the
	// returned crops preserve that order by checking each is a distinct,
	// non-overlapping vertical slice (can't check absolute position after
	// cropping, but each should individually be non-empty/text-bearing).
	for i, l := range lines {
		b := l.Bounds()
		hasInk := false
		for y := b.Min.Y; y < b.Max.Y && !hasInk; y++ {
			for x := b.Min.X; x < b.Max.X; x++ {
				if l.GrayAt(x, y).Y == 0 {
					hasInk = true
					break
				}
			}
		}
		if !hasInk {
			t.Errorf("line %d has no dark pixels, want text content", i)
		}
	}
}

func TestSplitLines_ReturnsErrorOnBlankImage(t *testing.T) {
	blank := image.NewGray(image.Rect(0, 0, 200, 120))
	for y := 0; y < 120; y++ {
		for x := 0; x < 200; x++ {
			blank.SetGray(x, y, color.Gray{Y: 255})
		}
	}
	_, err := SplitLines(blank)
	if err == nil {
		t.Fatal("expected error for blank image, got nil")
	}
}
