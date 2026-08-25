package preprocess

import (
	"image"
	"image/color"
	"testing"
)

func TestGrayscaleStage_ConvertsToGrayImage(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 2, 2))
	src.Set(0, 0, color.RGBA{R: 255, G: 0, B: 0, A: 255})
	src.Set(1, 0, color.RGBA{R: 0, G: 255, B: 0, A: 255})
	src.Set(0, 1, color.RGBA{R: 0, G: 0, B: 255, A: 255})
	src.Set(1, 1, color.RGBA{R: 255, G: 255, B: 255, A: 255})

	s := GrayscaleStage{}
	out, err := s.Apply(src)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	gray, ok := out.(*image.Gray)
	if !ok {
		t.Fatalf("output type = %T, want *image.Gray", out)
	}
	if gray.Bounds() != src.Bounds() {
		t.Errorf("bounds = %v, want %v", gray.Bounds(), src.Bounds())
	}
	// White must convert to (near) white; pure red/green/blue must convert
	// to something strictly darker than white.
	white := gray.GrayAt(1, 1).Y
	if white < 250 {
		t.Errorf("white pixel converted to Y=%d, want near 255", white)
	}
	red := gray.GrayAt(0, 0).Y
	if red >= white {
		t.Errorf("red pixel Y=%d should be darker than white Y=%d", red, white)
	}
}

func TestGrayscaleStage_Name(t *testing.T) {
	if (GrayscaleStage{}).Name() != "grayscale" {
		t.Errorf("Name() = %q, want grayscale", (GrayscaleStage{}).Name())
	}
}
