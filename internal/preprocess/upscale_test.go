package preprocess

import (
	"image"
	"image/color"
	"testing"
)

func TestUpscaleStage_ScalesDimensionsByFactor(t *testing.T) {
	src := image.NewGray(image.Rect(0, 0, 10, 20))
	s := NewUpscaleStage(2.0)

	out, err := s.Apply(src)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	b := out.Bounds()
	if b.Dx() != 20 || b.Dy() != 40 {
		t.Errorf("output size = %dx%d, want 20x40", b.Dx(), b.Dy())
	}
}

func TestUpscaleStage_PreservesSolidColor(t *testing.T) {
	src := image.NewGray(image.Rect(0, 0, 4, 4))
	for y := 0; y < 4; y++ {
		for x := 0; x < 4; x++ {
			src.SetGray(x, y, color.Gray{Y: 100})
		}
	}
	s := NewUpscaleStage(3.0)

	out, err := s.Apply(src)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	gray := out.(*image.Gray)
	// A uniform source must upscale to a uniform result (interpolation of
	// identical neighbors should not introduce artifacts).
	for y := 0; y < gray.Bounds().Dy(); y++ {
		for x := 0; x < gray.Bounds().Dx(); x++ {
			if v := gray.GrayAt(x, y).Y; v != 100 {
				t.Fatalf("pixel (%d,%d) = %d, want 100", x, y, v)
			}
		}
	}
}

func TestUpscaleStage_RejectsNonPositiveFactor(t *testing.T) {
	s := NewUpscaleStage(0)
	_, err := s.Apply(image.NewGray(image.Rect(0, 0, 2, 2)))
	if err == nil {
		t.Fatal("expected error for non-positive factor, got nil")
	}
}

func TestUpscaleStage_Name(t *testing.T) {
	if NewUpscaleStage(2.0).Name() != "upscale" {
		t.Errorf("Name() = %q, want upscale", NewUpscaleStage(2.0).Name())
	}
}
