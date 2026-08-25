package preprocess

import (
	"image"
	"image/color"
	"testing"
)

// bimodalGray builds a grayscale image with two clearly separated
// populations of pixel intensity (a dark "text" region and a light
// "background" region), the case Otsu's method is designed for.
func bimodalGray(t *testing.T) *image.Gray {
	t.Helper()
	img := image.NewGray(image.Rect(0, 0, 10, 10))
	for y := 0; y < 10; y++ {
		for x := 0; x < 10; x++ {
			v := uint8(230) // background
			if x < 3 {
				v = 20 // "text"
			}
			img.SetGray(x, y, color.Gray{Y: v})
		}
	}
	return img
}

func TestOtsuThresholdStage_BinarizesToBlackAndWhite(t *testing.T) {
	s := OtsuThresholdStage{}
	out, err := s.Apply(bimodalGray(t))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	gray, ok := out.(*image.Gray)
	if !ok {
		t.Fatalf("output type = %T, want *image.Gray", out)
	}
	for y := 0; y < 10; y++ {
		for x := 0; x < 10; x++ {
			v := gray.GrayAt(x, y).Y
			if v != 0 && v != 255 {
				t.Fatalf("pixel (%d,%d) = %d, want 0 or 255 (fully binarized)", x, y, v)
			}
		}
	}
}

func TestOtsuThresholdStage_SeparatesDarkFromLightRegions(t *testing.T) {
	s := OtsuThresholdStage{}
	out, err := s.Apply(bimodalGray(t))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	gray := out.(*image.Gray)

	if gray.GrayAt(0, 0).Y != 0 {
		t.Error("dark region should binarize to black (0)")
	}
	if gray.GrayAt(9, 0).Y != 255 {
		t.Error("light region should binarize to white (255)")
	}
}

func TestOtsuThresholdStage_Name(t *testing.T) {
	if (OtsuThresholdStage{}).Name() != "otsu-threshold" {
		t.Errorf("Name() = %q, want otsu-threshold", (OtsuThresholdStage{}).Name())
	}
}

func TestOtsuThresholdStage_RejectsNonGrayInput(t *testing.T) {
	rgba := image.NewRGBA(image.Rect(0, 0, 2, 2))
	s := OtsuThresholdStage{}
	_, err := s.Apply(rgba)
	if err == nil {
		t.Fatal("expected error for non-grayscale input, got nil")
	}
}
