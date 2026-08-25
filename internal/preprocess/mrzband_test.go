package preprocess

import (
	"errors"
	"image"
	"image/color"
	"testing"
)

// cardWithBand builds a 200x300 mostly-white image with a dense
// "text-like" dark band (alternating dark/light columns, mimicking
// characters) occupying rows [260,290) near the bottom, and nothing dense
// elsewhere — the shape MRZBandStage is meant to find.
func cardWithBand(t *testing.T) *image.Gray {
	t.Helper()
	img := image.NewGray(image.Rect(0, 0, 200, 300))
	for y := 0; y < 300; y++ {
		for x := 0; x < 200; x++ {
			img.SetGray(x, y, color.Gray{Y: 255})
		}
	}
	for y := 260; y < 290; y++ {
		for x := 20; x < 180; x++ {
			if x%3 != 0 { // dense alternating pattern, like packed characters
				img.SetGray(x, y, color.Gray{Y: 0})
			}
		}
	}
	return img
}

// cardWithThreeLines builds a 200x300 image with three separate dense
// "text line" bands close together near the bottom (rows [250,260),
// [265,275), [280,290)), separated by blank gaps — the actual shape of a
// TD1 MRZ (3 lines with inter-line spacing), not one solid block.
func cardWithThreeLines(t *testing.T) *image.Gray {
	t.Helper()
	img := image.NewGray(image.Rect(0, 0, 200, 300))
	for y := 0; y < 300; y++ {
		for x := 0; x < 200; x++ {
			img.SetGray(x, y, color.Gray{Y: 255})
		}
	}
	for _, band := range [][2]int{{250, 260}, {265, 275}, {280, 290}} {
		for y := band[0]; y < band[1]; y++ {
			for x := 20; x < 180; x++ {
				if x%3 != 0 {
					img.SetGray(x, y, color.Gray{Y: 0})
				}
			}
		}
	}
	return img
}

func TestMRZBandStage_MergesCloseLinesIntoOneBand(t *testing.T) {
	s := MRZBandStage{}
	out, err := s.Apply(cardWithThreeLines(t))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	b := out.Bounds()
	// The crop must span all three lines (rows 250-290, a 40px range),
	// not just whichever single line happens to score highest alone.
	if b.Dy() < 35 {
		t.Errorf("crop height = %d, want at least ~40px to cover all three MRZ lines", b.Dy())
	}
}

// cardWithRealisticLineGaps mirrors the actual inter-line spacing measured
// on a real TR ID back photo: gaps between MRZ lines run about 7-7.5% of
// the search region's height. This uses a taller canvas (900px) than the
// other synthetic tests specifically so that fraction, not an absolute
// pixel count copied from a differently-scaled image, is what's under
// test — a fixed-pixel merge gap that merges lines on a small synthetic
// canvas can still be too small at real-photo resolutions.
func cardWithRealisticLineGaps(t *testing.T) *image.Gray {
	t.Helper()
	img := image.NewGray(image.Rect(0, 0, 200, 900))
	for y := 0; y < 900; y++ {
		for x := 0; x < 200; x++ {
			img.SetGray(x, y, color.Gray{Y: 255})
		}
	}
	// searchFrom = 0.4*900 = 360, regionHeight = 540; a 7.5%-of-region gap
	// is 40px, matching the real photo's measured ratio.
	for _, band := range [][2]int{{500, 520}, {560, 580}, {620, 640}} {
		for y := band[0]; y < band[1]; y++ {
			for x := 20; x < 180; x++ {
				if x%3 != 0 {
					img.SetGray(x, y, color.Gray{Y: 0})
				}
			}
		}
	}
	return img
}

func TestMRZBandStage_MergesLinesWithRealisticGapSize(t *testing.T) {
	s := MRZBandStage{}
	out, err := s.Apply(cardWithRealisticLineGaps(t))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	b := out.Bounds()
	// Must span rows 500-640 (a 140px range covering all three lines plus
	// their ~40px gaps), not just one isolated line.
	if b.Dy() < 130 {
		t.Errorf("crop height = %d, want at least ~140px to cover all three MRZ lines with realistic gap ratio", b.Dy())
	}
}

// cardWithSolidBlockAboveText builds a 200x300 image with a large solid
// black rectangle (rows [150,220), the shape of a stamp, photo silhouette,
// or ink block) and, further down, a smaller but text-like alternating
// band (rows [260,290)) — the actual real-world failure: raw ink density
// alone can't tell a solid block from text, since the block is darker.
func cardWithSolidBlockAboveText(t *testing.T) *image.Gray {
	t.Helper()
	img := image.NewGray(image.Rect(0, 0, 200, 300))
	for y := 0; y < 300; y++ {
		for x := 0; x < 200; x++ {
			img.SetGray(x, y, color.Gray{Y: 255})
		}
	}
	for y := 150; y < 220; y++ {
		for x := 20; x < 180; x++ {
			img.SetGray(x, y, color.Gray{Y: 0}) // solid, no transitions
		}
	}
	for y := 260; y < 290; y++ {
		for x := 20; x < 180; x++ {
			if x%3 != 0 { // alternating, text-like
				img.SetGray(x, y, color.Gray{Y: 0})
			}
		}
	}
	return img
}

func TestMRZBandStage_PrefersTextLikeBandOverSolidBlock(t *testing.T) {
	s := MRZBandStage{}
	out, err := s.Apply(cardWithSolidBlockAboveText(t))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	b := out.Bounds()
	// The crop must land on the text-like band (~30-40px tall with margin),
	// not the much larger 70px solid block.
	if b.Dy() > 50 {
		t.Errorf("crop height = %d, want the smaller text-like band (~30-40px), not the 70px solid block", b.Dy())
	}
}

func TestMRZBandStage_CropsToTheDenseBand(t *testing.T) {
	s := MRZBandStage{}
	out, err := s.Apply(cardWithBand(t))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	b := out.Bounds()
	// The crop should be tight-ish around rows [260,290) and not include
	// most of the blank upper 260 rows.
	if b.Dy() > 100 {
		t.Errorf("crop height = %d, want well under the full 300px image", b.Dy())
	}
	if b.Dy() < 20 {
		t.Errorf("crop height = %d, want at least covering the ~30px band", b.Dy())
	}
}

func TestMRZBandStage_ReturnsErrNotFoundOnBlankImage(t *testing.T) {
	blank := image.NewGray(image.Rect(0, 0, 200, 300))
	for y := 0; y < 300; y++ {
		for x := 0; x < 200; x++ {
			blank.SetGray(x, y, color.Gray{Y: 255})
		}
	}
	s := MRZBandStage{}
	_, err := s.Apply(blank)
	if !errors.Is(err, ErrBandNotFound) {
		t.Errorf("error = %v, want ErrBandNotFound", err)
	}
}

func TestMRZBandStage_RejectsNonGrayInput(t *testing.T) {
	s := MRZBandStage{}
	_, err := s.Apply(image.NewRGBA(image.Rect(0, 0, 4, 4)))
	if err == nil {
		t.Fatal("expected error for non-grayscale input, got nil")
	}
}

func TestMRZBandStage_Name(t *testing.T) {
	if (MRZBandStage{}).Name() != "mrz-band" {
		t.Errorf("Name() = %q, want mrz-band", (MRZBandStage{}).Name())
	}
}
