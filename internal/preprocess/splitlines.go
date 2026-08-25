package preprocess

import (
	"fmt"
	"image"
)

// splitRelativeThreshold is the fraction of an already-cropped band's peak
// transition density a row must reach to count as part of a text line.
// Lower than MRZBandStage's threshold since, unlike the full card, this
// input is already isolated to just the MRZ region, so there's less risk
// of a stray unrelated dark region competing for the same signal.
const splitRelativeThreshold = 0.2

// SplitLines takes an already-cropped MRZ band (as produced by
// MRZBandStage) and splits it into one image per text line, in top-to-
// bottom order, using the same light/dark transition-density signal as
// MRZBandStage but without merging across gaps — each separated run is
// its own line. This lets each MRZ line be OCR'd individually at --psm 7
// (single line mode) instead of as one multi-line block, which the ICAO
// spec suggests is more reliable per-character.
func SplitLines(gray *image.Gray) ([]*image.Gray, error) {
	b := gray.Bounds()
	w, h := b.Dx(), b.Dy()
	threshold := otsuThreshold(gray)

	rowTransitions := make([]float64, h)
	peak := 0.0
	for y := 0; y < h; y++ {
		transitions := 0
		prevDark := false
		for x := 0; x < w; x++ {
			dark := gray.GrayAt(b.Min.X+x, b.Min.Y+y).Y <= threshold
			if x > 0 && dark != prevDark {
				transitions++
			}
			prevDark = dark
		}
		rowTransitions[y] = float64(transitions) / float64(w)
		if rowTransitions[y] > peak {
			peak = rowTransitions[y]
		}
	}

	if peak == 0 {
		return nil, fmt.Errorf("split-lines: no text-like rows found")
	}
	rowThreshold := peak * splitRelativeThreshold

	type run struct{ start, end int }
	var runs []run
	inRun := false
	for y := 0; y < h; y++ {
		if rowTransitions[y] >= rowThreshold {
			if !inRun {
				runs = append(runs, run{start: y, end: y + 1})
				inRun = true
			} else {
				runs[len(runs)-1].end = y + 1
			}
		} else {
			inRun = false
		}
	}
	if len(runs) == 0 {
		return nil, fmt.Errorf("split-lines: no text-like rows found")
	}

	lines := make([]*image.Gray, 0, len(runs))
	for _, r := range runs {
		top := b.Min.Y + r.start - bandMarginPx
		bottom := b.Min.Y + r.end + bandMarginPx
		if top < b.Min.Y {
			top = b.Min.Y
		}
		if bottom > b.Max.Y {
			bottom = b.Max.Y
		}
		crop := image.Rect(b.Min.X, top, b.Max.X, bottom)
		out := image.NewGray(image.Rect(0, 0, crop.Dx(), crop.Dy()))
		for y := 0; y < crop.Dy(); y++ {
			for x := 0; x < crop.Dx(); x++ {
				out.SetGray(x, y, gray.GrayAt(crop.Min.X+x, crop.Min.Y+y))
			}
		}
		lines = append(lines, out)
	}
	return lines, nil
}
