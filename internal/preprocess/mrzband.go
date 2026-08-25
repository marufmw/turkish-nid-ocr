package preprocess

import (
	"errors"
	"fmt"
	"image"
)

// ErrBandNotFound is returned by MRZBandStage when no row range in the
// image looks like a dense, uniform text band. This is a distinct failure
// mode from "found a band but read it badly" and should be logged/counted
// separately in the eval harness.
var ErrBandNotFound = errors.New("preprocess: mrz band not found")

// MRZBandStage locates the densest horizontal band of dark content in the
// bottom portion of the image — the shape of a TD1 MRZ (a wide, flat,
// densely and uniformly packed block of characters) — and crops to it with
// a small margin. It requires a grayscale input.
type MRZBandStage struct{}

func (MRZBandStage) Name() string { return "mrz-band" }

const (
	// searchFromFraction restricts the search to the bottom portion of the
	// image, since a TD1 MRZ sits at the bottom of the card.
	searchFromFraction = 0.4
	// minBandFraction/maxBandFraction bound a plausible MRZ band height
	// relative to the search region, so a single dense text line or the
	// whole busy image can't be mistaken for the 3-line MRZ block.
	minBandFraction = 0.03
	maxBandFraction = 0.5
	// relativeTransitionThreshold is the fraction of the search region's
	// peak transition density a row must reach to count toward a candidate
	// band, adapting to each image rather than assuming a fixed scale.
	relativeTransitionThreshold = 0.25
	bandMarginPx                = 4
	// lineMergeGapFraction bounds how large a low-density gap between two
	// dense runs can be while still being treated as inter-line spacing
	// within the same MRZ block, relative to the search region height.
	// Measured against a real TR ID back photo (582px tall card, ~24-26px
	// gaps between MRZ lines out of a ~350px search region, i.e. ~0.07-0.075)
	// with margin.
	lineMergeGapFraction = 0.12
)

func (MRZBandStage) Apply(img image.Image) (image.Image, error) {
	gray, ok := img.(*image.Gray)
	if !ok {
		return nil, fmt.Errorf("mrz-band: input must be *image.Gray, got %T (run grayscale stage first)", img)
	}

	b := gray.Bounds()
	w, h := b.Dx(), b.Dy()
	threshold := otsuThreshold(gray)

	// rowTransitions scores each row by how many times it switches between
	// dark and light, not by raw ink coverage. Text is characterized by
	// frequent transitions (character strokes and gaps); a solid block
	// (stamp, photo silhouette, ink fill) is just as dark but has almost
	// none, so raw density alone can't tell them apart.
	rowTransitions := make([]float64, h)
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
	}

	searchFrom := int(float64(h) * searchFromFraction)
	regionHeight := h - searchFrom
	minBand := int(float64(regionHeight) * minBandFraction)
	if minBand < 1 {
		minBand = 1
	}
	maxBand := int(float64(regionHeight) * maxBandFraction)
	// A TD1 MRZ is 3 lines separated by inter-line whitespace, which drops
	// below densityThreshold between lines and would otherwise fragment the
	// block into one run per line. Runs separated by no more than this gap
	// are merged before scoring, so the whole 3-line block is considered as
	// one candidate rather than just its single densest line.
	lineMergeGap := int(float64(regionHeight) * lineMergeGapFraction)
	if lineMergeGap < 2 {
		lineMergeGap = 2
	}

	peakTransitions := 0.0
	for y := searchFrom; y < h; y++ {
		if rowTransitions[y] > peakTransitions {
			peakTransitions = rowTransitions[y]
		}
	}
	transitionThreshold := peakTransitions * relativeTransitionThreshold

	type run struct{ start, end int }
	var runs []run
	for y := searchFrom; y < h; y++ {
		if rowTransitions[y] < transitionThreshold {
			continue
		}
		if len(runs) > 0 && y-runs[len(runs)-1].end <= lineMergeGap {
			runs[len(runs)-1].end = y + 1
		} else {
			runs = append(runs, run{start: y, end: y + 1})
		}
	}

	bestStart, bestEnd, bestScore := -1, -1, -1.0
	for _, r := range runs {
		if r.end-r.start < minBand || r.end-r.start > maxBand {
			continue
		}
		sum := 0.0
		for y := r.start; y < r.end; y++ {
			sum += rowTransitions[y]
		}
		// Score by total accumulated transitions rather than the average,
		// so a merged multi-line block (more total character strokes) is
		// preferred over a single very dense line.
		if sum > bestScore {
			bestScore = sum
			bestStart, bestEnd = r.start, r.end
		}
	}

	if bestStart == -1 {
		return nil, ErrBandNotFound
	}

	top := b.Min.Y + bestStart - bandMarginPx
	bottom := b.Min.Y + bestEnd + bandMarginPx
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
	return out, nil
}
