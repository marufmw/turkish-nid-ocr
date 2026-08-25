package preprocess

import (
	"fmt"
	"image"
	"image/color"
)

// OtsuThresholdStage binarizes a grayscale image using Otsu's method: it
// picks the threshold that minimizes intra-class intensity variance
// between the resulting foreground and background pixel populations,
// computed from the image's own histogram rather than a fixed constant.
type OtsuThresholdStage struct{}

func (OtsuThresholdStage) Name() string { return "otsu-threshold" }

func (OtsuThresholdStage) Apply(img image.Image) (image.Image, error) {
	gray, ok := img.(*image.Gray)
	if !ok {
		return nil, fmt.Errorf("otsu-threshold: input must be *image.Gray, got %T (run grayscale stage first)", img)
	}

	threshold := otsuThreshold(gray)

	out := image.NewGray(gray.Bounds())
	b := gray.Bounds()
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			v := uint8(255)
			if gray.GrayAt(x, y).Y <= threshold {
				v = 0
			}
			out.SetGray(x, y, color.Gray{Y: v})
		}
	}
	return out, nil
}

// otsuThreshold computes the Otsu threshold for gray via exhaustive search
// over the 256-bin histogram, maximizing inter-class variance (equivalent
// to minimizing intra-class variance).
func otsuThreshold(gray *image.Gray) uint8 {
	var hist [256]int
	b := gray.Bounds()
	total := 0
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			hist[gray.GrayAt(x, y).Y]++
			total++
		}
	}
	if total == 0 {
		return 128
	}

	var sumAll float64
	for i, c := range hist {
		sumAll += float64(i * c)
	}

	var sumB, weightB float64
	var bestThreshold uint8
	bestVariance := -1.0

	for t := 0; t < 256; t++ {
		weightB += float64(hist[t])
		if weightB == 0 {
			continue
		}
		weightF := float64(total) - weightB
		if weightF == 0 {
			break
		}
		sumB += float64(t * hist[t])
		meanB := sumB / weightB
		meanF := (sumAll - sumB) / weightF

		variance := weightB * weightF * (meanB - meanF) * (meanB - meanF)
		if variance > bestVariance {
			bestVariance = variance
			bestThreshold = uint8(t)
		}
	}
	return bestThreshold
}
