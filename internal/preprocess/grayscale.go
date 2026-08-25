package preprocess

import (
	"image"
	"image/draw"
)

// GrayscaleStage converts an image to 8-bit grayscale, the input every
// other stage in this package expects.
type GrayscaleStage struct{}

func (GrayscaleStage) Name() string { return "grayscale" }

func (GrayscaleStage) Apply(img image.Image) (image.Image, error) {
	gray := image.NewGray(img.Bounds())
	draw.Draw(gray, gray.Bounds(), img, img.Bounds().Min, draw.Src)
	return gray, nil
}
