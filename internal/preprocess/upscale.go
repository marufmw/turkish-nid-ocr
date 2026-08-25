package preprocess

import (
	"fmt"
	"image"
	"image/color"
)

// UpscaleStage resizes an image by a fixed factor using bilinear
// interpolation. Tesseract has an empirical DPI/x-height sweet spot; the
// eval harness can sweep this factor across the corpus to find it.
type UpscaleStage struct {
	factor float64
}

// NewUpscaleStage builds an UpscaleStage that scales both dimensions by
// factor (e.g. 2.0 doubles width and height).
func NewUpscaleStage(factor float64) UpscaleStage {
	return UpscaleStage{factor: factor}
}

func (UpscaleStage) Name() string { return "upscale" }

func (s UpscaleStage) Apply(img image.Image) (image.Image, error) {
	if s.factor <= 0 {
		return nil, fmt.Errorf("upscale: factor must be positive, got %v", s.factor)
	}

	src := img.Bounds()
	srcW, srcH := src.Dx(), src.Dy()
	dstW := int(float64(srcW) * s.factor)
	dstH := int(float64(srcH) * s.factor)

	out := image.NewGray(image.Rect(0, 0, dstW, dstH))
	for dy := 0; dy < dstH; dy++ {
		sy := (float64(dy) + 0.5) / s.factor
		for dx := 0; dx < dstW; dx++ {
			sx := (float64(dx) + 0.5) / s.factor
			out.SetGray(dx, dy, color.Gray{Y: bilinearSample(img, src, sx, sy)})
		}
	}
	return out, nil
}

// bilinearSample samples img at source coordinates (sx,sy), clamped to
// bounds, blending the four nearest pixels' luminance.
func bilinearSample(img image.Image, bounds image.Rectangle, sx, sy float64) uint8 {
	sx -= 0.5
	sy -= 0.5
	x0 := int(sx)
	y0 := int(sy)
	fx := sx - float64(x0)
	fy := sy - float64(y0)
	x0 += bounds.Min.X
	y0 += bounds.Min.Y

	c00 := luminance(img, bounds, x0, y0)
	c10 := luminance(img, bounds, x0+1, y0)
	c01 := luminance(img, bounds, x0, y0+1)
	c11 := luminance(img, bounds, x0+1, y0+1)

	top := c00*(1-fx) + c10*fx
	bottom := c01*(1-fx) + c11*fx
	v := top*(1-fy) + bottom*fy
	if v < 0 {
		v = 0
	}
	if v > 255 {
		v = 255
	}
	return uint8(v + 0.5)
}

func luminance(img image.Image, bounds image.Rectangle, x, y int) float64 {
	if x < bounds.Min.X {
		x = bounds.Min.X
	}
	if x >= bounds.Max.X {
		x = bounds.Max.X - 1
	}
	if y < bounds.Min.Y {
		y = bounds.Min.Y
	}
	if y >= bounds.Max.Y {
		y = bounds.Max.Y - 1
	}
	g := color.GrayModel.Convert(img.At(x, y)).(color.Gray)
	return float64(g.Y)
}
