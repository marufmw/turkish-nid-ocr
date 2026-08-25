// Package preprocess implements the image preprocessing pipeline: an
// ordered sequence of Stages transforming a raw photo into something
// closer to what Tesseract reads reliably (cropped to the MRZ band,
// binarized, upscaled, etc). Pipelines are configurable from the CLI so
// different orderings/stage sets can be A/B'd against the corpus.
package preprocess

import (
	"fmt"
	"image"
)

// Stage is one transformation. Pipelines are ordered slices of these so
// configurations can be A/B'd from the command line.
type Stage interface {
	Apply(image.Image) (image.Image, error)
	Name() string
}

// Pipeline is an ordered sequence of Stages, applied left to right.
type Pipeline []Stage

// Apply runs every stage in order, feeding each stage's output to the next.
// It stops and returns a wrapped error at the first stage that fails.
func (p Pipeline) Apply(img image.Image) (image.Image, error) {
	for _, s := range p {
		out, err := s.Apply(img)
		if err != nil {
			return nil, fmt.Errorf("preprocess: stage %q failed: %w", s.Name(), err)
		}
		img = out
	}
	return img, nil
}
