package preprocess

import (
	"errors"
	"image"
	"testing"
)

// recordingStage tags every pixel with a marker color so tests can verify
// stage ordering, and optionally returns a canned error.
type recordingStage struct {
	name string
	err  error
	log  *[]string
}

func (s recordingStage) Name() string { return s.name }

func (s recordingStage) Apply(img image.Image) (image.Image, error) {
	*s.log = append(*s.log, s.name)
	if s.err != nil {
		return nil, s.err
	}
	return img, nil
}

func TestPipeline_RunsStagesInOrder(t *testing.T) {
	var log []string
	p := Pipeline{
		recordingStage{name: "a", log: &log},
		recordingStage{name: "b", log: &log},
		recordingStage{name: "c", log: &log},
	}
	img := image.NewGray(image.Rect(0, 0, 4, 4))

	_, err := p.Apply(img)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	want := []string{"a", "b", "c"}
	if len(log) != len(want) {
		t.Fatalf("log = %v, want %v", log, want)
	}
	for i := range want {
		if log[i] != want[i] {
			t.Errorf("log[%d] = %q, want %q", i, log[i], want[i])
		}
	}
}

func TestPipeline_StopsAndWrapsErrorOnStageFailure(t *testing.T) {
	var log []string
	boom := errors.New("boom")
	p := Pipeline{
		recordingStage{name: "a", log: &log},
		recordingStage{name: "b", log: &log, err: boom},
		recordingStage{name: "c", log: &log},
	}
	img := image.NewGray(image.Rect(0, 0, 4, 4))

	_, err := p.Apply(img)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if !errors.Is(err, boom) {
		t.Errorf("error = %v, want wrapped %v", err, boom)
	}
	if len(log) != 2 {
		t.Errorf("log = %v, want stage c to not run after b failed", log)
	}
}

func TestPipeline_EmptyPipelineReturnsInputUnchanged(t *testing.T) {
	p := Pipeline{}
	img := image.NewGray(image.Rect(0, 0, 4, 4))

	got, err := p.Apply(img)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got != image.Image(img) {
		t.Error("empty pipeline should return the input image unchanged")
	}
}
