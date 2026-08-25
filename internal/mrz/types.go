package mrz

// Status is the outcome of MRZ extraction and validation, as agreed in the
// production webhook contract. Do not add values without updating the NestJS
// side.
type Status string

const (
	StatusVerified    Status = "verified"
	StatusNeedsReview Status = "needs_review"
	StatusFailed      Status = "failed"
)

// MRZ holds the parsed and validated fields of a TD1 machine readable zone.
// Field layout matches the production webhook contract exactly.
type MRZ struct {
	DocumentNumber string `json:"document_number"`
	Surname        string `json:"surname"`
	GivenNames     string `json:"given_names"`
	Nationality    string `json:"nationality"`
	DateOfBirth    string `json:"date_of_birth"` // YYYY-MM-DD
	Sex            string `json:"sex"`           // M | F | X
	ExpiryDate     string `json:"expiry_date"`   // YYYY-MM-DD
	PersonalNumber string `json:"personal_number"`
	ChecksumValid  bool   `json:"checksum_valid"`
}

// Result is the top-level OCR verification outcome, as agreed in the
// production webhook contract. MRZ is a pointer so a failed result
// serializes as "mrz": null. Errors must never be nil so it serializes as
// [] rather than null.
type Result struct {
	Status       Status   `json:"status"`
	Confidence   float64  `json:"confidence"`
	ProcessingMS int64    `json:"processing_ms"`
	MRZ          *MRZ     `json:"mrz"`
	Errors       []string `json:"errors"`
}

// Closed vocabulary of error codes. Add to this list only deliberately.
const (
	ErrMRZLinesNotDetected  = "mrz_lines_not_detected"
	ErrMRZChecksumMismatch  = "mrz_checksum_mismatch"
	ErrMRZLineLengthInvalid = "mrz_line_length_invalid"
	ErrLowConfidence        = "low_confidence"
	ErrOCREngineError       = "ocr_engine_error"
)
