package magicnum

type Category string

const (
	CategoryTimeoutDuration Category = "timeout_duration"
	CategoryRetryBackoff    Category = "retry_backoff"
	CategoryCapacityBudget  Category = "capacity_budget"
	CategoryThresholdWeight Category = "threshold_weight"
	CategoryPortNetwork     Category = "port_network"
	CategoryOtherMagic      Category = "other_magic"
)

type RepoSpec struct {
	Name string
	Root string
}

type Options struct {
	Repos        []RepoSpec
	MinDuplicate int
}

type Finding struct {
	Repo     string   `json:"repo"`
	Package  string   `json:"package"`
	File     string   `json:"file"`
	Line     int      `json:"line"`
	Column   int      `json:"column"`
	Literal  string   `json:"literal"`
	Kind     string   `json:"kind"`
	Category Category `json:"category"`
	Context  string   `json:"context"`
}

type DuplicateLiteral struct {
	Literal  string   `json:"literal"`
	Category Category `json:"category"`
	Count    int      `json:"count"`
	Repos    []string `json:"repos"`
	Packages []string `json:"packages"`
	Sample   string   `json:"sample"`
}

type PackageSummary struct {
	Repo       string           `json:"repo"`
	Package    string           `json:"package"`
	Total      int              `json:"total"`
	ByCategory map[Category]int `json:"by_category"`
}

type RepoSummary struct {
	Repo       string           `json:"repo"`
	Total      int              `json:"total"`
	Packages   int              `json:"packages"`
	ByCategory map[Category]int `json:"by_category"`
}

type Summary struct {
	TotalFindings int              `json:"total_findings"`
	TotalFiles    int              `json:"total_files"`
	TotalPackages int              `json:"total_packages"`
	ByCategory    map[Category]int `json:"by_category"`
}

type Report struct {
	Summary    Summary            `json:"summary"`
	Repos      []RepoSummary      `json:"repos"`
	Packages   []PackageSummary   `json:"packages"`
	Duplicates []DuplicateLiteral `json:"duplicates"`
	Findings   []Finding          `json:"findings"`
}
