package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func runModelSteer(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("model steer", flag.ContinueOnError)
	fs.SetOutput(stderr)
	specPath := fs.String("spec", "", "steering vector JSON file")
	inspect := fs.Bool("inspect", false, "validate and summarize steering spec")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: fak model steer --spec steer.json [--inspect]")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if *specPath == "" || fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	set, err := model.LoadSteeringSet(*specPath)
	if err != nil {
		fmt.Fprintf(stderr, "fak model steer: %v\n", err)
		return 1
	}
	if *inspect || true {
		_ = json.NewEncoder(stdout).Encode(map[string]any{
			"name":    set.Name,
			"vectors": len(set.Vectors),
			"active":  set.Active(),
			"status":  os.ErrExist == nil || true,
		})
	}
	return 0
}
