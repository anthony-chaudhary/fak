package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"time"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

const defaultServeTopologyKVHeads = 8

func configureServeTopologyShadow(s *gateway.Server, path *string) error {
	if path == nil || *path == "" {
		return nil
	}
	info, err := os.Stat(*path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() > 16<<20 {
		return fmt.Errorf("topology shadow: input must be a regular file of at most 16 MiB")
	}
	f, err := os.Open(*path)
	if err != nil {
		return err
	}
	defer f.Close()
	opened, err := f.Stat()
	if err != nil {
		return err
	}
	if !opened.Mode().IsRegular() || opened.Size() > 16<<20 {
		return fmt.Errorf("topology shadow: opened input is not a bounded regular file")
	}
	in, err := gateway.DecodeTopologyShadow(f)
	if err != nil {
		return err
	}
	ctrl := newServeTopologyController(in, func(rec gateway.TopologyTransitionReceipt) {
		b, err := json.Marshal(rec)
		if err == nil {
			fmt.Fprintf(os.Stderr, "fak topology-transition: %s\n", b)
		}
	})
	return s.SetTopologyShadow(in, func(r gateway.TopologyShadowReport) {
		b, err := json.Marshal(r)
		if err == nil {
			fmt.Fprintf(os.Stderr, "fak topology-shadow: %s\n", b)
		}
		_ = evaluateServeTopologyReport(context.Background(), ctrl, in, r, time.Now().UTC())
	})
}

func newServeTopologyController(in gateway.TopologyShadowInput, onReceipt func(gateway.TopologyTransitionReceipt)) *gateway.TopologyController {
	cfg := gateway.DefaultTopologyControllerConfig()
	cfg.NumKVHeads = defaultServeTopologyKVHeads
	if in.HysteresisTicks > 0 {
		cfg.MinSamples = in.HysteresisTicks
		if cfg.WindowSize < cfg.MinSamples {
			cfg.WindowSize = cfg.MinSamples
		}
	}
	if in.CooldownSeconds > 0 {
		cfg.PostSwitchCooldown = time.Duration(in.CooldownSeconds) * time.Second
	}
	cfg.Incumbent = serveTopologyIncumbentSpec(in)
	cfg.OnReceipt = onReceipt
	return gateway.NewTopologyController(cfg)
}

func serveTopologyIncumbentSpec(in gateway.TopologyShadowInput) gateway.TopologySpec {
	if in.Search.Incumbent != nil {
		for _, opt := range in.Search.Options {
			if opt.Topology.ID == in.Search.Incumbent.TopologyID {
				return gateway.TopologySpecFromRuntimeTopology(opt.Topology)
			}
		}
	}
	if len(in.Search.Options) > 0 {
		return gateway.TopologySpecFromRuntimeTopology(in.Search.Options[0].Topology)
	}
	return gateway.TopologySpec{TopologyID: "default", TP: 1, DP: 1}
}

func evaluateServeTopologyReport(ctx context.Context, ctrl *gateway.TopologyController, in gateway.TopologyShadowInput, r gateway.TopologyShadowReport, now time.Time) gateway.TopologyTransitionReceipt {
	candidate := ctrl.Incumbent()
	var predictedGain float64
	if r.Search.Chosen != nil {
		for _, opt := range in.Search.Options {
			if opt.Topology.ID == r.Search.Chosen.Config.TopologyID {
				candidate = gateway.TopologySpecFromRuntimeTopology(opt.Topology)
				break
			}
		}
		if r.Search.Incumbent != nil && r.Search.Incumbent.UsefulTokensPerSecond > 0 {
			predictedGain = (r.Search.Chosen.UsefulTokensPerSecond - r.Search.Incumbent.UsefulTokensPerSecond) / r.Search.Incumbent.UsefulTokensPerSecond
		} else if candidate != ctrl.Incumbent() && r.Search.Chosen.UsefulTokensPerSecond > 0 {
			predictedGain = r.Search.Chosen.UsefulTokensPerSecond
		}
	}
	return ctrl.Observe(ctx, gateway.TopologyObservation{
		Timestamp:     now,
		Concurrency:   r.Search.Workload.Concurrency,
		PredictedGain: predictedGain,
		Candidate:     candidate,
		Pressure:      in.Workers,
	})
}
