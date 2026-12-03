package com.bmwcarit.barefoot.cli;

import com.bmwcarit.barefoot.matcher.Matcher;
import com.bmwcarit.barefoot.matcher.MatcherCandidate;
import com.bmwcarit.barefoot.matcher.MatcherKState;
import com.bmwcarit.barefoot.matcher.MatcherSample;
import com.bmwcarit.barefoot.road.BfmapReader;
import com.bmwcarit.barefoot.roadmap.Road;
import com.bmwcarit.barefoot.roadmap.RoadMap;
import com.bmwcarit.barefoot.roadmap.RoadPoint;
import com.bmwcarit.barefoot.roadmap.TimePriority;
import com.bmwcarit.barefoot.scheduler.StaticScheduler;
import com.bmwcarit.barefoot.scheduler.StaticScheduler.InlineScheduler;
import com.bmwcarit.barefoot.scheduler.Task;
import com.bmwcarit.barefoot.spatial.Geography;
import com.bmwcarit.barefoot.topology.Dijkstra;
import com.esri.core.geometry.Point;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * High-throughput offline Barefoot HMM batch matcher replicating Trip.jl preprocessing.
 * Input CSV (header: id;pts) where pts is "lon,lat,tms_sec|lon,lat,tms_sec|...".
 * Output CSV (header: id;roads_rle;bf_cpath;start_frac;end_frac).
 */
public class BatchMatch {

    private static List<MatcherSample> parseAndFilterSamples(String ptsStr, double dedupDeltaSec) {
        String[] rawPts = ptsStr.split("\\|");
        int n = rawPts.length;
        if (n < 2) {
            return null;
        }
        double[] lons = new double[n];
        double[] lats = new double[n];
        double[] tms = new double[n];
        for (int i = 0; i < n; i++) {
            String[] xyz = rawPts[i].split(",");
            lons[i] = Double.parseDouble(xyz[0]);
            lats[i] = Double.parseDouble(xyz[1]);
            tms[i] = Double.parseDouble(xyz[2]);
        }

        // Trip.jl removeredundantpoints(trip, delta=10)
        List<Integer> idx = new ArrayList<>();
        idx.add(0);
        for (int i = 1; i < n; i++) {
            if (tms[i] - tms[idx.get(idx.size() - 1)] >= dedupDeltaSec) {
                idx.add(i);
            }
        }
        if (idx.size() < 2 && tms[n - 1] - tms[0] >= 1.0) {
            idx.add(n - 1);
        }

        List<MatcherSample> samples = new ArrayList<>(idx.size());
        for (int k : idx) {
            long timeMs = Math.round(tms[k] * 1000.0);
            samples.add(new MatcherSample(timeMs, new Point(lons[k], lats[k])));
        }
        return samples;
    }

    private static String formatResultRow(String id, MatcherKState state) {
        if (state == null) {
            return id + ";;;;";
        }
        List<MatcherCandidate> seq = state.sequence();
        if (seq == null || seq.isEmpty()) {
            return id + ";;;;";
        }

        StringBuilder rleSb = new StringBuilder();
        long prevRle = Long.MIN_VALUE;
        for (MatcherCandidate cand : seq) {
            long rid = cand.point().edge().base().id();
            if (rid != prevRle) {
                if (rleSb.length() > 0) {
                    rleSb.append(',');
                }
                rleSb.append(rid);
                prevRle = rid;
            }
        }

        StringBuilder cpathSb = new StringBuilder();
        long prevCp = Long.MIN_VALUE;
        for (MatcherCandidate cand : seq) {
            if (cand.transition() != null && cand.transition().route() != null
                    && cand.transition().route().size() > 0) {
                for (int i = 0; i < cand.transition().route().size(); i++) {
                    long rid = cand.transition().route().get(i).base().id();
                    if (rid != prevCp) {
                        if (cpathSb.length() > 0) {
                            cpathSb.append(',');
                        }
                        cpathSb.append(rid);
                        prevCp = rid;
                    }
                }
            } else {
                long rid = cand.point().edge().base().id();
                if (rid != prevCp) {
                    if (cpathSb.length() > 0) {
                        cpathSb.append(',');
                    }
                    cpathSb.append(rid);
                    prevCp = rid;
                }
            }
        }

        double startFrac = seq.get(0).point().fraction();
        double endFrac = seq.get(seq.size() - 1).point().fraction();
        return String.format(Locale.US, "%s;%s;%s;%.6f;%.6f",
                id, rleSb.toString(), cpathSb.toString(), startFrac, endFrac);
    }

    public static void main(String[] args) throws Exception {
        String bfmapPath = null;
        String inputCsv = null;
        String outputCsv = null;
        double sigma = 200.0;
        double lambda = 0.0;
        double radius = 50.0;
        double maxDistance = 15000.0;
        int minInterval = 1000;
        double minDistance = 0.0;
        boolean shortenTurns = true;
        double dedupDeltaSec = 10.0;
        int threads = Runtime.getRuntime().availableProcessors();
        int batchSize = 128;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--bfmap": bfmapPath = args[++i]; break;
                case "--input": inputCsv = args[++i]; break;
                case "--output": outputCsv = args[++i]; break;
                case "--sigma": sigma = Double.parseDouble(args[++i]); break;
                case "--lambda": lambda = Double.parseDouble(args[++i]); break;
                case "--radius": radius = Double.parseDouble(args[++i]); break;
                case "--max-distance": maxDistance = Double.parseDouble(args[++i]); break;
                case "--min-interval": minInterval = Integer.parseInt(args[++i]); break;
                case "--min-distance": minDistance = Double.parseDouble(args[++i]); break;
                case "--shorten-turns": shortenTurns = Boolean.parseBoolean(args[++i]); break;
                case "--dedup-delta": dedupDeltaSec = Double.parseDouble(args[++i]); break;
                case "--threads": threads = Integer.parseInt(args[++i]); break;
                case "--batch-size": batchSize = Integer.parseInt(args[++i]); break;
                default:
                    throw new IllegalArgumentException("Unknown flag: " + args[i]);
            }
        }
        if (bfmapPath == null || inputCsv == null || outputCsv == null) {
            System.err.println("Missing required --bfmap / --input / --output");
            System.exit(1);
        }

        long t0 = System.currentTimeMillis();
        RoadMap map = RoadMap.Load(new BfmapReader(bfmapPath)).construct();
        final Matcher matcher = new Matcher(
                map, new Dijkstra<Road, RoadPoint>(), new TimePriority(), new Geography());
        matcher.setSigma(sigma);
        matcher.setLambda(lambda);
        matcher.setMaxRadius(radius);
        matcher.setMaxDistance(maxDistance);
        matcher.shortenTurns(shortenTurns);

        StaticScheduler.reset(threads, 10000L);
        System.err.printf(Locale.US,
                "Loaded %s in %.2fs | threads=%d sigma=%.1f radius=%.1f maxDist=%.1f%n",
                bfmapPath, (System.currentTimeMillis() - t0) / 1000.0, threads, sigma, radius, maxDistance);

        final int fMinInterval = minInterval;
        final double fMinDistance = minDistance;
        final double fDedupDelta = dedupDeltaSec;

        long totalTrips = 0;
        long matchedTrips = 0;
        long matchStartMs = System.currentTimeMillis();

        try (BufferedReader br = new BufferedReader(
                     new InputStreamReader(new FileInputStream(inputCsv), StandardCharsets.UTF_8), 1 << 20);
             BufferedWriter bw = new BufferedWriter(
                     new OutputStreamWriter(new FileOutputStream(outputCsv), StandardCharsets.UTF_8), 1 << 20)) {
            String header = br.readLine();
            if (header == null) {
                throw new IllegalStateException("Empty input CSV: " + inputCsv);
            }
            bw.write("id;roads_rle;bf_cpath;start_frac;end_frac\n");

            List<String> ids = new ArrayList<>(batchSize);
            List<String> ptsList = new ArrayList<>(batchSize);

            String line;
            while ((line = br.readLine()) != null) {
                int sep = line.indexOf(';');
                if (sep <= 0) {
                    continue;
                }
                ids.add(line.substring(0, sep));
                ptsList.add(line.substring(sep + 1));
                if (ids.size() >= batchSize) {
                    matchedTrips += processBatch(
                            ids, ptsList, matcher, fMinDistance, fMinInterval, fDedupDelta, bw);
                    totalTrips += ids.size();
                    ids.clear();
                    ptsList.clear();
                    if (totalTrips % 20000 == 0) {
                        double sec = Math.max(0.001, (System.currentTimeMillis() - matchStartMs) / 1000.0);
                        System.err.printf(Locale.US,
                                "  matched %d/%d trips (%.1f%%) at %.1f trips/s%n",
                                matchedTrips, totalTrips, 100.0 * matchedTrips / totalTrips, totalTrips / sec);
                    }
                }
            }
            if (!ids.isEmpty()) {
                matchedTrips += processBatch(
                        ids, ptsList, matcher, fMinDistance, fMinInterval, fDedupDelta, bw);
                totalTrips += ids.size();
            }
        } finally {
            StaticScheduler.stop();
        }

        double totalSec = Math.max(0.001, (System.currentTimeMillis() - matchStartMs) / 1000.0);
        System.err.printf(Locale.US,
                "Finished %s: %d/%d matched (%.2f%%) in %.2fs (%.1f trips/s)%n",
                outputCsv, matchedTrips, totalTrips,
                totalTrips > 0 ? 100.0 * matchedTrips / totalTrips : 0.0,
                totalSec, totalTrips / totalSec);
    }

    private static int processBatch(
            final List<String> ids,
            final List<String> ptsList,
            final Matcher matcher,
            final double minDistance,
            final int minInterval,
            final double dedupDeltaSec,
            BufferedWriter bw) throws Exception {
        final int n = ids.size();
        final String[] results = new String[n];
        final boolean[] isMatched = new boolean[n];

        InlineScheduler scheduler = StaticScheduler.scheduler();
        for (int i = 0; i < n; i++) {
            final int idx = i;
            scheduler.spawn(new Task() {
                @Override
                public void run() {
                    try {
                        List<MatcherSample> samples = parseAndFilterSamples(ptsList.get(idx), dedupDeltaSec);
                        if (samples == null || samples.size() < 2) {
                            results[idx] = ids.get(idx) + ";;;;";
                            return;
                        }
                        MatcherKState state = matcher.mmatch(samples, minDistance, minInterval);
                        String row = formatResultRow(ids.get(idx), state);
                        results[idx] = row;
                        if (!row.endsWith(";;;;")) {
                            isMatched[idx] = true;
                        }
                    } catch (Exception e) {
                        results[idx] = ids.get(idx) + ";;;;";
                    }
                }
            });
        }
        if (!scheduler.sync()) {
            throw new RuntimeException("Barefoot batch scheduler failed");
        }
        int ok = 0;
        for (int i = 0; i < n; i++) {
            bw.write(results[i]);
            bw.write('\n');
            if (isMatched[i]) {
                ok++;
            }
        }
        return ok;
    }
}
