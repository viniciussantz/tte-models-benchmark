package com.bmwcarit.barefoot.cli;

import com.bmwcarit.barefoot.road.BaseRoad;
import com.bmwcarit.barefoot.road.BfmapWriter;
import com.esri.core.geometry.Geometry;
import com.esri.core.geometry.GeometryEngine;
import com.esri.core.geometry.Polyline;
import com.esri.core.geometry.WktImportFlags;
import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

/**
 * Build a Barefoot .bfmap binary file directly from a directed edges TSV and road-types.json.
 * TSV columns (no header): fid \t u \t v \t length_m \t highway \t maxspeed \t wkt_linestring
 */
public class BuildBfmap {

    private static final class RoadTypeSpec {
        final short classId;
        final float priority;
        final float maxspeed;

        RoadTypeSpec(short classId, float priority, float maxspeed) {
            this.classId = classId;
            this.priority = priority;
            this.maxspeed = maxspeed;
        }
    }

    private static Map<String, RoadTypeSpec> loadRoadTypes(String jsonPath) throws Exception {
        StringBuilder sb = new StringBuilder();
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(new FileInputStream(jsonPath), StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                sb.append(line);
            }
        }
        Map<String, RoadTypeSpec> map = new HashMap<>();
        JSONObject root = new JSONObject(sb.toString());
        JSONArray tags = root.getJSONArray("tags");
        for (int i = 0; i < tags.length(); i++) {
            JSONArray values = tags.getJSONObject(i).getJSONArray("values");
            for (int j = 0; j < values.length(); j++) {
                JSONObject v = values.getJSONObject(j);
                map.put(
                        v.getString("name"),
                        new RoadTypeSpec(
                                (short) v.getInt("id"),
                                (float) v.getDouble("priority"),
                                (float) v.getDouble("maxspeed")
                        )
                );
            }
        }
        return map;
    }

    private static RoadTypeSpec resolveType(String rawHighway, Map<String, RoadTypeSpec> map) {
        RoadTypeSpec fallback = map.getOrDefault("unclassified", new RoadTypeSpec((short) 117, 3.0f, 50.0f));
        if (rawHighway == null || rawHighway.isEmpty()) {
            return fallback;
        }
        String cleaned = rawHighway.replace("[", "").replace("]", "")
                .replace("'", "").replace("\"", "").trim();
        for (String token : cleaned.split(",")) {
            String key = token.trim();
            if (map.containsKey(key)) {
                return map.get(key);
            }
        }
        return fallback;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.err.println("Usage: BuildBfmap <edges.tsv> <road-types.json> <out.bfmap>");
            System.exit(1);
        }
        String edgesTsv = args[0];
        String roadTypesJson = args[1];
        String outBfmap = args[2];

        Map<String, RoadTypeSpec> roadTypes = loadRoadTypes(roadTypesJson);
        BfmapWriter writer = new BfmapWriter(outBfmap);
        writer.open();

        long count = 0;
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(new FileInputStream(edgesTsv), StandardCharsets.UTF_8), 1 << 20)) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.isEmpty()) {
                    continue;
                }
                String[] parts = line.split("\t", 7);
                long fid = Long.parseLong(parts[0]);
                long u = Long.parseLong(parts[1]);
                long v = Long.parseLong(parts[2]);
                float lengthM = Math.max(0.1f, Float.parseFloat(parts[3]));
                RoadTypeSpec spec = resolveType(parts[4], roadTypes);
                float maxspeed = spec.maxspeed;
                if (!parts[5].isEmpty()) {
                    try {
                        float parsed = Float.parseFloat(parts[5]);
                        if (parsed > 0.0f) {
                            maxspeed = parsed;
                        }
                    } catch (NumberFormatException ignored) {
                    }
                }
                Polyline poly = (Polyline) GeometryEngine.geometryFromWkt(
                        parts[6], WktImportFlags.wktImportDefaults, Geometry.Type.Polyline);
                BaseRoad road = new BaseRoad(
                        fid, u, v, fid, true, spec.classId, spec.priority,
                        maxspeed, maxspeed, lengthM, poly
                );
                writer.write(road);
                count++;
            }
        } finally {
            writer.close();
        }
        System.out.println("Wrote " + count + " directed BaseRoad entries to " + outBfmap);
    }
}
